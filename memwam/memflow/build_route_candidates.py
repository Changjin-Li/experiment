"""Build multi-candidate ego-frame route geometry sidecar for planning.

Stores the top-K retrieved segment centerlines per record in the query ego
frame together with per-candidate retrieval metadata so retrieval quality can
be scored jointly with trajectory proposals instead of using heuristic scores.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.memflow.retrieval_posterior import load_query_map
from memwam.memflow.route_geometry import candidate_centerline

CL_STEP = 0.5
CL_POINTS = 81
CANDIDATE_FEATURES = 8


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


_WORKER_STATE = {}


def _process_chunk(tokens_chunk):
    query_map = _WORKER_STATE["query_map"]
    memory = _WORKER_STATE["memory"]
    config = _WORKER_STATE["config"]
    k = _WORKER_STATE["k"]
    count = len(tokens_chunk)
    points = np.zeros((count, k, CL_POINTS, 2), dtype=np.float16)
    speeds = np.zeros((count, k, CL_POINTS), dtype=np.float16)
    sigmas = np.zeros((count, k, CL_POINTS), dtype=np.float16)
    scores = np.zeros((count, k), dtype=np.float32)
    features = np.zeros((count, k, CANDIDATE_FEATURES), dtype=np.float32)
    valid = np.zeros((count, k), dtype=np.bool_)
    for index, token in enumerate(tokens_chunk):
        query = query_map.get(token)
        if query is None:
            continue
        result = retrieve_memory(memory, query, config, query_signature=None)
        candidates = (result.get("segment_candidates") or [])[:k]
        for c_index, candidate in enumerate(candidates):
            line_points, line_speeds, line_sigmas = candidate_centerline(
                query,
                candidate,
                step=CL_STEP,
                max_forward=CL_STEP * (CL_POINTS - 1),
            )
            rows = min(len(line_points), CL_POINTS)
            if rows < 2:
                continue
            points[index, c_index, :rows] = line_points[:rows].astype(np.float16)
            points[index, c_index, rows:] = line_points[rows - 1].astype(np.float16)
            speeds[index, c_index, :rows] = line_speeds[:rows].astype(np.float16)
            speeds[index, c_index, rows:] = line_speeds[rows - 1].astype(np.float16)
            sigmas[index, c_index, :rows] = line_sigmas[:rows].astype(np.float16)
            sigmas[index, c_index, rows:] = line_sigmas[rows - 1].astype(np.float16)
            score = _safe(candidate.get("score"))
            scores[index, c_index] = score
            features[index, c_index] = np.asarray(
                [
                    score,
                    _safe(candidate.get("geometry_score")),
                    _safe(candidate.get("progress_confidence")),
                    _safe(candidate.get("dpos")),
                    _safe(candidate.get("dyaw")),
                    _safe(candidate.get("speed_ratio"), 1.0),
                    _safe(candidate.get("reliability")),
                    _safe(candidate.get("visit_count")),
                ],
                dtype=np.float32,
            )
            valid[index, c_index] = True
    return points, speeds, sigmas, scores, features, valid


def _safe(value, default=0.0):
    if value is None:
        return float(default)
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if np.isfinite(result) else float(default)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_posterior/memory_index.json",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--top-candidates", type=int, default=16)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args()
    if not os.path.isabs(args.memory):
        args.memory = os.path.join(REPO_ROOT, args.memory)
    with open(args.records, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", payload) if isinstance(payload, dict) else payload
    if int(args.max_records) > 0:
        records = records[: int(args.max_records)]
    tokens = [str(record["token"]) for record in records]
    query_map = load_query_map(args.index, set(tokens), frames=args.frames)
    memory = load_memory(os.path.abspath(args.memory))
    config_values = dict(memory.get("config", {}))
    config_values.update(
        {
            "top_k_prototypes": 4,
            "max_segment_candidates": int(args.top_candidates),
            "trajectory_modes": 4,
        }
    )
    config = MemoryConfig.from_mapping(config_values)
    count = len(tokens)
    k = int(args.top_candidates)
    points = np.zeros((count, k, CL_POINTS, 2), dtype=np.float16)
    speeds = np.zeros((count, k, CL_POINTS), dtype=np.float16)
    sigmas = np.zeros((count, k, CL_POINTS), dtype=np.float16)
    scores = np.zeros((count, k), dtype=np.float32)
    features = np.zeros((count, k, CANDIDATE_FEATURES), dtype=np.float32)
    valid = np.zeros((count, k), dtype=np.bool_)
    log(f"records={count} matched_queries={len(query_map)} k={k}")
    started = time.time()
    workers = max(int(args.workers), 1)
    if workers <= 1:
        _WORKER_STATE.update(
            {"query_map": query_map, "memory": memory, "config": config, "k": k}
        )
        chunks = [
            tokens[offset : offset + int(args.chunk_size)]
            for offset in range(0, count, int(args.chunk_size))
        ]
        results = []
        for offset, chunk in enumerate(chunks):
            results.append(_process_chunk(chunk))
        offset = 0
        for chunk_result in results:
            size = chunk_result[0].shape[0]
            points[offset : offset + size] = chunk_result[0]
            speeds[offset : offset + size] = chunk_result[1]
            sigmas[offset : offset + size] = chunk_result[2]
            scores[offset : offset + size] = chunk_result[3]
            features[offset : offset + size] = chunk_result[4]
            valid[offset : offset + size] = chunk_result[5]
            offset += size
    else:
        _WORKER_STATE.update(
            {"query_map": query_map, "memory": memory, "config": config, "k": k}
        )
        chunks = [
            tokens[offset : offset + int(args.chunk_size)]
            for offset in range(0, count, int(args.chunk_size))
        ]
        context = multiprocessing.get_context("fork")
        with context.Pool(workers) as pool:
            offset = 0
            for result in pool.imap(_process_chunk, chunks):
                size = result[0].shape[0]
                points[offset : offset + size] = result[0]
                speeds[offset : offset + size] = result[1]
                sigmas[offset : offset + size] = result[2]
                scores[offset : offset + size] = result[3]
                features[offset : offset + size] = result[4]
                valid[offset : offset + size] = result[5]
                offset += size
                if offset % 4000 < size or offset >= count:
                    log(
                        f"built {offset}/{count} elapsed={time.time() - started:.0f}s "
                        f"valid_candidates={int(valid.sum())}"
                    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        points=points,
        speeds=speeds,
        sigmas=sigmas,
        scores=scores,
        features=features,
        valid=valid,
    )
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
