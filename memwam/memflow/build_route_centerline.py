"""Build ego-frame route centerline sidecar for geometry-grounded decoding."""

from __future__ import annotations

import argparse
import json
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
CL_POINTS = 81  # 0.5 m spacing covering 0..40 m


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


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
    args = parser.parse_args()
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
            "max_segment_candidates": 4,
            "trajectory_modes": 4,
        }
    )
    config = MemoryConfig.from_mapping(config_values)
    count = len(tokens)
    points = np.zeros((count, CL_POINTS, 2), dtype=np.float16)
    speeds = np.zeros((count, CL_POINTS), dtype=np.float16)
    sigmas = np.zeros((count, CL_POINTS), dtype=np.float16)
    valid = np.zeros((count,), dtype=np.bool_)
    log(f"records={count} matched_queries={len(query_map)}")
    started = time.time()
    for index, token in enumerate(tokens):
        query = query_map.get(token)
        if query is None:
            continue
        result = retrieve_memory(memory, query, config, query_signature=None)
        candidates = result.get("segment_candidates") or []
        if not candidates:
            continue
        line_points, line_speeds, line_sigmas = candidate_centerline(
            query, candidates[0], step=CL_STEP, max_forward=CL_STEP * (CL_POINTS - 1)
        )
        rows = min(len(line_points), CL_POINTS)
        if rows < 2:
            continue
        points[index, :rows] = line_points[:rows].astype(np.float16)
        points[index, rows:] = line_points[rows - 1].astype(np.float16)
        speeds[index, :rows] = line_speeds[:rows].astype(np.float16)
        speeds[index, rows:] = line_speeds[rows - 1].astype(np.float16)
        sigmas[index, :rows] = line_sigmas[:rows].astype(np.float16)
        sigmas[index, rows:] = line_sigmas[rows - 1].astype(np.float16)
        valid[index] = True
        if (index + 1) % 2000 == 0 or index + 1 == count:
            log(f"built {index + 1}/{count} elapsed={time.time() - started:.0f}s")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        points=points,
        speeds=speeds,
        sigmas=sigmas,
        valid=valid,
    )
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
