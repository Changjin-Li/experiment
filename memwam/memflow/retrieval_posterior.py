"""Build multi-candidate retrieval posterior and disentangled memory features."""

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

from memwam.injection.action_memory import (
    behavior_feature_vector,
    memory_action_prior_modes,
    normalize_action_poses,
)
from memwam.memory import MemoryConfig, load_memory, retrieve_memory

ACTION_MODE_COUNT = 4
RETRIEVAL_CANDIDATE_COUNT = 4
CANDIDATE_FEATURE_DIM = 8
STATIC_FEATURE_DIM = 32
BEHAVIOR_FEATURE_DIM = 20


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _safe_float(value, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if np.isfinite(result) else float(default)


def _list_mean(values) -> float:
    array = np.asarray(
        [np.nan if value is None else float(value) for value in (values or [])],
        dtype=np.float64,
    )
    if array.size == 0 or not np.any(np.isfinite(array)):
        return 0.0
    return float(np.nanmean(array))


def _entropy(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    if total <= 1e-12:
        return 0.0
    probabilities = weights / total
    probabilities = probabilities[probabilities > 1e-12]
    return float(-(probabilities * np.log(probabilities)).sum())


def _candidate_posterior(result: dict) -> tuple[np.ndarray, np.ndarray]:
    candidates = result.get("segment_candidates") or []
    rows = []
    scores = []
    for candidate in candidates[:RETRIEVAL_CANDIDATE_COUNT]:
        score = max(_safe_float(candidate.get("score")), 0.0)
        scores.append(score)
        rows.append(
            [
                score,
                _safe_float(candidate.get("geometry_score")),
                _safe_float(candidate.get("progress_confidence")),
                _safe_float(candidate.get("dpos")),
                _safe_float(candidate.get("dyaw")),
                _safe_float(candidate.get("speed_ratio"), 1.0),
                _safe_float(candidate.get("reliability")),
            ]
        )
    if not rows:
        confidence = result.get("confidence", {})
        score = max(_safe_float(confidence.get("retrieval_score")), 0.0)
        scores = [score]
        rows = [
            [
                score,
                _safe_float(confidence.get("geometry_score")),
                _safe_float(confidence.get("progress_confidence")),
                _safe_float(confidence.get("dpos")),
                _safe_float(confidence.get("dyaw")),
                _safe_float(confidence.get("speed_ratio"), 1.0),
                _safe_float(confidence.get("segment_reliability")),
            ]
        ]
    score_array = np.asarray(scores, dtype=np.float64)
    temperature = max(float(score_array.max()) * 0.15, 1e-6)
    shifted = np.exp((score_array - score_array.max()) / temperature)
    weights = shifted / max(float(shifted.sum()), 1e-12)
    features = np.zeros(
        (RETRIEVAL_CANDIDATE_COUNT, CANDIDATE_FEATURE_DIM), dtype=np.float32
    )
    for index, row in enumerate(rows[:RETRIEVAL_CANDIDATE_COUNT]):
        features[index, 0] = float(weights[index])
        features[index, 1:] = np.asarray(row, dtype=np.float32)
    return features, weights


def build_record_posterior(
    record: dict,
    query: dict,
    memory: dict,
    config: MemoryConfig,
    *,
    frames: int = 9,
) -> dict:
    result = retrieve_memory(memory, query, config, query_signature=None)
    candidate_features, candidate_weights = _candidate_posterior(result)
    confidence = result.get("confidence", {})
    geometry = result.get("geometry", {})
    candidates = result.get("segment_candidates") or []
    prototypes = result.get("prototypes") or []
    mode_poses = np.zeros(
        (ACTION_MODE_COUNT, 8, 3), dtype=np.float32
    )
    mode_weights = np.zeros(ACTION_MODE_COUNT, dtype=np.float32)
    fallback_prior = np.asarray(
        record.get("action_prior_norm") or np.zeros((8, 3)), dtype=np.float32
    ).reshape(8, 3)
    priors = memory_action_prior_modes(
        query,
        result,
        horizon=8,
        frame_dt=0.5,
        speed_mode="uncertainty",
        uncertainty_tau=1.5,
    )
    raw_weights = [
        max(_safe_float(item.get("weight"), 0.0), 0.0)
        for item in priors[:ACTION_MODE_COUNT]
    ]
    total = float(sum(raw_weights))
    if priors and total > 1e-12:
        fallback = np.mean(
            [
                normalize_action_poses(np.asarray(item["poses"], dtype=np.float64))
                for item in priors[:ACTION_MODE_COUNT]
            ],
            axis=0,
        )
        for index, item in enumerate(priors[:ACTION_MODE_COUNT]):
            pose = normalize_action_poses(np.asarray(item["poses"], dtype=np.float64))
            mode_poses[index] = np.asarray(pose, dtype=np.float32)
            mode_weights[index] = float(raw_weights[index] / total)
        for index in range(len(priors[:ACTION_MODE_COUNT]), ACTION_MODE_COUNT):
            mode_poses[index] = np.asarray(fallback, dtype=np.float32)
    else:
        mode_poses[:] = fallback_prior[None]
        mode_weights[0] = 1.0
    scores = np.asarray(
        [_safe_float(item.get("score")) for item in candidates], dtype=np.float64
    )
    top_scores = np.sort(scores)[::-1] if scores.size else np.zeros(1)
    static_values = [
        _safe_float(confidence.get("retrieval_score")),
        _safe_float(confidence.get("geometry_score")),
        _safe_float(confidence.get("segment_reliability")),
        _safe_float(confidence.get("progress_confidence")),
        _safe_float(confidence.get("n_valid_visits")),
        _safe_float(confidence.get("appearance_score")),
        _safe_float(result.get("visit_count")),
        _safe_float(result.get("abstain")),
        float(len(candidates)),
        float(len(prototypes)),
        _entropy(candidate_weights),
        float(top_scores[0]) if top_scores.size else 0.0,
        float(top_scores[0] - top_scores[1])
        if top_scores.size > 1
        else float(top_scores[0]) if top_scores.size else 0.0,
        float(np.sum(candidate_weights * np.asarray(
            [_safe_float(c.get("geometry_score")) for c in candidates]
            or [_safe_float(confidence.get("geometry_score"))]
        ))) if candidate_weights.size else 0.0,
        _list_mean(geometry.get("curvature_mean")),
        _list_mean(geometry.get("curvature_std")),
        _list_mean(geometry.get("speed_median")),
        _list_mean(geometry.get("speed_q10")),
        _list_mean(geometry.get("speed_q90")),
        _safe_float(geometry.get("confidence") and _list_mean(geometry.get("confidence"))),
        _list_mean(geometry.get("consistency")),
        _safe_float(geometry.get("mean_consistency")),
        _list_mean(geometry.get("x_std")),
        _list_mean(geometry.get("z_std")),
        _list_mean(geometry.get("yaw_std")),
        _list_mean(geometry.get("yaw_mean")),
        float(len(result.get("trajectory_modes") or [])),
        _safe_float(result.get("current_progress")),
        _safe_float(result.get("memory_tier") == "multi_visit"),
    ]
    static_features = np.zeros(STATIC_FEATURE_DIM, dtype=np.float32)
    count = min(STATIC_FEATURE_DIM, len(static_values))
    static_features[:count] = np.asarray(static_values[:count], dtype=np.float32)
    behavior = np.asarray(
        behavior_feature_vector(result, query, horizon=8, frame_dt=0.5),
        dtype=np.float32,
    ).reshape(-1)
    behavior_features = np.zeros(BEHAVIOR_FEATURE_DIM, dtype=np.float32)
    behavior_count = min(BEHAVIOR_FEATURE_DIM, behavior.size)
    behavior_features[:behavior_count] = behavior[:behavior_count]
    return {
        "action_modes": mode_poses,
        "action_mode_weights": mode_weights,
        "candidate_features": candidate_features,
        "static_features": static_features,
        "behavior_features": behavior_features,
    }


def load_query_map(index_path: str, token_set: set[str], frames: int = 9) -> dict:
    with open(index_path, "r", encoding="utf-8") as handle:
        clip_index = json.load(handle)
    matched = {}
    for log_name, entries in clip_index.items():
        for position, entry in enumerate(entries):
            token = str(entry.get("token", ""))
            if token not in token_set or token in matched:
                continue
            if position + int(frames) > len(entries):
                continue
            matched[token] = {
                "pose": entry["pose"][:3],
                "ego": entry["ego"],
                "cmd": entry["cmd"],
                "log": log_name,
            }
    return matched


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
    parser.add_argument("--top-k-prototypes", type=int, default=4)
    parser.add_argument("--max-segment-candidates", type=int, default=4)
    args = parser.parse_args()
    with open(args.records, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", payload) if isinstance(payload, dict) else payload
    if int(args.max_records) > 0:
        records = records[: int(args.max_records)]
    token_to_record = {str(r["token"]): r for r in records}
    tokens = [str(r["token"]) for r in records]
    query_map = load_query_map(args.index, set(tokens), frames=args.frames)
    log(f"records={len(tokens)} matched_queries={len(query_map)}")
    memory = load_memory(os.path.abspath(args.memory))
    config_values = dict(memory.get("config", {}))
    config_values.update(
        {
            "top_k_prototypes": int(args.top_k_prototypes),
            "max_segment_candidates": int(args.max_segment_candidates),
            "trajectory_modes": 4,
        }
    )
    config = MemoryConfig.from_mapping(config_values)
    n = len(tokens)
    modes = np.zeros((n, ACTION_MODE_COUNT, 8, 3), dtype=np.float32)
    mode_weights = np.zeros((n, ACTION_MODE_COUNT), dtype=np.float32)
    candidate_features = np.zeros(
        (n, RETRIEVAL_CANDIDATE_COUNT, CANDIDATE_FEATURE_DIM), dtype=np.float32
    )
    static_features = np.zeros((n, STATIC_FEATURE_DIM), dtype=np.float32)
    behavior_features = np.zeros((n, BEHAVIOR_FEATURE_DIM), dtype=np.float32)
    started = time.time()
    for index, token in enumerate(tokens):
        query = query_map.get(token)
        record = token_to_record[token]
        if query is None:
            fallback = np.asarray(
                record.get("action_prior_norm") or np.zeros((8, 3)),
                dtype=np.float32,
            ).reshape(8, 3)
            modes[index] = fallback[None]
            mode_weights[index, 0] = 1.0
        else:
            item = build_record_posterior(
                record, query, memory, config, frames=args.frames
            )
            modes[index] = item["action_modes"]
            mode_weights[index] = item["action_mode_weights"]
            candidate_features[index] = item["candidate_features"]
            static_features[index] = item["static_features"]
            behavior_features[index] = item["behavior_features"]
        if (index + 1) % 1000 == 0 or index + 1 == n:
            log(f"built {index + 1}/{n} elapsed={time.time()-started:.0f}s")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        action_modes=modes,
        action_mode_weights=mode_weights,
        candidate_features=candidate_features,
        static_features=static_features,
        behavior_features=behavior_features,
    )
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
