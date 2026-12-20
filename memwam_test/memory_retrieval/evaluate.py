"""Evaluate enhanced retrieval coverage and prior quality on navtest scenes."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import (
    average_action_priors,
    memory_action_prior_modes,
)
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.paths import NAVSIM_DATA_ROOT

from memwam_test.memory_retrieval.index import build_route_point_index
from memwam_test.memory_retrieval.retrieve import (
    EnhancedRetrievalConfig,
    retrieve_memory_enhanced,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _extract_log_targets(task):
    import pickle

    from pyquaternion import Quaternion

    log_path, tokens, horizon, num_history, num_future = task
    wanted = set(tokens)
    results = {}
    if not os.path.isfile(log_path):
        return results
    with open(log_path, "rb") as handle:
        frames = pickle.load(handle)
    num_frames = int(num_history) + int(num_future)
    if len(frames) < num_frames:
        return results
    current_offset = int(num_history) - 1
    for start in range(0, len(frames) - num_frames + 1):
        window = frames[start : start + num_frames]
        current_frame = window[current_offset]
        if len(current_frame.get("roadblock_ids", [])) == 0:
            continue
        token = str(current_frame.get("token", ""))
        if token not in wanted:
            continue
        if current_offset + int(horizon) >= len(window):
            continue
        global_poses = []
        for index in range(current_offset, current_offset + int(horizon) + 1):
            frame = window[index]
            translation = frame["ego2global_translation"]
            rotation = Quaternion(*frame["ego2global_rotation"])
            global_poses.append(
                [
                    float(translation[0]),
                    float(translation[1]),
                    float(rotation.yaw_pitch_roll[0]),
                ]
            )
        poses = np.asarray(global_poses, dtype=np.float64)
        origin = poses[0]
        future = poses[1:]
        cos_yaw = float(np.cos(origin[2]))
        sin_yaw = float(np.sin(origin[2]))
        dx = future[:, 0] - origin[0]
        dy = future[:, 1] - origin[1]
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        heading_diff = future[:, 2] - origin[2]
        local_yaw = np.arctan2(np.sin(heading_diff), np.cos(heading_diff))
        results[token] = np.stack([local_x, local_y, local_yaw], axis=-1).astype(
            np.float32
        )
    return results


def _load_targets(
    data_root: str,
    token_log: dict[str, str],
    horizon: int = 8,
    workers: int = 8,
    split: str = "test",
):
    by_log: dict[str, list[str]] = {}
    for token, log_name in token_log.items():
        by_log.setdefault(log_name, []).append(token)
    log_root = os.path.join(data_root, "navsim_logs", split)
    tasks = []
    for log_name in sorted(by_log):
        path = os.path.join(log_root, f"{log_name}.pkl")
        if os.path.isfile(path):
            tasks.append((path, by_log[log_name], horizon, 4, 10))
    targets: dict[str, np.ndarray] = {}
    if workers <= 1:
        iterator = map(_extract_log_targets, tasks)
        pool = None
    else:
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        iterator = pool.map(_extract_log_targets, tasks)
    try:
        for index, result in enumerate(iterator):
            targets.update(result)
            if (index + 1) % 20 == 0 or index + 1 == len(tasks):
                log(f"targets logs={index + 1}/{len(tasks)} tokens={len(targets)}")
    finally:
        if pool is not None:
            pool.shutdown()
    return targets


def _ade(pred: np.ndarray, target: np.ndarray) -> float:
    return float(
        np.sqrt(((pred[..., :2] - target[..., :2]) ** 2).sum(axis=-1)).mean()
    )


def _prior_for_result(result: dict, entry: dict, horizon: int = 8, frame_dt: float = 0.5):
    if result.get("abstain"):
        return None
    priors = memory_action_prior_modes(
        entry,
        result,
        horizon=horizon,
        frame_dt=frame_dt,
        speed_mode="uncertainty",
        uncertainty_tau=1.5,
    )
    prior, _, _ = average_action_priors(priors, horizon=horizon)
    return prior


def _prior_metrics_task(item):
    result, entry, target, base_pose = item
    prior = _prior_for_result(result, entry)
    if prior is None:
        return None
    return _ade(prior, target), _ade(base_pose, target)


def _summarize_result(result: dict) -> dict:
    confidence = result.get("confidence", {})
    return {
        "score": float(confidence.get("retrieval_score", 0.0)),
        "geometry_score": float(confidence.get("geometry_score", 0.0)),
        "segment_reliability": float(confidence.get("segment_reliability", 0.0)),
        "appearance_score": confidence.get("appearance_score"),
        "command_match": bool(confidence.get("command_match", True)),
        "used_chain": bool(result.get("used_chain", False)),
        "n_modes": len(result.get("trajectory_modes", [])),
        "n_candidates": int(confidence.get("n_segment_candidates", 0)),
        "n_points": int(confidence.get("n_index_candidates", 0)),
        "visit_count": int(result.get("visit_count", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_unified/memory_index.json",
    )
    parser.add_argument("--index", default="outputs/clip_index_test.json")
    parser.add_argument(
        "--rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--base-actions-dir", default="outputs/official_eval/navtest/pred_actions"
    )
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--out", default="outputs/dcrm_test/memory_retrieval_eval.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    parser.add_argument("--radius", type=float, default=20.0)
    parser.add_argument("--heading-tolerance", type=float, default=0.65)
    parser.add_argument("--command-mismatch-penalty", type=float, default=0.92)
    parser.add_argument("--allow-command-relax", type=int, default=1)
    parser.add_argument("--enable-chaining", type=int, default=1)
    parser.add_argument("--top-k-prototypes", type=int, default=3)
    parser.add_argument("--max-segment-candidates", type=int, default=3)
    parser.add_argument("--skip-prior", type=int, default=0)
    parser.add_argument("--prior-limit", type=int, default=1200)
    parser.add_argument("--prior-seed", type=int, default=0)
    parser.add_argument("--prior-workers", type=int, default=8)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    started = time.time()
    memory = load_memory(args.memory)
    log(f"memory loaded segments={len(memory.get('segments', {}))}")
    index = build_route_point_index(memory)
    log(f"route point index built points={len(index.point_progress)}")
    with open(args.rows, "r", encoding="utf-8") as handle:
        tokens = []
        for line in handle:
            if line.strip():
                tokens.append(str(json.loads(line)["token"]))
    if args.stride > 1:
        tokens = tokens[:: args.stride]
    if args.limit:
        tokens = tokens[: args.limit]
    token_set = set(tokens)
    log(f"evaluating {len(tokens)} navtest tokens")
    with open(args.index, "r", encoding="utf-8") as handle:
        raw_index = json.load(handle)
    entries: dict[str, tuple[str, dict]] = {}
    for log_name in sorted(raw_index):
        for entry in raw_index[log_name]:
            token = str(entry.get("token", ""))
            if token in token_set and token not in entries:
                entries[token] = (log_name, entry)
    log(f"matched clip entries={len(entries)}")
    missing = [t for t in tokens if t not in entries]
    if missing:
        tokens = [t for t in tokens if t in entries]
        log(f"dropped missing entries={len(missing)}")

    base_config_values = dict(memory.get("config", {}))
    base_config_values.update(
        {
            "min_retrieval_score": 0.0,
            "top_k_prototypes": int(args.top_k_prototypes),
            "max_segment_candidates": int(args.max_segment_candidates),
        }
    )
    memory_config = MemoryConfig.from_mapping(base_config_values)
    enhanced_config = EnhancedRetrievalConfig(
        radius=float(args.radius),
        heading_tolerance=float(args.heading_tolerance),
        allow_command_relax=bool(args.allow_command_relax),
        command_mismatch_penalty=float(args.command_mismatch_penalty),
        enable_chaining=bool(args.enable_chaining),
    )
    original_results = {}
    enhanced_results = {}
    for position, token in enumerate(tokens):
        log_name, entry = entries[token]
        query = {
            "pose": entry["pose"][:3],
            "ego": entry["ego"],
            "cmd": entry["cmd"],
            "log": log_name,
        }
        original_results[token] = retrieve_memory(
            memory, query, memory_config, query_signature=None
        )
        enhanced_results[token] = retrieve_memory_enhanced(
            memory,
            index,
            query,
            memory_config,
            enhanced=enhanced_config,
            query_signature=None,
        )
        if (position + 1) % 1000 == 0 or position + 1 == len(tokens):
            log(f"retrieved {position + 1}/{len(tokens)} elapsed={time.time() - started:.0f}s")

    thresholds = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
    summary = {
        "tokens": len(tokens),
        "config": vars(args),
        "threshold_sweep": {},
    }
    for name, results in (
        ("original", original_results),
        ("enhanced", enhanced_results),
    ):
        scores = np.asarray(
            [float(r["confidence"]["retrieval_score"]) for r in results.values()],
            dtype=np.float64,
        )
        sweep = {}
        for threshold in thresholds:
            active = scores >= threshold
            sweep[str(threshold)] = {
                "active": int(active.sum()),
                "fraction": round(float(active.mean()), 4),
                "mean_score": round(float(scores[active].mean()) if active.any() else 0.0, 5),
            }
        summary["threshold_sweep"][name] = sweep
        active = scores >= float(args.min_retrieval_score)
        active_tokens = [
            token
            for token, result in results.items()
            if float(result["confidence"]["retrieval_score"])
            >= float(args.min_retrieval_score)
        ]
        metas = [_summarize_result(results[t]) for t in active_tokens]
        summary[name] = {
            "active": len(active_tokens),
            "fraction": round(len(active_tokens) / max(len(tokens), 1), 4),
            "score_mean": round(float(scores[active].mean()), 5) if active.any() else 0.0,
            "geometry_score_mean": round(
                float(np.mean([m["geometry_score"] for m in metas])), 5
            )
            if metas
            else 0.0,
            "command_match_fraction": round(
                float(np.mean([m["command_match"] for m in metas])), 4
            )
            if metas
            else 0.0,
            "used_chain": int(sum(m["used_chain"] for m in metas)),
            "multi_visit_fraction": round(
                float(np.mean([m["visit_count"] >= 2 for m in metas])), 4
            )
            if metas
            else 0.0,
            "mean_modes": round(float(np.mean([m["n_modes"] for m in metas])), 4)
            if metas
            else 0.0,
            "mean_candidates": round(
                float(np.mean([m["n_candidates"] for m in metas])), 4
            )
            if metas
            else 0.0,
        }
    orig_active = set(
        t
        for t, r in original_results.items()
        if float(r["confidence"]["retrieval_score"]) >= float(args.min_retrieval_score)
    )
    enh_active = set(
        t
        for t, r in enhanced_results.items()
        if float(r["confidence"]["retrieval_score"]) >= float(args.min_retrieval_score)
    )
    summary["overlap"] = {
        "original_active": len(orig_active),
        "enhanced_active": len(enh_active),
        "both": len(orig_active & enh_active),
        "only_enhanced": len(enh_active - orig_active),
        "only_original": len(orig_active - enh_active),
    }

    if not bool(args.skip_prior):
        token_log = {t: entries[t][0] for t in tokens}
        targets = _load_targets(args.data_root, token_log, workers=int(args.workers))
        log(f"targets available={len(targets)}")
        if targets:
            base_dir = args.base_actions_dir
            prior_report = {}
            sample_rng = np.random.default_rng(int(args.prior_seed))

            def sample_tokens(tokens: set[str]) -> list[str]:
                ordered = sorted(tokens)
                limit = int(args.prior_limit)
                if limit > 0 and len(ordered) > limit:
                    picked = sample_rng.choice(len(ordered), size=limit, replace=False)
                    ordered = [ordered[int(index)] for index in sorted(picked)]
                return ordered

            def load_base(token: str):
                path = os.path.join(base_dir, f"{token}.npy")
                if not os.path.isfile(path):
                    return token, None
                return token, np.load(path).astype(np.float32).reshape(-1, 3)

            new_tokens = enh_active - orig_active
            sampled_orig = sample_tokens(orig_active)
            sampled_enh = sample_tokens(enh_active)
            sampled_new = sample_tokens(new_tokens)
            sampled_all = sorted(set(sampled_orig) | set(sampled_enh) | set(sampled_new))
            base_cache: dict[str, np.ndarray] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                for token, pose in pool.map(load_base, sampled_all):
                    if pose is not None:
                        base_cache[token] = pose
            log(f"base actions preloaded={len(base_cache)} sampled={len(sampled_all)}")
            prior_workers = max(int(args.prior_workers), 1)

            def evaluate_prior(results, sampled):
                tasks = []
                for token in sampled:
                    target = targets.get(token)
                    base_pose = base_cache.get(token)
                    if target is None or base_pose is None:
                        continue
                    if base_pose.shape[0] != target.shape[0]:
                        continue
                    tasks.append((results[token], entries[token][1], target, base_pose))
                if not tasks:
                    return []
                if prior_workers <= 1:
                    return [item for item in map(_prior_metrics_task, tasks) if item is not None]
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=prior_workers
                ) as pool:
                    return [
                        item
                        for item in pool.map(_prior_metrics_task, tasks, chunksize=8)
                        if item is not None
                    ]

            for name, results, active_set, sampled in (
                ("original", original_results, orig_active, sampled_orig),
                ("enhanced", enhanced_results, enh_active, sampled_enh),
            ):
                metrics = evaluate_prior(results, sampled)
                if metrics:
                    prior_arr = np.asarray([item[0] for item in metrics])
                    base_arr = np.asarray([item[1] for item in metrics])
                    delta = prior_arr - base_arr
                    n = len(metrics)
                    prior_report[name] = {
                        "scenes": n,
                        "prior_ade": round(float(prior_arr.mean()), 5),
                        "base_ade": round(float(base_arr.mean()), 5),
                        "delta": round(float(delta.mean()), 5),
                        "se": round(float(delta.std(ddof=1) / math.sqrt(n)), 5)
                        if n > 1
                        else 0.0,
                        "prior_better_fraction": round(
                            float((prior_arr < base_arr).mean()), 4
                        ),
                    }
            if new_tokens:
                metrics = evaluate_prior(enhanced_results, sampled_new)
                if metrics:
                    prior_arr = np.asarray([item[0] for item in metrics])
                    base_arr = np.asarray([item[1] for item in metrics])
                    prior_report["newly_covered"] = {
                        "scenes": len(metrics),
                        "prior_ade": round(float(prior_arr.mean()), 5),
                        "base_ade": round(float(base_arr.mean()), 5),
                        "delta": round(float((prior_arr - base_arr).mean()), 5),
                        "prior_better_fraction": round(
                            float((prior_arr < base_arr).mean()), 4
                        ),
                    }
            summary["prior_quality"] = prior_report
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_json(args.out, summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
