"""Evaluate the learned memory-quality filter on the full navtest split."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.paths import NAVSIM_DATA_ROOT

from memwam_test.memory_retrieval.evaluate import (
    _ade,
    _load_targets,
    _prior_metrics_task,
)
from memwam_test.memory_retrieval.features import extract_features
from memwam_test.memory_retrieval.index import build_route_point_index
from memwam_test.memory_retrieval.ranker import PriorAdeRanker
from memwam_test.memory_retrieval.retrieve import (
    EnhancedRetrievalConfig,
    retrieve_memory_enhanced,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _prior_task(item):
    result, query, target, base_pose = item
    metrics = _prior_metrics_task((result, query, target, base_pose))
    if metrics is None:
        return None
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_unified/memory_index.json",
    )
    parser.add_argument("--index", default="outputs/clip_index_test.json")
    parser.add_argument("--rows", default="outputs/baseline/navtest_action/rows.jsonl")
    parser.add_argument(
        "--base-actions-dir", default="outputs/official_eval/navtest/pred_actions"
    )
    parser.add_argument(
        "--ranker", default="outputs/dcrm_test/memory_retrieval/ranker.npz"
    )
    parser.add_argument("--threshold", type=float, default=1.2)
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument(
        "--out", default="outputs/dcrm_test/memory_retrieval/ranker_eval_full.json"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--radius", type=float, default=30.0)
    parser.add_argument("--heading-tolerance", type=float, default=1.0)
    parser.add_argument("--command-mismatch-penalty", type=float, default=0.97)
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    started = time.time()
    memory = load_memory(args.memory)
    route_index = build_route_point_index(memory)
    ranker = PriorAdeRanker.load(args.ranker)
    memory_config = MemoryConfig.from_mapping(
        {
            **dict(memory.get("config", {})),
            "min_retrieval_score": 0.0,
            "top_k_prototypes": 3,
            "max_segment_candidates": 3,
        }
    )
    enhanced_config = EnhancedRetrievalConfig(
        radius=float(args.radius),
        heading_tolerance=float(args.heading_tolerance),
        command_mismatch_penalty=float(args.command_mismatch_penalty),
        exclude_query_log=False,
        enable_chaining=True,
    )
    with open(args.rows, "r", encoding="utf-8") as handle:
        tokens = [str(json.loads(line)["token"]) for line in handle if line.strip()]
    if int(args.limit) > 0:
        tokens = tokens[: int(args.limit)]
    token_set = set(tokens)
    with open(args.index, "r", encoding="utf-8") as handle:
        raw_index = json.load(handle)
    entries = {}
    for log_name in sorted(raw_index):
        for entry in raw_index[log_name]:
            token = str(entry.get("token", ""))
            if token in token_set and token not in entries:
                entries[token] = (log_name, entry)
    tokens = [token for token in tokens if token in entries]
    log(f"tokens={len(tokens)} entries={len(entries)}")
    min_score = float(args.min_retrieval_score)
    original_active = set()
    enhanced_active = set()
    enhanced_results = {}
    queries = {}
    features = {}
    for position, token in enumerate(tokens):
        log_name, entry = entries[token]
        query = {
            "pose": entry["pose"][:3],
            "ego": entry["ego"],
            "cmd": entry["cmd"],
            "log": log_name,
            "token": token,
        }
        queries[token] = query
        original = retrieve_memory(memory, query, memory_config, query_signature=None)
        if float(original["confidence"]["retrieval_score"]) >= min_score:
            original_active.add(token)
        enhanced = retrieve_memory_enhanced(
            memory,
            route_index,
            query,
            memory_config,
            enhanced=enhanced_config,
            query_signature=None,
        )
        if float(enhanced["confidence"]["retrieval_score"]) >= min_score:
            enhanced_active.add(token)
            enhanced_results[token] = enhanced
            features[token] = extract_features(query, enhanced, route_index)
        if (position + 1) % 2000 == 0 or position + 1 == len(tokens):
            log(f"retrieved {position + 1}/{len(tokens)} elapsed={time.time() - started:.0f}s")
    new_tokens = sorted(enhanced_active - original_active)
    new_matrix = np.stack([features[token] for token in new_tokens]).astype(np.float32)
    new_pred = ranker.predict(new_matrix)
    log(
        f"original_active={len(original_active)} enhanced_active={len(enhanced_active)} "
        f"new={len(new_tokens)} pred_mean={new_pred.mean():.3f}"
    )
    token_log = {token: queries[token]["log"] for token in tokens}
    targets = _load_targets(
        args.data_root, token_log, horizon=8, workers=int(args.workers), split="test"
    )
    log(f"targets={len(targets)}")
    needed = sorted(original_active | set(new_tokens))
    base_cache = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        def load_base(token):
            path = os.path.join(args.base_actions_dir, f"{token}.npy")
            if not os.path.isfile(path):
                return token, None
            return token, np.load(path).astype(np.float32).reshape(-1, 3)

        for token, pose in pool.map(load_base, needed):
            if pose is not None:
                base_cache[token] = pose
    log(f"base_cached={len(base_cache)}")

    def evaluate_tokens(token_results):
        tasks = []
        order = []
        for token, result in token_results:
            target = targets.get(token)
            base_pose = base_cache.get(token)
            if target is None or base_pose is None or base_pose.shape[0] != target.shape[0]:
                continue
            tasks.append((result, queries[token], target, base_pose))
            order.append(token)
        if not tasks:
            return {}, {}
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max(int(args.workers), 1)
        ) as pool:
            metrics = list(pool.map(_prior_task, tasks, chunksize=8))
        prior_errors = []
        base_errors = []
        error_map = {}
        for token, item in zip(order, metrics):
            if item is None:
                continue
            prior_errors.append(item[0])
            base_errors.append(item[1])
            error_map[token] = (float(item[0]), float(item[1]))
        if not prior_errors:
            return {}, {}
        prior_arr = np.asarray(prior_errors)
        base_arr = np.asarray(base_errors)
        delta = prior_arr - base_arr
        summary = {
            "scenes": len(prior_arr),
            "prior_ade": round(float(prior_arr.mean()), 5),
            "base_ade": round(float(base_arr.mean()), 5),
            "delta": round(float(delta.mean()), 5),
            "prior_better_fraction": round(float((prior_arr < base_arr).mean()), 4),
            "prior_ade_median": round(float(np.median(prior_arr)), 5),
        }
        return summary, error_map

    original_metrics, _ = evaluate_tokens(
        [
            (token, enhanced_results[token])
            for token in sorted(original_active)
            if token in enhanced_results
        ]
    )
    new_metrics_full, new_metrics_by_token = evaluate_tokens(
        [(token, enhanced_results[token]) for token in new_tokens]
    )
    log("base metrics computed")
    report = {
        "tokens": len(tokens),
        "original_active": len(original_active),
        "enhanced_active": len(enhanced_active),
        "new_candidates": len(new_tokens),
        "original": original_metrics,
        "enhanced_all_new": new_metrics_full,
        "threshold_curve": {},
        "quantile_curve": {},
    }
    pred_by_token = {
        token: float(value) for token, value in zip(new_tokens, new_pred)
    }
    original_count = len(original_active)
    threshold_values = sorted(set(list(pred_by_token.values()))) if pred_by_token else []
    quantiles = [
        float(np.quantile(threshold_values, q))
        for q in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    ] if threshold_values else []
    thresholds = sorted(
        set(
            [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5]
            + [round(value, 4) for value in quantiles]
        )
    )
    for label, threshold in (
        [(str(value), value) for value in thresholds]
        + [(f"q{int(round(q * 100))}", value) for q, value in zip(
            (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), quantiles
        )]
    ):
        accepted = [
            token
            for token in new_metrics_by_token
            if pred_by_token.get(token, 999.0) <= threshold
        ]
        row = {
            "threshold": round(float(threshold), 4),
            "accepted_new": len(accepted),
            "coverage": round((original_count + len(accepted)) / max(len(tokens), 1), 4),
            "coverage_scenes": original_count + len(accepted),
        }
        if accepted:
            prior_arr = np.asarray([new_metrics_by_token[t][0] for t in accepted])
            base_arr = np.asarray([new_metrics_by_token[t][1] for t in accepted])
            row.update(
                {
                    "mean_pred": round(float(np.mean([pred_by_token[t] for t in accepted])), 4),
                    "prior_ade": round(float(prior_arr.mean()), 5),
                    "prior_ade_median": round(float(np.median(prior_arr)), 5),
                    "base_ade": round(float(base_arr.mean()), 5),
                    "prior_better_fraction": round(
                        float((prior_arr < base_arr).mean()), 4
                    ),
                }
            )
        if not label.startswith("q"):
            report["threshold_curve"][label] = row
        else:
            report["quantile_curve"][label] = row
    if new_metrics_by_token:
        actual = np.asarray([new_metrics_by_token[t][0] for t in new_tokens if t in new_metrics_by_token])
        pred = np.asarray([pred_by_token[t] for t in new_tokens if t in new_metrics_by_token])
        report["new_prediction_correlation"] = round(
            float(np.corrcoef(pred, actual)[0, 1]), 4
        )
        report["new_mean_pred"] = round(float(pred.mean()), 4)
        report["new_actual_prior_ade"] = round(float(actual.mean()), 5)
    save_json(args.out, report, config=vars(args))
    log(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
