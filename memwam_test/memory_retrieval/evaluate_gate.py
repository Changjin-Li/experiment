"""Evaluate ranker-based reliability gating of existing memory-active navtest scenes.

Scenes whose learned prior-ADE prediction exceeds a threshold fall back to the
baseline proposal; all remaining scenes keep the recorded refiner prediction.
Metrics are combined over the complete navtest split from the official rows of
both models, so no subset is used for reporting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memory import MemoryConfig, load_memory, retrieve_memory

from memwam_test.memory_retrieval.features import extract_features
from memwam_test.memory_retrieval.index import build_route_point_index
from memwam_test.memory_retrieval.ranker import PriorAdeRanker

METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                rows[str(item["token"])] = item
    return rows


def _mean_metrics(rows: list[dict]) -> dict:
    return {
        key: round(float(np.mean([float(row[key]) for row in rows])), 5)
        for key in METRIC_KEYS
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
        "--rows", default="outputs/evaluation/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--baseline-rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--active-tokens",
        default="outputs/evaluation/navtest_action/filters/active_tokens.yaml",
    )
    parser.add_argument(
        "--ranker", default="outputs/dcrm_test/memory_retrieval/ranker_large.npz"
    )
    parser.add_argument(
        "--out", default="outputs/dcrm_test/memory_retrieval/memory_gate_eval.json"
    )
    parser.add_argument(
        "--thresholds", default="1.0,1.5,2.0,2.5,3.0,4.0,5.0"
    )
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    started = time.time()
    memory = load_memory(args.memory)
    route_index = build_route_point_index(memory)
    ranker = PriorAdeRanker.load(args.ranker)
    config_values = dict(memory.get("config", {}))
    config_values.update(
        {
            "min_retrieval_score": float(args.min_retrieval_score),
            "top_k_prototypes": 3,
            "max_segment_candidates": 3,
        }
    )
    memory_config = MemoryConfig.from_mapping(config_values)
    with open(args.index, "r", encoding="utf-8") as handle:
        raw_index = json.load(handle)
    entries = {}
    for log_name in sorted(raw_index):
        for entry in raw_index[log_name]:
            entries[str(entry["token"])] = (log_name, entry)
    rows = _load_rows(args.rows)
    baseline = _load_rows(args.baseline_rows)
    active = set(
        str(token)
        for token in yaml.safe_load(open(args.active_tokens, encoding="utf-8"))["tokens"]
    )
    predictions = {}
    for token in sorted(active):
        found = entries.get(token)
        if found is None:
            continue
        log_name, entry = found
        query = {
            "pose": entry["pose"][:3],
            "ego": entry["ego"],
            "cmd": entry["cmd"],
            "log": log_name,
            "token": token,
        }
        result = retrieve_memory(memory, query, memory_config, query_signature=None)
        if result.get("abstain"):
            continue
        score = float(result["confidence"]["retrieval_score"])
        if score < float(args.min_retrieval_score):
            continue
        features = extract_features(query, result, route_index)
        predictions[token] = float(ranker.predict(features[None, :])[0])
    log(
        f"tokens={len(rows)} active={len(active)} ranked={len(predictions)} "
        f"elapsed={time.time() - started:.0f}s"
    )
    token_order = list(rows)
    baseline_rows = [baseline[token] for token in token_order]
    previous_rows = [rows[token] for token in token_order]
    baseline_metrics = _mean_metrics(baseline_rows)
    previous_metrics = _mean_metrics(previous_rows)
    thresholds = [
        float(value)
        for value in str(args.thresholds).split(",")
        if value.strip()
    ]
    report = {
        "tokens": len(rows),
        "active": len(active),
        "ranked": len(predictions),
        "baseline_full_metrics": baseline_metrics,
        "previous_full_metrics": previous_metrics,
        "thresholds": {},
    }
    for threshold in thresholds:
        kept = {token for token, value in predictions.items() if value <= threshold}
        combined_rows = []
        for token in token_order:
            if token in active and token not in kept:
                combined_rows.append(baseline[token])
            else:
                combined_rows.append(rows[token])
        diff = np.asarray(
            [
                float(new["pdms"]) - float(old["pdms"])
                for new, old in zip(combined_rows, baseline_rows)
            ],
            dtype=np.float64,
        )
        diff_previous = np.asarray(
            [
                float(new["pdms"]) - float(old["pdms"])
                for new, old in zip(combined_rows, previous_rows)
            ],
            dtype=np.float64,
        )
        report["thresholds"][str(threshold)] = {
            "kept": len(kept),
            "dropped": len(active) - len(kept),
            "full_metrics": _mean_metrics(combined_rows),
            "delta_vs_baseline_pdms": round(float(diff.mean()), 6),
            "se_vs_baseline_pdms": round(
                float(diff.std(ddof=1) / np.sqrt(len(diff))), 6
            ),
            "delta_vs_previous_pdms": round(float(diff_previous.mean()), 6),
            "se_vs_previous_pdms": round(
                float(diff_previous.std(ddof=1) / np.sqrt(len(diff_previous))), 6
            ),
        }
        log(
            f"threshold={threshold} kept={len(kept)} "
            f"pdms={report['thresholds'][str(threshold)]['full_metrics']['pdms']:.5f} "
            f"vs_previous={report['thresholds'][str(threshold)]['delta_vs_previous_pdms']:.6f}"
        )
    save_json(args.out, report, config=vars(args))
    log(f"saved {args.out}")


if __name__ == "__main__":
    main()
