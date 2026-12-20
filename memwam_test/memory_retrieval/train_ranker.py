"""Train a learned route-memory prior-quality ranker on held-out trainval logs.

For sampled hard trainval query frames the enhanced retriever (same-log
segments excluded) produces route candidates.  Ground-truth targets give each
candidate's prior ADE; a small MLP regresses that ADE from retrieval,
reliability and corridor-geometry features.  Logs are split into train/val
groups so the validation quality curve is leak-free.
"""

from __future__ import annotations

import argparse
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
from memwam.memory import MemoryConfig, load_memory
from memwam.paths import NAVSIM_DATA_ROOT

from memwam_test.memory_retrieval.evaluate import (
    _ade,
    _load_targets,
    _prior_for_result,
)
from memwam_test.memory_retrieval.features import FEATURE_NAMES, extract_features
from memwam_test.memory_retrieval.index import build_route_point_index
from memwam_test.memory_retrieval.ranker import PriorAdeRanker
from memwam_test.memory_retrieval.retrieve import (
    EnhancedRetrievalConfig,
    retrieve_memory_enhanced,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_unified/memory_index.json",
    )
    parser.add_argument("--index", default="outputs/clip_index_trainval.json")
    parser.add_argument("--output", default="outputs/dcrm_test/memory_retrieval/ranker.npz")
    parser.add_argument("--out", default="outputs/dcrm_test/memory_retrieval/ranker_train.json")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--queries-per-log", type=int, default=4)
    parser.add_argument("--max-queries", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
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
    memory_config_values = dict(memory.get("config", {}))
    memory_config_values.update(
        {
            "min_retrieval_score": 0.0,
            "top_k_prototypes": 3,
            "max_segment_candidates": 3,
        }
    )
    memory_config = MemoryConfig.from_mapping(memory_config_values)
    enhanced_config = EnhancedRetrievalConfig(
        radius=float(args.radius),
        heading_tolerance=float(args.heading_tolerance),
        command_mismatch_penalty=float(args.command_mismatch_penalty),
        exclude_query_log=True,
        enable_chaining=True,
    )
    log("loading trainval clip index")
    with open(args.index, "r", encoding="utf-8") as handle:
        raw_index = json.load(handle)
    rng = np.random.default_rng(int(args.seed))
    queries = []
    logs = sorted(raw_index)
    for log_name in logs:
        entries = raw_index[log_name]
        if not entries:
            continue
        count = min(int(args.queries_per_log), len(entries))
        chosen = rng.choice(len(entries), size=count, replace=False)
        for position in sorted(int(index) for index in chosen):
            entry = entries[position]
            queries.append(
                {
                    "token": str(entry.get("token", "")),
                    "log": log_name,
                    "pose": entry["pose"][:3],
                    "ego": entry["ego"],
                    "cmd": entry["cmd"],
                }
            )
    if len(queries) > int(args.max_queries):
        picked = rng.choice(len(queries), size=int(args.max_queries), replace=False)
        queries = [queries[int(index)] for index in sorted(picked)]
    log(f"sampled queries={len(queries)} unique_logs={len({q['log'] for q in queries})}")
    del raw_index
    token_log = {item["token"]: item["log"] for item in queries}
    targets = _load_targets(
        args.data_root,
        token_log,
        horizon=8,
        workers=int(args.workers),
        split="trainval",
    )
    log(f"targets={len(targets)}")
    feature_list = []
    ade_list = []
    log_list = []
    token_list = []
    for position, query in enumerate(queries):
        token = query["token"]
        target = targets.get(token)
        if target is None:
            continue
        result = retrieve_memory_enhanced(
            memory,
            route_index,
            query,
            memory_config,
            enhanced=enhanced_config,
            query_signature=None,
        )
        if result.get("abstain"):
            score = float(result.get("confidence", {}).get("retrieval_score", 0.0))
            if score < float(args.min_retrieval_score):
                continue
            continue
        score = float(result["confidence"]["retrieval_score"])
        if score < float(args.min_retrieval_score):
            continue
        prior = _prior_for_result(result, query)
        if prior is None:
            continue
        feature_list.append(extract_features(query, result, route_index))
        ade_list.append(_ade(prior, target))
        log_list.append(query["log"])
        token_list.append(token)
        if (position + 1) % 250 == 0 or position + 1 == len(queries):
            log(
                f"labeled {position + 1}/{len(queries)} active={len(feature_list)} "
                f"elapsed={time.time() - started:.0f}s"
            )
    if not feature_list:
        raise RuntimeError("no labeled samples collected")
    features = np.stack(feature_list).astype(np.float32)
    ade = np.asarray(ade_list, dtype=np.float32)
    log_array = np.asarray(log_list)
    log(f"samples={len(ade)} mean_ade={ade.mean():.4f} median_ade={np.median(ade):.4f}")
    unique_logs = sorted(set(log_list))
    rng.shuffle(unique_logs)
    val_logs = set(unique_logs[: max(1, int(round(len(unique_logs) * 0.2)))])
    val_mask = np.asarray([item in val_logs for item in log_list])
    train_mask = ~val_mask
    ranker, info = PriorAdeRanker.train(
        features,
        ade,
        train_mask=train_mask,
        val_mask=val_mask,
        seed=int(args.seed),
    )
    ranker.save(args.output)
    predictions = ranker.predict(features)
    report = {
        "samples": int(len(ade)),
        "train_logs": len(unique_logs) - len(val_logs),
        "val_logs": len(val_logs),
        "mean_ade": round(float(ade.mean()), 5),
        "median_ade": round(float(np.median(ade)), 5),
        "correlation": round(float(np.corrcoef(predictions, ade)[0, 1]), 4),
        "info": info,
        "feature_names": FEATURE_NAMES,
        "output": args.output,
        "threshold_report": {},
    }
    for mask_name, mask in (("train", train_mask), ("val", val_mask)):
        sub_pred = predictions[mask]
        sub_ade = ade[mask]
        threshold_rows = {}
        for threshold in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4):
            accepted = sub_pred <= threshold
            if accepted.any():
                threshold_rows[str(threshold)] = {
                    "accept_rate": round(float(accepted.mean()), 4),
                    "accepted": int(accepted.sum()),
                    "mean_ade": round(float(sub_ade[accepted].mean()), 5),
                    "median_ade": round(float(np.median(sub_ade[accepted])), 5),
                }
            else:
                threshold_rows[str(threshold)] = {
                    "accept_rate": 0.0,
                    "accepted": 0,
                    "mean_ade": None,
                    "median_ade": None,
                }
        report["threshold_report"][mask_name] = {
            "correlation": round(float(np.corrcoef(sub_pred, sub_ade)[0, 1]), 4)
            if len(sub_ade) > 2
            else 0.0,
            "mean_pred": round(float(sub_pred.mean()), 5),
            "thresholds": threshold_rows,
        }
    np.savez(
        os.path.join(os.path.dirname(os.path.abspath(args.output)), "ranker_train_data.npz"),
        features=features,
        ade=ade,
        logs=log_array,
        tokens=np.asarray(token_list),
    )
    save_json(args.out, report, config=vars(args))
    log(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
