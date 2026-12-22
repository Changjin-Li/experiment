"""Compare policy rows on navtest scenes with repeated trainval route memory.

The repeated-memory subset is defined from the full navtest video retrieval
rows: ``has_memory=True`` and ``visit_count >= 2``.  All policy row files are
full 12,146-scene official PDM evaluations, so subset metrics are exact.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

PLAN_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")
DEFAULT_POLICIES = (
    ("baseline", "outputs/baseline/navtest_action/rows.jsonl"),
    ("a2", "outputs/memwam/rl_eval/safety_risk_gate_full/rows.jsonl"),
    (
        "a2_guard",
        "outputs/memwam/memory_policy_gate/navtest_a2_refiner_tight_guard/rows_gated.jsonl",
    ),
    (
        "adapter",
        "outputs/memwam/memory_token_adapter/navtest_eval_frozen_lora_memory_prior_large/rows.jsonl",
    ),
    (
        "adapter_guard",
        "outputs/memwam/memory_token_adapter/navtest_eval_frozen_lora_memory_prior_large/refiner_tight_guard/rows_gated.jsonl",
    ),
    (
        "dual_guard",
        "outputs/memwam/memory_token_adapter/navtest_eval_frozen_lora_memory_prior_large/dual_trust_region_guard/rows_gated.jsonl",
    ),
)


def load_rows(path: str) -> dict:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["token"])] = row
    return rows


def mean_metrics(tokens: list[str], rows: dict) -> dict:
    return {
        key: round(float(np.mean([float(rows[t][key]) for t in tokens])), 5)
        for key in PLAN_KEYS
    }


def paired_stats(tokens: list[str], rows_a: dict, rows_b: dict) -> dict:
    result = {}
    for key in PLAN_KEYS:
        diff = np.asarray(
            [float(rows_a[t][key]) - float(rows_b[t][key]) for t in tokens],
            dtype=np.float64,
        )
        result[key] = {
            "delta": round(float(diff.mean()), 6),
            "se": round(
                float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0,
                6,
            ),
            "wins": int((diff > 1e-9).sum()),
            "losses": int((diff < -1e-9).sum()),
            "ties": int((np.abs(diff) <= 1e-9).sum()),
        }
    return result


def build_subset_report(
    tokens: list[str],
    policies: dict,
    reference: str,
    previous_best: str,
) -> dict:
    report = {"n": len(tokens), "metrics": {}}
    for name, rows in policies.items():
        report["metrics"][name] = mean_metrics(tokens, rows)
    report["paired_vs_" + reference] = {
        name: paired_stats(tokens, rows, policies[reference])
        for name, rows in policies.items()
        if name != reference
    }
    if previous_best in policies:
        report["dual_vs_" + previous_best] = paired_stats(
            tokens, policies["dual_guard"], policies[previous_best]
        )
        report["dual_vs_" + previous_best]["note"] = f"dual_guard minus {previous_best}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video-rows", default="outputs/evaluation/navtest_video/rows.jsonl"
    )
    parser.add_argument(
        "--out",
        default="outputs/memwam/memory_token_adapter/repeated_memory_subset_eval",
    )
    parser.add_argument(
        "--policy",
        action="append",
        default=[],
        help="Policy row file as name=path; defaults to current canonical policies.",
    )
    parser.add_argument("--reference", default="baseline")
    parser.add_argument("--previous-best", default="adapter_guard")
    args = parser.parse_args()
    policies_spec = (
        [tuple(item.split("=", 1)) for item in args.policy]
        if args.policy
        else list(DEFAULT_POLICIES)
    )
    policies = {name: load_rows(path) for name, path in policies_spec}
    video_rows = []
    with open(args.video_rows, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                video_rows.append(json.loads(line))
    token_records = {}
    for row in video_rows:
        token = str(row["token"])
        confidence = row.get("confidence") or {}
        token_records[token] = {
            "token": token,
            "log": row.get("log"),
            "segment_key": row.get("segment_key"),
            "has_memory": bool(row.get("has_memory")),
            "visit_count": int(row.get("visit_count") or 0),
            "memory_tier": row.get("memory_tier"),
            "retrieval_score": confidence.get("retrieval_score"),
            "geometry_score": confidence.get("geometry_score"),
            "segment_reliability": confidence.get("segment_reliability"),
            "progress_confidence": confidence.get("progress_confidence"),
            "n_valid_visits": int(confidence.get("n_valid_visits") or 0),
        }
    common_tokens = sorted(
        set(token_records)
        & set.intersection(*(set(rows) for rows in policies.values()))
    )
    subsets = {
        "repeated_memory": [
            t
            for t in common_tokens
            if token_records[t]["has_memory"] and token_records[t]["visit_count"] >= 2
        ],
        "memory_active": [t for t in common_tokens if token_records[t]["has_memory"]],
        "single_visit_memory": [
            t
            for t in common_tokens
            if token_records[t]["has_memory"] and token_records[t]["visit_count"] <= 1
        ],
        "no_memory": [t for t in common_tokens if not token_records[t]["has_memory"]],
        "all_navtest": common_tokens,
    }
    summary = {
        "subset_definition": {
            "description": (
                "navtest scenes where causal retrieval finds a trainval route "
                "memory segment with visit_count >= 2 (repeated visits)"
            ),
            "source_video_rows": args.video_rows,
            "n_navtest_total": len(common_tokens),
            "n_repeated_memory": len(subsets["repeated_memory"]),
            "n_memory_active": len(subsets["memory_active"]),
            "n_no_memory": len(subsets["no_memory"]),
            "coverage_fraction": round(
                len(subsets["repeated_memory"]) / max(len(common_tokens), 1), 4
            ),
        },
        "policies": {name: path for name, path in policies_spec},
        "subsets": {},
    }
    for subset_name, tokens in subsets.items():
        if not tokens:
            continue
        summary["subsets"][subset_name] = build_subset_report(
            tokens, policies, args.reference, args.previous_best
        )
    visit_bins = (
        ("visit_2_5", lambda v: 2 <= v <= 5),
        ("visit_6_11", lambda v: 6 <= v <= 11),
        ("visit_12_plus", lambda v: v >= 12),
    )
    strata = {}
    for label, predicate in visit_bins:
        tokens = [
            t
            for t in subsets["repeated_memory"]
            if predicate(token_records[t]["visit_count"])
        ]
        if not tokens:
            continue
        strata[label] = build_subset_report(
            tokens, policies, args.reference, args.previous_best
        )
    summary["repeated_memory_by_visit_count"] = strata
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    with open(
        os.path.join(args.out, "tokens_repeated_memory.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(subsets["repeated_memory"], handle)
    scenes_path = os.path.join(args.out, "scenes.jsonl")
    with open(scenes_path, "w", encoding="utf-8") as handle:
        for token in subsets["repeated_memory"]:
            record = dict(token_records[token])
            record["metrics"] = {
                name: {key: rows[token][key] for key in PLAN_KEYS}
                for name, rows in policies.items()
            }
            handle.write(json.dumps(record) + "\n")
    print(json.dumps(summary["subsets"]["repeated_memory"], indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
