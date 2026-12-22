"""Dual-proposal memory trust-region gate on full-navtest predictions.

Compares the base policy trajectory with the memory-token-adapter trajectory
and accepts the adapter proposal only when it shortens the path relative to
the base proposal within the configured path-length trust region.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json

METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def _load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["token"])] = row
    return rows


def _mean_metrics(rows: list[dict]) -> dict:
    return {
        key: round(float(np.mean([float(row[key]) for row in rows])), 5)
        for key in METRIC_KEYS
    }


def _paired_delta(rows_a: list[dict], rows_b: list[dict]) -> dict:
    report = {}
    for key in METRIC_KEYS:
        diff = np.asarray(
            [float(a[key]) - float(b[key]) for a, b in zip(rows_a, rows_b)],
            dtype=np.float64,
        )
        report[key] = {
            "delta": round(float(diff.mean()), 6),
            "se": round(
                float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0,
                6,
            ),
            "wins": int((diff > 1e-9).sum()),
            "losses": int((diff < -1e-9).sum()),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--base-actions-dir",
        default="outputs/memwam/rl_eval/safety_risk_gate_full/pred_actions",
    )
    parser.add_argument(
        "--base-rows",
        default="outputs/memwam/rl_eval/safety_risk_gate_full/rows.jsonl",
    )
    parser.add_argument(
        "--base-guard-rows",
        default=(
            "outputs/memwam/memory_policy_gate/"
            "navtest_a2_refiner_tight_guard/rows_gated.jsonl"
        ),
    )
    parser.add_argument(
        "--adapter-actions-dir",
        default=(
            "outputs/memwam/memory_token_adapter/"
            "navtest_eval_frozen_lora_memory_prior_large/pred_actions"
        ),
    )
    parser.add_argument(
        "--adapter-rows",
        default=(
            "outputs/memwam/memory_token_adapter/"
            "navtest_eval_frozen_lora_memory_prior_large/rows.jsonl"
        ),
    )
    parser.add_argument(
        "--adapter-guard-rows",
        default=(
            "outputs/memwam/memory_token_adapter/"
            "navtest_eval_frozen_lora_memory_prior_large/"
            "refiner_tight_guard/rows_gated.jsonl"
        ),
    )
    parser.add_argument(
        "--features", default="outputs/evaluation/navtest_action_features.npz"
    )
    parser.add_argument(
        "--out-dir",
        default=(
            "outputs/memwam/memory_token_adapter/"
            "navtest_eval_frozen_lora_memory_prior_large/"
            "dual_trust_region_guard"
        ),
    )
    parser.add_argument("--path-delta-threshold", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "base_actions_dir",
        "base_rows",
        "base_guard_rows",
        "adapter_actions_dir",
        "adapter_rows",
        "adapter_guard_rows",
        "features",
        "out_dir",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    if args.workers < 1:
        raise ValueError(f"workers must be >= 1, got {args.workers}")

    base_rows = _load_rows(args.base_rows)
    base_guard = _load_rows(args.base_guard_rows)
    adapter_rows = _load_rows(args.adapter_rows)
    adapter_guard = _load_rows(args.adapter_guard_rows)
    token_sets = [
        set(rows) for rows in (base_rows, base_guard, adapter_rows, adapter_guard)
    ]
    if any(tokens != token_sets[0] for tokens in token_sets[1:]):
        raise ValueError("all policy row files must contain the same navtest tokens")
    with np.load(args.features, allow_pickle=True) as data:
        active_tokens = set(data["tokens"].astype(str).tolist())
    tokens = sorted(token_sets[0])
    missing_active = sorted(active_tokens - token_sets[0])
    if missing_active:
        raise ValueError(
            f"{len(missing_active)} active feature tokens are missing from policy rows"
        )

    def path_delta(token: str) -> tuple[str, float | None]:
        if token not in active_tokens:
            return token, None
        adapter_path = os.path.join(args.adapter_actions_dir, f"{token}.npy")
        base_path = os.path.join(args.base_actions_dir, f"{token}.npy")
        adapter = np.load(adapter_path).astype(np.float32)
        base = np.load(base_path).astype(np.float32)
        adapter_length = float(
            np.linalg.norm(np.diff(adapter[:, :2], axis=0), axis=-1).sum()
        )
        base_length = float(np.linalg.norm(np.diff(base[:, :2], axis=0), axis=-1).sum())
        return token, adapter_length - base_length

    deltas = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for token, value in pool.map(path_delta, tokens):
            if value is not None:
                deltas[token] = value
    selected_tokens = {
        token
        for token, value in deltas.items()
        if value <= float(args.path_delta_threshold)
    }
    final_rows = [
        adapter_guard[token] if token in selected_tokens else base_guard[token]
        for token in tokens
    ]
    base_guard_rows = [base_guard[token] for token in tokens]
    adapter_guard_rows = [adapter_guard[token] for token in tokens]
    selected_deltas = np.asarray(
        [deltas[token] for token in sorted(selected_tokens)], dtype=np.float64
    )
    os.makedirs(args.out_dir, exist_ok=True)
    with open(
        os.path.join(args.out_dir, "rows_gated.jsonl"), "w", encoding="utf-8"
    ) as handle:
        for row in final_rows:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "tokens": len(tokens),
        "active_tokens": len(deltas),
        "selected_tokens": len(selected_tokens),
        "selected_fraction_active": round(
            len(selected_tokens) / max(len(deltas), 1), 4
        ),
        "path_delta_threshold": float(args.path_delta_threshold),
        "selected_path_delta_mean": round(
            float(selected_deltas.mean()) if selected_deltas.size else 0.0, 6
        ),
        "full_metrics": _mean_metrics(final_rows),
        "base_guard_metrics": _mean_metrics(base_guard_rows),
        "adapter_guard_metrics": _mean_metrics(adapter_guard_rows),
        "vs_base_guard": _paired_delta(final_rows, base_guard_rows),
        "vs_adapter_guard": _paired_delta(final_rows, adapter_guard_rows),
        "args": vars(args),
    }
    save_json(os.path.join(args.out_dir, "summary.json"), summary, config=vars(args))
    print(json.dumps(summary["full_metrics"], indent=1))
    print(
        "selected",
        len(selected_tokens),
        "path_delta_mean",
        summary["selected_path_delta_mean"],
    )


if __name__ == "__main__":
    main()
