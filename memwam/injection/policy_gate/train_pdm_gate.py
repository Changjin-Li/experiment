"""Train a policy-conditioned memory gate that predicts official PDM change.

Unlike ``train_gate.py`` (which regresses geometric ADE deltas), this gate is
trained on paired official PDM scores of a base policy proposal and its
memory-refined counterpart on memory-active trainval tokens.  Selection uses
the predicted PDMS gain directly, which aligns the gate with the PDMS metric.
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
from memwam.injection.policy_gate.train_gate import _predict, _train_mlp, log


def _load_jsonl(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                rows[str(item["token"])] = item
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--dataset", default="outputs/memwam/memory_policy_gate/a2/gate_dataset.npz"
    )
    parser.add_argument(
        "--pdm-rows",
        default="outputs/memwam/memory_policy_gate/a2/trainval_pdm_rows/rows.jsonl",
    )
    parser.add_argument("--out-dir", default="outputs/memwam/memory_policy_gate/a2")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--min-coverage", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    data = np.load(args.dataset, allow_pickle=True)
    features = data["features"].astype(np.float32)
    tokens = data["tokens"].astype(str)
    logs = data["logs"].astype(str)
    pdm_rows = _load_jsonl(args.pdm_rows)
    keep = []
    targets = []
    for index, token in enumerate(tokens.tolist()):
        row = pdm_rows.get(token)
        if row is None:
            continue
        base = float(row.get("base_pdms", float("nan")))
        memory = float(row.get("memory_pdms", float("nan")))
        if not (np.isfinite(base) and np.isfinite(memory)):
            continue
        keep.append(index)
        targets.append(memory - base)
    if not keep:
        raise RuntimeError("no paired PDM labels matched the gate dataset")
    x = features[np.asarray(keep, dtype=np.int64)]
    y = np.asarray(targets, dtype=np.float32)
    logs = logs[np.asarray(keep, dtype=np.int64)]
    tokens = tokens[np.asarray(keep, dtype=np.int64)]
    unique_logs = sorted(set(logs.tolist()))
    rng = np.random.default_rng(int(args.seed))
    shuffled_logs = list(unique_logs)
    rng.shuffle(shuffled_logs)
    n_val_logs = max(1, int(round(len(shuffled_logs) * float(args.val_fraction))))
    val_logs = set(shuffled_logs[:n_val_logs])
    val_mask = np.asarray([name in val_logs for name in logs], dtype=bool)
    train_mask = ~val_mask
    log(
        f"samples={len(y)} train={int(train_mask.sum())} val={int(val_mask.sum())} "
        f"val_logs={len(val_logs)} mean_delta={float(y.mean()):.5f} "
        f"improved={float((y > 1e-9).mean()):.3f} harmed={float((y < -1e-9).mean()):.3f}"
    )
    x_mean = x[train_mask].mean(axis=0)
    x_std = x[train_mask].std(axis=0) + 1e-6
    y_mean = float(y[train_mask].mean())
    y_std = float(y[train_mask].std() + 1e-6)
    x_train = (x[train_mask] - x_mean) / x_std
    y_train = (y[train_mask] - y_mean) / y_std
    x_val = (x[val_mask] - x_mean) / x_std
    y_val = (y[val_mask] - y_mean) / y_std
    params = _train_mlp(x_train, y_train, x_val, y_val, seed=int(args.seed))
    val_pred = _predict(params, x_val) * y_std + y_mean
    val_actual = y[val_mask]
    corr = float(np.corrcoef(val_pred, val_actual)[0, 1]) if len(val_pred) > 1 else 0.0
    candidates = sorted(
        set(
            float(value)
            for value in np.quantile(val_pred, np.linspace(0.05, 0.995, 80))
        )
    )
    curve = {}
    best_threshold = float(candidates[0])
    best_score = -1e9
    for threshold in candidates:
        selected = val_pred >= threshold
        count = int(selected.sum())
        coverage = count / max(len(val_pred), 1)
        actual = val_actual[selected]
        mean_delta = float(actual.mean()) if count else 0.0
        median_delta = float(np.median(actual)) if count else 0.0
        improved = float((actual > 1e-9).mean()) if count else 0.0
        harmed = float((actual < -1e-9).mean()) if count else 0.0
        total_gain = mean_delta * coverage
        key = round(float(threshold), 5)
        curve[str(key)] = {
            "coverage": round(coverage, 4),
            "count": count,
            "mean_delta_pdms": round(mean_delta, 6),
            "median_delta_pdms": round(median_delta, 6),
            "improved_fraction": round(improved, 4),
            "harmed_fraction": round(harmed, 4),
            "expected_total_gain": round(total_gain, 6),
        }
        if (
            coverage >= float(args.min_coverage)
            and mean_delta > 0.0
            and total_gain > best_score
        ):
            best_score = total_gain
            best_threshold = float(threshold)
    chosen = curve[str(round(best_threshold, 5))]
    log(
        f"val_corr={corr:.3f} chosen_threshold={best_threshold:.5f} "
        f"coverage={chosen['coverage']} mean_delta={chosen['mean_delta_pdms']} "
        f"improved={chosen['improved_fraction']} harmed={chosen['harmed_fraction']}"
    )
    x_all = (x - x_mean) / x_std
    y_all = (y - y_mean) / y_std
    final_params = _train_mlp(x_all, y_all, x_val, y_val, seed=int(args.seed) + 1)
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "gate_model_pdm.npz")
    np.savez(
        model_path,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=np.asarray([y_mean], dtype=np.float32),
        y_std=np.asarray([y_std], dtype=np.float32),
        threshold=np.asarray([best_threshold], dtype=np.float32),
        direction=np.asarray(["ge"]),
        **final_params,
    )
    report = {
        "samples": int(len(y)),
        "train_samples": int(train_mask.sum()),
        "val_samples": int(val_mask.sum()),
        "val_logs": int(len(val_logs)),
        "val_correlation": round(corr, 4),
        "mean_delta_pdms": round(float(y.mean()), 6),
        "improved_fraction": round(float((y > 1e-9).mean()), 4),
        "harmed_fraction": round(float((y < -1e-9).mean()), 4),
        "chosen_threshold": round(best_threshold, 5),
        "chosen_val": chosen,
        "curve": curve,
        "feature_dim": int(x.shape[1]),
        "tokens": int(len(tokens)),
    }
    report_path = os.path.join(args.out_dir, "gate_train_pdm.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    log(f"saved {model_path} and {report_path}")


if __name__ == "__main__":
    main()
