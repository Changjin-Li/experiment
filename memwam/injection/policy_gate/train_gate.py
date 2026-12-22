"""Train a policy-conditioned gate predicting when memory residual helps RL actions."""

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


def _mlp_forward(params, x, dropout=False, rng=None):
    h1 = np.maximum(x @ params["W1"] + params["b1"], 0.0)
    h2 = np.maximum(h1 @ params["W2"] + params["b2"], 0.0)
    out = h2 @ params["W3"] + params["b3"]
    return out.reshape(-1), h1, h2


def _train_mlp(
    x_train,
    y_train,
    x_val,
    y_val,
    *,
    hidden=(64, 32),
    epochs=180,
    batch_size=128,
    lr=1e-3,
    weight_decay=1e-4,
    seed=0,
):
    rng = np.random.default_rng(seed)
    n, dim = x_train.shape
    h1_dim, h2_dim = hidden
    params = {
        "W1": (rng.standard_normal((dim, h1_dim)) * np.sqrt(2.0 / dim)).astype(
            np.float32
        ),
        "b1": np.zeros(h1_dim, dtype=np.float32),
        "W2": (rng.standard_normal((h1_dim, h2_dim)) * np.sqrt(2.0 / h1_dim)).astype(
            np.float32
        ),
        "b2": np.zeros(h2_dim, dtype=np.float32),
        "W3": (rng.standard_normal((h2_dim, 1)) * np.sqrt(1.0 / h2_dim)).astype(
            np.float32
        ),
        "b3": np.zeros(1, dtype=np.float32),
    }
    m = {key: np.zeros_like(value) for key, value in params.items()}
    v = {key: np.zeros_like(value) for key, value in params.items()}
    step = 0
    best_loss = float("inf")
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            out, h1, h2 = _mlp_forward(params, xb)
            diff = (out - yb) / len(idx)
            grad = {}
            grad["W3"] = h2.T @ diff[:, None] + weight_decay * params["W3"]
            grad["b3"] = np.asarray([diff.sum()], dtype=np.float32)
            d2 = (diff[:, None] @ params["W3"].T) * (h2 > 0)
            grad["W2"] = h1.T @ d2 + weight_decay * params["W2"]
            grad["b2"] = d2.sum(axis=0)
            d1 = (d2 @ params["W2"].T) * (h1 > 0)
            grad["W1"] = xb.T @ d1 + weight_decay * params["W1"]
            grad["b1"] = d1.sum(axis=0)
            step += 1
            for key in params:
                m[key] = 0.9 * m[key] + 0.1 * grad[key]
                v[key] = 0.999 * v[key] + 0.001 * (grad[key] ** 2)
                m_hat = m[key] / (1.0 - 0.9**step)
                v_hat = v[key] / (1.0 - 0.999**step)
                params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        if x_val is not None and len(x_val) > 0:
            val_pred, _, _ = _mlp_forward(params, x_val)
            val_loss = float(np.mean((val_pred - y_val) ** 2))
            if val_loss < best_loss:
                best_loss = val_loss
                best_params = {key: value.copy() for key, value in params.items()}
    if best_params is not None:
        return best_params
    return params


def _predict(params, x):
    out, _, _ = _mlp_forward(params, x)
    return out


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--dataset", default="outputs/memwam/memory_policy_gate/gate_dataset.npz"
    )
    parser.add_argument("--out-dir", default="outputs/memwam/memory_policy_gate")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--min-coverage", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    data = np.load(args.dataset, allow_pickle=True)
    x = data["features"].astype(np.float32)
    y = data["delta_ade"].astype(np.float32)
    logs = data["logs"].astype(str)
    tokens = data["tokens"].astype(str)
    unique_logs = sorted(set(logs.tolist()))
    rng = np.random.default_rng(int(args.seed))
    shuffled_logs = list(unique_logs)
    rng.shuffle(shuffled_logs)
    n_val_logs = max(1, int(round(len(shuffled_logs) * float(args.val_fraction))))
    val_logs = set(shuffled_logs[:n_val_logs])
    val_mask = np.asarray([log_name in val_logs for log_name in logs], dtype=bool)
    train_mask = ~val_mask
    log(
        f"samples={len(y)} train={int(train_mask.sum())} val={int(val_mask.sum())} "
        f"val_logs={len(val_logs)} mean_delta={float(y.mean()):.4f} "
        f"improved={float((y < 0).mean()):.3f}"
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
    curve = {}
    best_threshold = 0.0
    best_gain = -1e9
    thresholds = [round(-0.15 + 0.01 * i, 3) for i in range(26)]
    for threshold in thresholds:
        selected = val_pred <= threshold
        count = int(selected.sum())
        coverage = count / max(len(val_pred), 1)
        if count > 0:
            actual = val_actual[selected]
            mean_delta = float(actual.mean())
            median_delta = float(np.median(actual))
            improved = float((actual < 0).mean())
        else:
            mean_delta = 0.0
            median_delta = 0.0
            improved = 0.0
        curve[str(threshold)] = {
            "coverage": round(coverage, 4),
            "count": count,
            "mean_delta_ade": round(mean_delta, 5),
            "median_delta_ade": round(median_delta, 5),
            "improved_fraction": round(improved, 4),
        }
        if coverage >= float(args.min_coverage) and -mean_delta > best_gain:
            best_gain = -mean_delta
            best_threshold = float(threshold)
    chosen = curve[str(round(best_threshold, 3))]
    log(
        f"val_corr={corr:.3f} chosen_threshold={best_threshold:.3f} "
        f"coverage={chosen['coverage']} mean_delta={chosen['mean_delta_ade']} "
        f"improved={chosen['improved_fraction']}"
    )
    x_all = (x - x_mean) / x_std
    y_all = (y - y_mean) / y_std
    final_params = _train_mlp(x_all, y_all, x_val, y_val, seed=int(args.seed) + 1)
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "gate_model.npz")
    np.savez(
        model_path,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=np.asarray([y_mean], dtype=np.float32),
        y_std=np.asarray([y_std], dtype=np.float32),
        threshold=np.asarray([best_threshold], dtype=np.float32),
        **final_params,
    )
    report = {
        "samples": int(len(y)),
        "train_samples": int(train_mask.sum()),
        "val_samples": int(val_mask.sum()),
        "val_logs": int(len(val_logs)),
        "val_correlation": round(corr, 4),
        "mean_delta_ade": round(float(y.mean()), 5),
        "improved_fraction": round(float((y < 0).mean()), 4),
        "chosen_threshold": round(best_threshold, 3),
        "chosen_val": chosen,
        "curve": curve,
        "feature_dim": int(x.shape[1]),
        "tokens": int(len(tokens)),
    }
    report_path = os.path.join(args.out_dir, "gate_train.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    log(f"saved {model_path} and {report_path}")


if __name__ == "__main__":
    main()
