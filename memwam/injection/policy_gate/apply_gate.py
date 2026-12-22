"""Apply a learned policy-conditioned memory gate to full-navtest RL predictions."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.policy_gate.common import compute_refinement, load_refiners
from memwam.injection.policy_gate.features import extract_gate_features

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


def _paired_delta(rows_a: list[dict], rows_b: list[dict]) -> dict:
    report = {}
    for key in METRIC_KEYS:
        diff = np.asarray(
            [float(a[key]) - float(b[key]) for a, b in zip(rows_a, rows_b)],
            dtype=np.float64,
        )
        report[key] = {
            "delta": round(float(diff.mean()), 6),
            "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 6),
            "wins": int((diff > 1e-9).sum()),
            "losses": int((diff < -1e-9).sum()),
        }
    return report


def _gate_predict(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["x_mean"]) / model["x_std"]
    h1 = np.maximum(z @ model["W1"] + model["b1"], 0.0)
    h2 = np.maximum(h1 @ model["W2"] + model["b2"], 0.0)
    out = (h2 @ model["W3"] + model["b3"]).reshape(-1)
    return out * float(model["y_std"][0]) + float(model["y_mean"][0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--gate-model",
        default="outputs/memwam/memory_policy_gate/gate_model.npz",
    )
    parser.add_argument(
        "--features", default="outputs/evaluation/navtest_action_features.npz"
    )
    parser.add_argument("--refiner-dir", default="outputs/injection/action_refiner")
    parser.add_argument(
        "--rl-actions-dir",
        default="outputs/memwam/rl_eval/expanded_full/pred_actions",
    )
    parser.add_argument(
        "--rl-rows",
        default="outputs/memwam/memory_policy_gate/navtest_rl_rows/rows.jsonl",
    )
    parser.add_argument("--rows", default="outputs/baseline/navtest_action/rows.jsonl")
    parser.add_argument(
        "--out-dir", default="outputs/memwam/memory_policy_gate/navtest_gated"
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--direction", default="")
    parser.add_argument("--skip-gate", type=int, default=0)
    parser.add_argument("--max-abs-dy", type=float, default=-1.0)
    parser.add_argument("--min-path-delta", type=float, default=None)
    parser.add_argument("--max-dmax-y", type=float, default=None)
    parser.add_argument("--blend", type=float, default=0.75)
    parser.add_argument("--logvar-gate", type=int, default=1)
    parser.add_argument("--logvar-gate-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.time()
    model_data = np.load(args.gate_model)
    model = {key: model_data[key] for key in model_data.files}
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(model["threshold"][0])
    )
    if args.direction:
        direction = str(args.direction)
    elif "direction" in model:
        direction = str(model["direction"][0])
    else:
        direction = "le"
    if direction not in ("le", "ge"):
        raise ValueError(f"unknown gate direction: {direction}")
    data = np.load(args.features, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    memory_features = data["features"].astype(np.float32)
    prior_norm = data["prior_norm"].astype(np.float32)
    prior_weights = data["prior_weights"].astype(np.float32)
    quality = data["quality"].astype(np.float32)
    refiners = load_refiners(args.refiner_dir)

    def load_action(token: str):
        path = os.path.join(args.rl_actions_dir, f"{token}.npy")
        if not os.path.isfile(path):
            return token, None
        return token, np.load(path).astype(np.float32).reshape(-1, 3)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        loaded = dict(pool.map(load_action, tokens.tolist()))
    valid = [
        idx
        for idx, token in enumerate(tokens.tolist())
        if loaded.get(token) is not None
    ]
    log(
        f"active_tokens={len(tokens)} rl_actions={len(valid)} threshold={threshold:.5f}"
    )

    gate_features = []
    refined_actions = []
    abs_dy_list = []
    path_delta_list = []
    dmax_y_list = []
    preds = []
    keep_tokens = []
    for start in range(0, len(valid), 256):
        chunk = valid[start : start + 256]
        base_phys = np.stack([loaded[tokens[idx]] for idx in chunk], axis=0)
        feats = torch.from_numpy(memory_features[chunk])
        pnorm = torch.from_numpy(prior_norm[chunk])
        pweights = torch.from_numpy(prior_weights[chunk])
        corrected, delta_phys, log_var, gate_vals = compute_refinement(
            refiners,
            feats,
            base_phys,
            pnorm,
            pweights,
            quality[chunk],
            blend=float(args.blend),
            logvar_gate=bool(args.logvar_gate),
            logvar_gate_scale=float(args.logvar_gate_scale),
        )
        for offset, idx in enumerate(chunk):
            gate_features.append(
                extract_gate_features(
                    memory_features[idx],
                    prior_norm[idx],
                    prior_weights[idx],
                    quality[idx],
                    base_phys[offset],
                    delta_phys[offset],
                    log_var[offset],
                    float(gate_vals[offset].mean()),
                )
            )
            refined_actions.append(corrected[offset])
            base = base_phys[offset]
            corr = corrected[offset]
            abs_dy_list.append(float(np.mean(np.abs(corr[:, 1] - base[:, 1]))))
            base_path = float(
                np.linalg.norm(np.diff(base[:, :2], axis=0), axis=-1).sum()
            )
            corr_path = float(
                np.linalg.norm(np.diff(corr[:, :2], axis=0), axis=-1).sum()
            )
            path_delta_list.append(corr_path - base_path)
            dmax_y_list.append(
                float(np.abs(corr[:, 1]).max() - np.abs(base[:, 1]).max())
            )
            keep_tokens.append(tokens[idx])
        log(f"prepared {min(start + 256, len(valid))}/{len(valid)}")
    gate_features = np.stack(gate_features, axis=0)
    preds = _gate_predict(model, gate_features)
    if bool(args.skip_gate):
        selected_mask = np.ones(len(keep_tokens), dtype=bool)
    else:
        selected_mask = preds >= threshold if direction == "ge" else preds <= threshold
    abs_dy = np.asarray(abs_dy_list, dtype=np.float32)
    path_delta = np.asarray(path_delta_list, dtype=np.float32)
    dmax_y = np.asarray(dmax_y_list, dtype=np.float32)
    if float(args.max_abs_dy) >= 0.0:
        selected_mask = selected_mask & (abs_dy <= float(args.max_abs_dy))
    if args.min_path_delta is not None:
        selected_mask = selected_mask & (path_delta >= float(args.min_path_delta))
    if args.max_dmax_y is not None:
        selected_mask = selected_mask & (dmax_y <= float(args.max_dmax_y))
    selected = [token for token, use in zip(keep_tokens, selected_mask.tolist()) if use]
    log(
        f"selected={len(selected)}/{len(keep_tokens)} "
        f"pred_mean={float(preds.mean()):.4f} selected_pred_mean="
        f"{float(preds[selected_mask].mean()) if selected_mask.any() else 0.0:.4f}"
    )
    os.makedirs(args.out_dir, exist_ok=True)
    rows_base = _load_rows(args.rows)
    rl_rows = _load_rows(args.rl_rows)
    token_order = list(rl_rows)
    refined_by_token = {
        token: action for token, action in zip(keep_tokens, refined_actions)
    }
    selected_set = set(selected)
    selected_rows = []
    if selected:
        pending = []
        for token in selected:
            selected_rows.append((token, str(rows_base[token]["log"])))
            pending.append(
                (
                    str(rows_base[token]["log"]),
                    token,
                    None,
                    refined_by_token[token],
                )
            )
        scored_selected = {}
        with PdmPool("test", workers=int(args.workers)) as pool:
            for offset in range(0, len(pending), 32):
                batch = pending[offset : offset + 32]
                for (_, token, _, _), result in zip(batch, pool.score(batch)):
                    scored_selected[token] = result
                if (offset + len(batch)) % 512 == 0 or offset + len(batch) == len(
                    pending
                ):
                    log(f"scored selected {offset + len(batch)}/{len(pending)}")
        new_rows = []
        for token in token_order:
            if token in scored_selected:
                new_rows.append(
                    {
                        "token": token,
                        "log": str(rows_base[token]["log"]),
                        **scored_selected[token],
                    }
                )
            else:
                new_rows.append(rl_rows[token])
        with open(
            os.path.join(args.out_dir, "rows_gated.jsonl"), "w", encoding="utf-8"
        ) as handle:
            for row in new_rows:
                handle.write(json.dumps(row) + "\n")
    else:
        scored_selected = {}
        new_rows = [rl_rows[token] for token in token_order]
    rl_ordered = [rl_rows[token] for token in token_order]
    base_ordered = [rows_base[token] for token in token_order]
    selected_rl_rows = [
        rl_rows[token] for token in token_order if token in selected_set
    ]
    selected_gated_rows = [
        new_rows[i] for i, token in enumerate(token_order) if token in selected_set
    ]
    summary = {
        "threshold": threshold,
        "direction": direction,
        "skip_gate": bool(args.skip_gate),
        "max_abs_dy": float(args.max_abs_dy),
        "min_path_delta": args.min_path_delta,
        "max_dmax_y": args.max_dmax_y,
        "guard_selected_abs_dy_mean": (
            float(abs_dy[selected_mask].mean()) if selected_mask.any() else 0.0
        ),
        "guard_selected_path_delta_mean": (
            float(path_delta[selected_mask].mean()) if selected_mask.any() else 0.0
        ),
        "active_tokens": len(tokens),
        "rl_actions": len(valid),
        "selected_tokens": len(selected),
        "selected_fraction": round(len(selected) / max(len(valid), 1), 4),
        "full_metrics": _mean_metrics(new_rows),
        "rl_full_metrics": _mean_metrics(rl_ordered),
        "baseline_full_metrics": _mean_metrics(base_ordered),
        "full_vs_rl": _paired_delta(new_rows, rl_ordered),
        "full_vs_baseline": _paired_delta(new_rows, base_ordered),
        "selected_vs_rl": (
            _paired_delta(selected_gated_rows, selected_rl_rows)
            if selected_rl_rows
            else {}
        ),
        "pred_stats": {
            "mean": round(float(preds.mean()), 5),
            "std": round(float(preds.std()), 5),
            "min": round(float(preds.min()), 5),
            "max": round(float(preds.max()), 5),
        },
        "elapsed": round(time.time() - started, 1),
    }
    save_json(os.path.join(args.out_dir, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
