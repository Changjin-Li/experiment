"""Cross-policy memory residual adaptation of an RL action policy.

The reliability-gated action refiner trained on frozen IL proposals is applied
to RL policy proposals using the cached memory features of each memory-active
navtest scene.  The resulting full-split predictions are scored with the
official PDM scorer and compared with baseline rows.
"""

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
from memwam.injection.action_memory import normalize_action_poses
from memwam.injection.action_refiner import load_action_refiner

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
        "--features", default="outputs/evaluation/navtest_action_features.npz"
    )
    parser.add_argument(
        "--action-refiner", default="outputs/injection/action_refiner"
    )
    parser.add_argument(
        "--policy-actions",
        default="outputs/dcrm_test/rl_eval/expanded_full/pred_actions",
    )
    parser.add_argument(
        "--rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--policy-summary",
        default="outputs/dcrm_test/rl_eval/expanded_full/summary.json",
    )
    parser.add_argument(
        "--out", default="outputs/dcrm_test/memory_on_rl/full_navtest"
    )
    parser.add_argument("--data-root", default="/opt/data/private/navsim_workspace/dataset")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--blend", type=float, default=0.75)
    parser.add_argument("--logvar-gate", type=int, default=1)
    parser.add_argument("--logvar-gate-scale", type=float, default=0.5)
    parser.add_argument("--normalize-base", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    torch.set_num_threads(1)
    started = time.time()
    refiner_paths = sorted(
        os.path.join(args.action_refiner, name)
        for name in os.listdir(args.action_refiner)
        if name.startswith("fold") and name.endswith(".pt")
    )
    refiners = [load_action_refiner(path, device="cpu")[0] for path in refiner_paths]
    data = np.load(args.features, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    features = torch.from_numpy(data["features"].astype(np.float32))
    prior_norm = torch.from_numpy(data["prior_norm"].astype(np.float32))
    prior_weights = torch.from_numpy(data["prior_weights"].astype(np.float32))
    quality = data["quality"].astype(np.float32)
    log(f"loaded refiners={len(refiners)} active_tokens={len(tokens)}")

    active_dir = os.path.join(args.out, "active_preds")
    os.makedirs(active_dir, exist_ok=True)

    def load_policy_action(token: str):
        path = os.path.join(args.policy_actions, f"{token}.npy")
        return np.load(path).astype(np.float32).reshape(-1, 3)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        all_base_actions = list(pool.map(load_policy_action, tokens))
    refined_actions = {}
    with torch.no_grad():
        for start in range(0, len(tokens), 512):
            end = min(start + 512, len(tokens))
            batch_tokens = tokens[start:end]
            base_phys = np.stack(all_base_actions[start:end], axis=0)
            base_norm = (
                normalize_action_poses(base_phys)
                if bool(args.normalize_base)
                else base_phys
            )
            base_t = torch.from_numpy(base_norm.astype(np.float32))
            batch_features = features[start:end]
            outs = [
                refiner(
                    batch_features,
                    base_t,
                    prior_norm[start:end],
                    prior_weights[start:end],
                )
                for refiner in refiners
            ]
            delta = torch.stack([item["delta_phys"] for item in outs], dim=0).mean(
                dim=0
            )
            log_var = torch.stack(
                [item["log_var"] for item in outs], dim=0
            ).mean(dim=0)
            if bool(args.logvar_gate):
                gate = torch.exp(
                    -float(args.logvar_gate_scale) * log_var
                ).clamp(0.25, 1.0)
                delta = delta * gate.unsqueeze(-1)
            corrected = (
                base_phys
                + float(args.blend) * quality[start:end, None, None] * delta.numpy()
            ).astype(np.float32)
            for offset, token in enumerate(batch_tokens):
                refined_actions[str(token)] = corrected[offset]
            log(f"refined {end}/{len(tokens)}")
    active_set = set(refined_actions)

    rows_map = _load_rows(args.rows)
    tokens_all = list(rows_map)
    if int(args.limit) > 0:
        tokens_all = tokens_all[: int(args.limit)]

    def load_prediction(token: str):
        if token in refined_actions:
            return (
                str(rows_map[token]["log"]),
                token,
                None,
                refined_actions[token],
            )
        path = os.path.join(args.policy_actions, f"{token}.npy")
        if not os.path.isfile(path):
            return None
        return (
            str(rows_map[token]["log"]),
            token,
            None,
            np.load(path).astype(np.float32),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        loaded = list(pool.map(load_prediction, tokens_all))
    pending = [item for item in loaded if item is not None]
    log(f"scoring predictions={len(pending)}")
    scored = {}
    with PdmPool("test", workers=int(args.workers)) as pool:
        for offset in range(0, len(pending), 32):
            batch = pending[offset : offset + 32]
            for (_, token, _, _), result in zip(batch, pool.score(batch)):
                scored[token] = result
    log(f"scored={len(scored)}")
    with open(
        os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8"
    ) as handle:
        for token in tokens_all:
            if token in scored:
                row = {
                    "token": token,
                    "log": str(rows_map[token]["log"]),
                    **scored[token],
                }
                handle.write(json.dumps(row) + "\n")
    new_rows = [scored[token] for token in tokens_all if token in scored]
    base_rows = [rows_map[token] for token in tokens_all if token in scored]
    active_rows = [
        scored[token] for token in tokens_all if token in scored and token in active_set
    ]
    active_base = [
        rows_map[token]
        for token in tokens_all
        if token in scored and token in active_set
    ]
    summary = {
        "tokens": len(tokens_all),
        "scored": len(scored),
        "active_refined": len(active_rows),
        "blend": float(args.blend),
        "normalize_base": bool(args.normalize_base),
        "full_metrics": _mean_metrics(new_rows),
        "baseline_full_metrics": _mean_metrics(base_rows),
        "active_metrics": _mean_metrics(active_rows),
        "active_baseline_metrics": _mean_metrics(active_base),
        "paired_vs_baseline": {},
        "paired_active_vs_baseline": {},
    }
    for key in METRIC_KEYS:
        diff = np.asarray(
            [
                float(new[key]) - float(old[key])
                for new, old in zip(new_rows, base_rows)
            ],
            dtype=np.float64,
        )
        summary["paired_vs_baseline"][key] = {
            "delta": round(float(diff.mean()), 6),
            "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 6),
            "wins": int((diff > 1e-9).sum()),
            "losses": int((diff < -1e-9).sum()),
        }
        diff_active = np.asarray(
            [
                float(new[key]) - float(old[key])
                for new, old in zip(active_rows, active_base)
            ],
            dtype=np.float64,
        )
        summary["paired_active_vs_baseline"][key] = {
            "delta": round(float(diff_active.mean()), 6),
            "se": round(
                float(diff_active.std(ddof=1) / np.sqrt(len(diff_active))), 6
            ),
            "wins": int((diff_active > 1e-9).sum()),
            "losses": int((diff_active < -1e-9).sum()),
        }
    if args.policy_summary and os.path.isfile(args.policy_summary):
        with open(args.policy_summary, "r", encoding="utf-8") as handle:
            policy = json.load(handle)
        summary["policy_summary_metrics"] = {
            key: round(float(policy[key]), 5) for key in METRIC_KEYS
        }
    summary["elapsed"] = round(time.time() - started, 1)
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
