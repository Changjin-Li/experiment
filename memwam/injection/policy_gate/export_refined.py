"""Export memory-refined actions for a proposal directory without gating."""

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

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.policy_gate.common import compute_refinement, load_refiners


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--features", default="outputs/evaluation/navtest_action_features.npz"
    )
    parser.add_argument("--refiner-dir", required=True)
    parser.add_argument("--rl-actions-dir", required=True)
    parser.add_argument("--out-dir", required=True)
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
    log(f"tokens={len(tokens)} valid_actions={len(valid)}")
    pred_dir = os.path.join(args.out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    written = 0
    for start in range(0, len(valid), 256):
        chunk = valid[start : start + 256]
        base_phys = np.stack([loaded[tokens[idx]] for idx in chunk], axis=0)
        corrected, delta_phys, log_var, gate_vals = compute_refinement(
            refiners,
            torch.from_numpy(memory_features[chunk]),
            base_phys,
            torch.from_numpy(prior_norm[chunk]),
            torch.from_numpy(prior_weights[chunk]),
            quality[chunk],
            blend=float(args.blend),
            logvar_gate=bool(args.logvar_gate),
            logvar_gate_scale=float(args.logvar_gate_scale),
        )
        for offset, idx in enumerate(chunk):
            np.save(
                os.path.join(pred_dir, f"{tokens[idx]}.npy"),
                corrected[offset].astype(np.float32),
            )
            written += 1
        log(f"exported {min(start + 256, len(valid))}/{len(valid)}")
    summary = {
        "tokens": int(len(tokens)),
        "valid_actions": int(len(valid)),
        "written": int(written),
        "refiner_dir": args.refiner_dir,
        "rl_actions_dir": args.rl_actions_dir,
        "out_dir": os.path.abspath(args.out_dir),
        "blend": float(args.blend),
        "logvar_gate": bool(args.logvar_gate),
        "logvar_gate_scale": float(args.logvar_gate_scale),
        "elapsed": round(time.time() - started, 1),
    }
    save_json(
        os.path.join(args.out_dir, "export_summary.json"), summary, config=vars(args)
    )
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
