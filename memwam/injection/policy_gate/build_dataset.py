"""Build policy-conditioned gate training data from RL trainval proposals."""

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
from memwam.injection.policy_gate.common import (
    compute_refinement,
    load_refiners,
    target_physical,
    trajectory_ade,
)
from memwam.injection.policy_gate.features import extract_gate_features


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--features",
        default="outputs/injection/action_refiner/trainval_features_high.npz",
    )
    parser.add_argument("--refiner-dir", default="outputs/injection/action_refiner")
    parser.add_argument(
        "--rl-actions-dir",
        default="outputs/memwam/memory_policy_gate/trainval_rl_eval/pred_actions",
    )
    parser.add_argument("--out-dir", default="outputs/memwam/memory_policy_gate")
    parser.add_argument("--blend", type=float, default=0.75)
    parser.add_argument("--logvar-gate", type=int, default=1)
    parser.add_argument("--logvar-gate-scale", type=float, default=0.5)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.time()
    data = np.load(args.features, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    logs = data["logs"].astype(str)
    memory_features = data["features"].astype(np.float32)
    prior_norm = data["prior_norm"].astype(np.float32)
    prior_weights = data["prior_weights"].astype(np.float32)
    quality = data["quality"].astype(np.float32)
    target_phys = target_physical(data["target_norm"])
    log(f"loaded tokens={len(tokens)} feature_dim={memory_features.shape[1]}")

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
    log(f"rl_actions_found={len(valid)}/{len(tokens)}")
    refiners = load_refiners(args.refiner_dir)

    gate_rows = []
    out_tokens = []
    out_logs = []
    delta_ades = []
    rl_ades = []
    corr_ades = []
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
        rl_ade = trajectory_ade(base_phys, target_phys[chunk])
        corr_ade = trajectory_ade(corrected, target_phys[chunk])
        for offset, idx in enumerate(chunk):
            gate_rows.append(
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
            out_tokens.append(tokens[idx])
            out_logs.append(logs[idx])
            rl_ades.append(rl_ade[offset])
            corr_ades.append(corr_ade[offset])
            delta_ades.append(corr_ade[offset] - rl_ade[offset])
        log(f"processed {min(start + 256, len(valid))}/{len(valid)}")

    gate_features = np.stack(gate_rows, axis=0)
    delta_ades = np.asarray(delta_ades, dtype=np.float32)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "gate_dataset.npz")
    np.savez(
        out_path,
        features=gate_features.astype(np.float32),
        delta_ade=delta_ades,
        rl_ade=np.asarray(rl_ades, dtype=np.float32),
        corr_ade=np.asarray(corr_ades, dtype=np.float32),
        tokens=np.asarray(out_tokens),
        logs=np.asarray(out_logs),
    )
    summary = {
        "samples": int(len(delta_ades)),
        "feature_dim": int(gate_features.shape[1]),
        "mean_rl_ade": round(float(np.mean(rl_ades)), 5),
        "mean_corr_ade": round(float(np.mean(corr_ades)), 5),
        "mean_delta_ade": round(float(delta_ades.mean()), 5),
        "improved_fraction": round(float((delta_ades < 0).mean()), 4),
        "elapsed": round(time.time() - started, 1),
    }
    with open(
        os.path.join(args.out_dir, "gate_dataset_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
