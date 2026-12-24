"""Prepare the refined trainval action base for memory trajectory training.

The deployment action policy is a strong memory-refined policy, while the
original trainval baseline is weaker. Training the trajectory transformer on a
matching refined trainval base aligns the residual distribution between training
and navtest deployment.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import normalize_action_poses

DEFAULT_FEATURES = (
    "outputs/memwam/memory_policy_gate/a2_refiner/trainval_features_high.npz"
)
DEFAULT_ACTIONS = (
    "outputs/memwam/memory_policy_gate/a2_refiner/refined_trainval/pred_actions"
)
DEFAULT_OUT = "outputs/memwam/memory_trajectory_transformer/base_data"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--actions", default=DEFAULT_ACTIONS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("features", "actions", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    started = time.time()
    with np.load(args.features, allow_pickle=True) as data:
        tokens = data["tokens"].astype(str).tolist()

    def load_one(token: str) -> np.ndarray:
        path = os.path.join(args.actions, f"{token}.npy")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        physical = np.load(path).astype(np.float32).reshape(8, 3)
        return normalize_action_poses(physical)

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        normalized = list(pool.map(load_one, tokens))
    normalized = np.stack(normalized, axis=0).astype(np.float32)
    out_path = os.path.join(args.out, "trainval_refined_base_norm.npz")
    np.savez(out_path, tokens=np.asarray(tokens), baseline_norm=normalized)
    save_json(
        os.path.join(args.out, "summary.json"),
        {
            "samples": len(tokens),
            "actions": args.actions,
            "features": args.features,
            "elapsed": time.time() - started,
        },
        config=vars(args),
    )
    log(f"saved {out_path} samples={len(tokens)} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
