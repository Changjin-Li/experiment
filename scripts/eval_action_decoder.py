"""Evaluate the cross-modal action decoder from cached navtest features."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dcrm.experiments.provenance import save_json
from dcrm.injection.action_decoder import load_action_decoder
from dcrm.injection.action_memory import normalize_action_poses


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--feature-cache", required=False, default="")
    parser.add_argument("--decoder", required=False, default="")
    parser.add_argument("--base-actions", default="outputs/official_eval/navtest/pred_actions")
    parser.add_argument("--out", default="outputs/evaluation/navtest_action_decoder")
    parser.add_argument("--refine-blend", type=float, default=0.75)
    parser.add_argument("--link-baseline", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        import yaml as yaml_mod

        config = yaml_mod.safe_load(open(args.config)) or {}
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)
    if not args.feature_cache or not args.decoder:
        raise SystemExit("--feature-cache and --decoder are required")
    import torch

    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out, "filters"), exist_ok=True)
    base_tokens = sorted(
        name[:-4]
        for name in os.listdir(args.base_actions)
        if name.endswith(".npy")
    )
    data = np.load(args.feature_cache, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    features = torch.from_numpy(data["features"].astype(np.float32))
    base_phys = data["base_phys"].astype(np.float32)
    prior_norm = torch.from_numpy(data["prior_norm"].astype(np.float32))
    prior_weights = torch.from_numpy(data["prior_weights"].astype(np.float32))
    quality = torch.from_numpy(data["quality"].astype(np.float32))
    model, config = load_action_decoder(args.decoder, device="cpu")
    plans = {}
    started = time.time()
    with torch.no_grad():
        for start in range(0, len(tokens), 512):
            end = min(start + 512, len(tokens))
            batch_base_norm = torch.from_numpy(
                np.stack(
                    [normalize_action_poses(pose) for pose in base_phys[start:end]],
                    axis=0,
                ).astype(np.float32)
            )
            out = model(
                features[start:end],
                batch_base_norm,
                prior_norm[start:end],
                prior_weights[start:end],
                quality=quality[start:end],
            )
            corrected = (
                base_phys[start:end]
                + float(args.refine_blend) * out["effective_delta"].numpy()
            ).astype(np.float32)
            for offset, token in enumerate(tokens[start:end]):
                np.save(os.path.join(pred_dir, f"{token}.npy"), corrected[offset])
                plans[str(token)] = {
                    "gate_scene": float(out["gate_scene"][offset]),
                    "delta_abs_mean": float(
                        np.mean(np.abs(out["effective_delta"][offset].numpy()))
                    ),
                }
    log(f"decoder predictions={len(plans)} elapsed={time.time() - started:.1f}s")
    active = sorted(plans)
    active_set = set(active)
    linked = 0
    if args.link_baseline:
        for token in base_tokens:
            target = os.path.join(pred_dir, f"{token}.npy")
            if os.path.exists(target):
                continue
            source = os.path.join(args.base_actions, f"{token}.npy")
            if not os.path.exists(source):
                continue
            try:
                os.link(source, target)
            except OSError:
                with open(source, "rb") as f_in, open(target, "wb") as f_out:
                    f_out.write(f_in.read())
            linked += 1
    with open(os.path.join(args.out, "filters", "active_tokens.yaml"), "w") as handle:
        yaml.safe_dump({"tokens": active}, handle, sort_keys=False)
    summary = {
        "official_tokens": len(base_tokens),
        "active_tokens": len(active),
        "linked_baseline": linked,
        "refine_blend": float(args.refine_blend),
        "model_config": config,
    }
    save_json(os.path.join(args.out, "refiner_summary.json"), summary, config=vars(args))
    log(f"done active={len(active)} linked={linked}")


if __name__ == "__main__":
    main()
