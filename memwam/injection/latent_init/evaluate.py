"""Evaluate a trained coupled memory latent initializer on joint pairs."""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.latent_init.data import (
    JointLatentInitDataset,
    build_joint_entries,
    split_entries,
)
from memwam.injection.latent_init.network import CoupledLatentInitializer
from memwam.injection.latent_init.train import evaluate

DEFAULT_CHECKPOINT = "outputs/latent_init/joint_init/checkpoint_best.pt"
DEFAULT_OUT = "outputs/latent_init/joint_eval"
DEFAULT_WEIGHTS = {
    "video_prior": 1.0,
    "video_band": 0.5,
    "video_nll": 0.05,
    "action_ade": 1.0,
    "action_fde": 0.5,
    "action_heading": 0.5,
    "action_nll": 0.05,
    "joint_confidence": 0.1,
    "correction_reg": 1e-3,
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pairs", default="outputs/injection/pairs_trainval.json")
    parser.add_argument(
        "--action-cache",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-batches", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("checkpoint", "pairs", "action_cache", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(int(args.num_threads), 1))
    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location=device)
    model_config = dict(payload["config"])
    with torch.device(device):
        model = CoupledLatentInitializer(**model_config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    log(
        f"loaded checkpoint={args.checkpoint} params="
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.3f}M"
    )
    entries, skipped = build_joint_entries(
        args.pairs,
        args.action_cache,
        horizon=int(model_config.get("action_horizon", 8)),
        behavior_dim=int(model_config.get("behavior_dim", 20)),
        max_records=int(args.max_records),
    )
    train_entries, val_entries = split_entries(
        entries, float(args.val_fraction), int(args.seed)
    )
    if args.split == "train":
        selected = train_entries
    elif args.split == "val":
        selected = val_entries if val_entries else train_entries
    else:
        selected = entries
    log(
        f"entries={len(entries)} split={args.split} selected={len(selected)} "
        f"skipped={skipped}"
    )
    if not selected:
        raise RuntimeError("no evaluation entries available")
    dataset = JointLatentInitDataset(
        selected,
        latent_channels=int(model_config.get("latent_channels", 48)),
        latent_frames=int(model_config.get("latent_frames", 3)),
        bands=int(model_config.get("bands", 4)),
        retime_frames=int(payload.get("args", {}).get("retime_frames", 9)),
        action_horizon=int(model_config.get("action_horizon", 8)),
        context_dim=int(model_config.get("context_dim", 9)),
        behavior_dim=int(model_config.get("behavior_dim", 20)),
    )
    loader = DataLoader(
        dataset,
        batch_size=max(int(args.batch_size), 1),
        shuffle=False,
        drop_last=False,
        num_workers=max(int(args.num_workers), 0),
    )
    metrics = evaluate(
        model,
        loader,
        device,
        weights=DEFAULT_WEIGHTS,
        max_batches=int(args.limit_batches),
    )
    summary = {
        "split": args.split,
        "entries": len(entries),
        "evaluated": len(selected),
        "skipped": skipped,
        "checkpoint": args.checkpoint,
        "metrics": metrics,
    }
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    log(
        f"video_mse={metrics.get('video_weighted_mse', 0.0):.4f} "
        f"anchor_mse={metrics.get('video_anchor_weighted_mse', 0.0):.4f} "
        f"action_ade={metrics.get('action_ade', 0.0):.4f} "
        f"anchor_ade={metrics.get('action_anchor_ade', 0.0):.4f} "
        f"video_improved={metrics.get('video_improved_fraction', 0.0):.3f} "
        f"action_improved={metrics.get('action_improved_fraction', 0.0):.3f}"
    )


if __name__ == "__main__":
    main()
