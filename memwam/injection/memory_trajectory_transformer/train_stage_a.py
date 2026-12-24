"""Stage-A supervised multi-hypothesis training of the memory trajectory transformer."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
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
from memwam.injection.memory_trajectory_transformer.data import (
    DEFAULT_TRAINVAL_BASE,
    DEFAULT_TRAINVAL_FEATURES,
    TokenTensorDataset,
    denormalize_poses_torch,
    load_trainval_tokens,
)
from memwam.injection.memory_trajectory_transformer.model import (
    MemoryTrajectoryTransformer,
    trajectory_loss,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def make_split(tensors: dict, val_log_fraction: float, seed: int):
    unique_logs = sorted(set(tensors["logs"]))
    rng = np.random.default_rng(int(seed))
    shuffled = list(unique_logs)
    rng.shuffle(shuffled)
    val_count = max(1, int(math.ceil(len(shuffled) * float(val_log_fraction))))
    val_logs = set(shuffled[:val_count])
    train_indices = [
        index for index, log in enumerate(tensors["logs"]) if log not in val_logs
    ]
    val_indices = [
        index for index, log in enumerate(tensors["logs"]) if log in val_logs
    ]
    log(
        f"logs={len(unique_logs)} val_logs={len(val_logs)} "
        f"train_samples={len(train_indices)} val_samples={len(val_indices)}"
    )
    return train_indices, val_indices


def evaluate(model, loader, device, max_batches: int = 0):
    model.eval()
    totals = {"loss": 0.0, "ade": 0.0, "fde": 0.0, "base": 0.0, "samples": 0}
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            base_phys = denormalize_poses_torch(batch["base_norm"])
            target_phys = denormalize_poses_torch(batch["target_norm"])
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                outputs = model(
                    batch["video_tokens"],
                    batch["meta_features"],
                    batch["prior_tokens"],
                    batch["reliability_stats"],
                    batch["base_norm"],
                )
            losses = trajectory_loss(
                outputs, base_phys=base_phys, target_phys=target_phys
            )
            count = int(batch["base_norm"].shape[0])
            totals["loss"] += float(losses["loss"].item()) * count
            totals["ade"] += float(losses["best_ade"].item()) * count
            totals["fde"] += float(losses["best_fde"].item()) * count
            base_ade = (base_phys[..., :2] - target_phys[..., :2]).norm(dim=-1)
            totals["base"] += float(base_ade.mean().item()) * count
            totals["samples"] += count
    samples = max(int(totals["samples"]), 1)
    model.train()
    return {key: value / samples for key, value in totals.items() if key != "samples"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--features", default=DEFAULT_TRAINVAL_FEATURES)
    parser.add_argument("--base", default=DEFAULT_TRAINVAL_BASE)
    parser.add_argument(
        "--out", default="outputs/memwam/memory_trajectory_transformer/stage_a_refined"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-log-fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--encoder-blocks", type=int, default=8)
    parser.add_argument("--decoder-blocks", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--ffn-dim", type=int, default=4096)
    parser.add_argument("--num-modes", type=int, default=4)
    parser.add_argument("--max-dx", type=float, default=3.0)
    parser.add_argument("--max-dy", type=float, default=1.0)
    parser.add_argument("--max-dyaw", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("features", "base", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(args.device)
    tensors = load_trainval_tokens(features_path=args.features, base_path=args.base)
    train_indices, val_indices = make_split(tensors, args.val_log_fraction, args.seed)
    train_dataset = TokenTensorDataset(tensors, train_indices)
    val_dataset = TokenTensorDataset(tensors, val_indices)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )
    model = MemoryTrajectoryTransformer(
        hidden_dim=int(args.hidden_dim),
        encoder_blocks=int(args.encoder_blocks),
        decoder_blocks=int(args.decoder_blocks),
        num_heads=int(args.num_heads),
        ffn_dim=int(args.ffn_dim),
        num_modes=int(args.num_modes),
        max_dx=float(args.max_dx),
        max_dy=float(args.max_dy),
        max_dyaw=float(args.max_dyaw),
    ).to(device)
    params = sum(parameter.numel() for parameter in model.parameters())
    log(f"model params={params / 1e6:.2f}M config={model.config()}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = max(int(args.epochs) * steps_per_epoch, 1)
    warmup_steps = max(int(args.warmup_steps), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(
            max(total_steps - warmup_steps, 1)
        )
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_val = float("inf")
    history = []
    global_step = 0
    started = time.time()
    for epoch in range(int(args.epochs)):
        model.train()
        running = {"loss": 0.0, "ade": 0.0, "fde": 0.0, "samples": 0}
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            base_phys = denormalize_poses_torch(batch["base_norm"])
            target_phys = denormalize_poses_torch(batch["target_norm"])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                outputs = model(
                    batch["video_tokens"],
                    batch["meta_features"],
                    batch["prior_tokens"],
                    batch["reliability_stats"],
                    batch["base_norm"],
                )
            losses = trajectory_loss(
                outputs, base_phys=base_phys, target_phys=target_phys
            )
            losses["loss"].backward()
            if float(args.grad_clip) > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(args.grad_clip)
                )
            optimizer.step()
            scheduler.step()
            global_step += 1
            count = int(batch["base_norm"].shape[0])
            running["loss"] += float(losses["loss"].item()) * count
            running["ade"] += float(losses["best_ade"].item()) * count
            running["fde"] += float(losses["best_fde"].item()) * count
            running["samples"] += count
        train_metrics = {
            key: value / max(int(running["samples"]), 1)
            for key, value in running.items()
            if key != "samples"
        }
        if (epoch + 1) % max(int(args.eval_every), 1) == 0:
            val_metrics = evaluate(model, val_loader, device)
            history.append(
                {
                    "epoch": epoch + 1,
                    "train": train_metrics,
                    "val": val_metrics,
                    "lr": scheduler.get_last_lr()[0],
                    "elapsed": time.time() - started,
                }
            )
            if val_metrics["ade"] < best_val:
                best_val = val_metrics["ade"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": model.config(),
                        "args": vars(args),
                        "epoch": epoch + 1,
                        "val_metrics": val_metrics,
                    },
                    os.path.join(args.out, "checkpoint_best.pt"),
                )
            if (epoch + 1) % max(int(args.log_every), 1) == 0 or epoch + 1 == int(
                args.epochs
            ):
                log(
                    f"epoch={epoch + 1}/{args.epochs} "
                    f"train_loss={train_metrics['loss']:.4f} "
                    f"train_ade={train_metrics['ade']:.4f} "
                    f"val_loss={val_metrics['loss']:.4f} "
                    f"val_ade={val_metrics['ade']:.4f} "
                    f"val_fde={val_metrics['fde']:.4f} "
                    f"val_base_ade={val_metrics['base']:.4f} "
                    f"elapsed={time.time() - started:.0f}s"
                )
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": model.config(),
            "args": vars(args),
            "epoch": int(args.epochs),
            "history": history,
        },
        os.path.join(args.out, "checkpoint_last.pt"),
    )
    with open(os.path.join(args.out, "history.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "params": params,
                "history": history,
                "best_val_ade": best_val,
                "elapsed": time.time() - started,
            },
            handle,
            indent=1,
        )
    log(f"done best_val_ade={best_val:.4f} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
