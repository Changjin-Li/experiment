"""Train the coupled video/action memory latent initializer."""

from __future__ import annotations

import argparse
import json
import math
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
from memwam.injection.latent_init.network import (
    CoupledLatentInitializer,
    coupled_initialization_loss,
    denormalize_action_poses,
)
from memwam.injection.spectral import band_relative_mse, radial_band_masks

DEFAULT_PAIRS = "outputs/injection/pairs_trainval.json"
DEFAULT_ACTION_CACHE = "outputs/injection/action_refiner/trainval_features.npz"
DEFAULT_OUT = "outputs/latent_init/joint_init"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_triplet(value) -> tuple[float, float, float]:
    if isinstance(value, (list, tuple)):
        values = [float(item) for item in value]
    else:
        values = [float(item) for item in str(value).split(",")]
    if len(values) != 3:
        raise ValueError(f"expected three values, got {value}")
    return values[0], values[1], values[2]


def loss_weights(args) -> dict[str, float]:
    return {
        "video_prior": float(args.loss_video_prior),
        "video_band": float(args.loss_video_band),
        "video_nll": float(args.loss_video_nll),
        "action_ade": float(args.loss_action_ade),
        "action_fde": float(args.loss_action_fde),
        "action_heading": float(args.loss_action_heading),
        "action_nll": float(args.loss_action_nll),
        "joint_confidence": float(args.loss_joint_confidence),
        "correction_reg": float(args.loss_correction_reg),
    }


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def model_inputs(batch: dict) -> dict:
    return {
        "video_memory": batch["video_memory"],
        "current_latent": batch["current_latent"],
        "context": batch["context"],
        "action_prior_norm": batch["action_prior_norm"],
        "action_anchor_norm": batch["action_anchor_norm"],
        "video_reliability": batch["video_reliability"],
        "video_variance": batch["video_variance"],
        "video_band_precision": batch["video_band_precision"],
        "retime": batch["retime"],
        "frame_confidence": batch["frame_confidence"],
        "action_weights": batch["action_weights"],
        "action_precision": batch["action_precision"],
        "behavior": batch["behavior"],
        "active": batch["active"],
    }


def compute_metrics(
    outputs: dict,
    target_latent: torch.Tensor,
    target_action_norm: torch.Tensor,
) -> dict[str, float]:
    active = outputs["active"].float()
    count = active.sum().clamp_min(1.0)
    target = target_latent.float()
    prior = outputs["video_prior"].float()
    base = outputs["video_base"].float()
    pred_future = prior[:, :, 1:] if target.shape[2] > 1 else prior
    target_future = target[:, :, 1:] if target.shape[2] > 1 else target
    base_future = base[:, :, 1:] if target.shape[2] > 1 else base
    future_reliability = (
        outputs["video_reliability"][:, None, 1:]
        if target.shape[2] > 1
        else outputs["video_reliability"][:, None]
    )
    weight = (future_reliability.clamp(0.0, 1.0) + 0.05).expand_as(pred_future)
    error = (pred_future - target_future) ** 2
    base_error = (base_future - target_future) ** 2
    weighted_mse = (error * weight).sum(dim=(1, 2, 3, 4)) / weight.sum(
        dim=(1, 2, 3, 4)
    ).clamp_min(1e-6)
    weighted_base_mse = (base_error * weight).sum(dim=(1, 2, 3, 4)) / weight.sum(
        dim=(1, 2, 3, 4)
    ).clamp_min(1e-6)
    unweighted_mse = error.flatten(1).mean(dim=1)
    unweighted_base_mse = base_error.flatten(1).mean(dim=1)
    video_improved = (weighted_mse < weighted_base_mse - 1e-9).float()
    masks = radial_band_masks(
        int(pred_future.shape[-2]),
        int(pred_future.shape[-1]),
        int(outputs["video_band_gains"].shape[1]),
        pred_future.device,
    )
    band_relative = band_relative_mse(pred_future, target_future, masks=masks).mean(dim=1)

    target_action = target_action_norm.float()
    pred_action = outputs["action_prior_norm"].float()
    anchor_action = outputs["action_anchor_norm"].float()
    pred_phys = denormalize_action_poses(pred_action)
    anchor_phys = denormalize_action_poses(anchor_action)
    target_phys = denormalize_action_poses(target_action)
    step_weight = outputs["action_weights"].float() + 0.05
    weight_sum = step_weight.sum(dim=1)
    pred_xy = (pred_phys[..., :2] - target_phys[..., :2]).pow(2).sum(dim=-1)
    anchor_xy = (anchor_phys[..., :2] - target_phys[..., :2]).pow(2).sum(dim=-1)
    ade = (step_weight * torch.sqrt(pred_xy + 1e-6)).sum(dim=1) / weight_sum
    anchor_ade = (step_weight * torch.sqrt(anchor_xy + 1e-6)).sum(dim=1) / weight_sum
    fde = torch.sqrt(pred_xy[:, -1] + 1e-6)
    anchor_fde = torch.sqrt(anchor_xy[:, -1] + 1e-6)
    heading_diff = pred_phys[..., 2] - target_phys[..., 2]
    heading_diff = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff)).abs()
    heading = (step_weight * heading_diff).sum(dim=1) / weight_sum
    action_improved = (ade < anchor_ade - 1e-9).float()

    def scalar(values: torch.Tensor) -> float:
        return float(((values * active).sum() / count).item())

    return {
        "video_weighted_mse": scalar(weighted_mse),
        "video_anchor_weighted_mse": scalar(weighted_base_mse),
        "video_unweighted_mse": scalar(unweighted_mse),
        "video_anchor_unweighted_mse": scalar(unweighted_base_mse),
        "video_mse_delta": scalar(weighted_mse - weighted_base_mse),
        "video_improved_fraction": scalar(video_improved),
        "video_band_relative": scalar(band_relative),
        "action_ade": scalar(ade),
        "action_anchor_ade": scalar(anchor_ade),
        "action_ade_delta": scalar(ade - anchor_ade),
        "action_fde": scalar(fde),
        "action_anchor_fde": scalar(anchor_fde),
        "action_heading": scalar(heading),
        "action_improved_fraction": scalar(action_improved),
        "video_beta_mean": scalar(outputs["video_beta"].float()),
        "action_beta_mean": scalar(outputs["action_beta"].float()),
        "joint_confidence_mean": scalar(outputs["joint_confidence"].float()),
    }


def evaluate(
    model: CoupledLatentInitializer,
    loader: DataLoader,
    device: torch.device,
    weights: dict[str, float],
    max_batches: int = 0,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    samples = 0.0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            batch = move_batch(batch, device)
            outputs = model(**model_inputs(batch))
            losses = coupled_initialization_loss(
                outputs,
                batch["target_latent"],
                batch["action_target_norm"],
                weights=weights,
            )
            metrics = compute_metrics(
                outputs, batch["target_latent"], batch["action_target_norm"]
            )
            metrics["loss"] = float(losses["loss"].item())
            count = float(outputs["active"].sum().item())
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value) * count
            samples += count
    model.train()
    divisor = max(samples, 1.0)
    return {key: value / divisor for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--pairs", default=DEFAULT_PAIRS)
    parser.add_argument("--action-cache", default=DEFAULT_ACTION_CACHE)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--video-hidden", type=int, default=128)
    parser.add_argument("--action-hidden", type=int, default=128)
    parser.add_argument("--latent-channels", type=int, default=48)
    parser.add_argument("--latent-frames", type=int, default=3)
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--context-dim", type=int, default=9)
    parser.add_argument("--behavior-dim", type=int, default=20)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--grid-h", type=int, default=4)
    parser.add_argument("--grid-w", type=int, default=6)
    parser.add_argument("--fusion-layers", type=int, default=2)
    parser.add_argument("--fusion-heads", type=int, default=8)
    parser.add_argument("--fusion-ffn", type=int, default=512)
    parser.add_argument("--spatial-gains", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--beta-min", type=float, default=0.0)
    parser.add_argument("--beta-max", type=float, default=0.8)
    parser.add_argument("--action-beta-min", type=float, default=0.0)
    parser.add_argument("--action-beta-max", type=float, default=0.8)
    parser.add_argument("--max-video-correction", type=float, default=0.25)
    parser.add_argument(
        "--max-action-correction", default="0.03,0.015,0.02"
    )
    parser.add_argument("--retime-frames", type=int, default=9)
    parser.add_argument("--loss-video-prior", type=float, default=1.0)
    parser.add_argument("--loss-video-band", type=float, default=0.5)
    parser.add_argument("--loss-video-nll", type=float, default=0.05)
    parser.add_argument("--loss-action-ade", type=float, default=1.0)
    parser.add_argument("--loss-action-fde", type=float, default=0.5)
    parser.add_argument("--loss-action-heading", type=float, default=0.5)
    parser.add_argument("--loss-action-nll", type=float, default=0.05)
    parser.add_argument("--loss-joint-confidence", type=float, default=0.1)
    parser.add_argument("--loss-correction-reg", type=float, default=1.0e-3)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("pairs", "action_cache", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(int(args.num_threads), 1))
    torch.manual_seed(int(args.seed))
    device = torch.device(args.device)

    entries, skipped = build_joint_entries(
        args.pairs,
        args.action_cache,
        horizon=int(args.action_horizon),
        behavior_dim=int(args.behavior_dim),
        max_records=int(args.max_records),
    )
    log(f"joint entries={len(entries)} skipped={skipped}")
    if not entries:
        raise RuntimeError(
            "no joint training entries found; check pairs/action cache paths"
        )
    train_entries, val_entries = split_entries(
        entries, float(args.val_fraction), int(args.seed)
    )
    log(f"train={len(train_entries)} val={len(val_entries)}")
    dataset_kwargs = {
        "latent_channels": int(args.latent_channels),
        "latent_frames": int(args.latent_frames),
        "bands": int(args.bands),
        "retime_frames": int(args.retime_frames),
        "action_horizon": int(args.action_horizon),
        "context_dim": int(args.context_dim),
        "behavior_dim": int(args.behavior_dim),
    }
    train_loader = DataLoader(
        JointLatentInitDataset(train_entries, **dataset_kwargs),
        batch_size=max(int(args.batch_size), 1),
        shuffle=True,
        drop_last=False,
        num_workers=max(int(args.num_workers), 0),
    )
    val_loader = (
        DataLoader(
            JointLatentInitDataset(val_entries, **dataset_kwargs),
            batch_size=max(int(args.batch_size), 1),
            shuffle=False,
            drop_last=False,
            num_workers=max(int(args.num_workers), 0),
        )
        if val_entries
        else None
    )
    model_kwargs = {
        "context_dim": int(args.context_dim),
        "behavior_dim": int(args.behavior_dim),
        "latent_channels": int(args.latent_channels),
        "latent_frames": int(args.latent_frames),
        "bands": int(args.bands),
        "action_horizon": int(args.action_horizon),
        "action_dim": 3,
        "hidden_dim": int(args.hidden_dim),
        "video_hidden": int(args.video_hidden),
        "action_hidden": int(args.action_hidden),
        "rank": int(args.rank),
        "grid": (int(args.grid_h), int(args.grid_w)),
        "fusion_layers": int(args.fusion_layers),
        "fusion_heads": int(args.fusion_heads),
        "fusion_ffn": int(args.fusion_ffn),
        "spatial_gains": int(args.spatial_gains),
        "dropout": float(args.dropout),
        "beta_min": float(args.beta_min),
        "beta_max": float(args.beta_max),
        "action_beta_min": float(args.action_beta_min),
        "action_beta_max": float(args.action_beta_max),
        "max_video_correction": float(args.max_video_correction),
        "max_action_correction": parse_triplet(args.max_action_correction),
    }
    with torch.device(device):
        model = CoupledLatentInitializer(**model_kwargs)
    params = sum(parameter.numel() for parameter in model.parameters())
    log(f"model params={params / 1e6:.3f}M config={model.config()}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    steps_per_epoch = max(math.ceil(len(train_loader.dataset) / max(int(args.batch_size), 1)), 1)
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
    weights = loss_weights(args)
    best_val = float("inf")
    history = []
    global_step = 0
    started = time.time()
    for epoch in range(int(args.epochs)):
        model.train()
        running: dict[str, float] = {}
        samples = 0.0
        for batch in train_loader:
            batch = move_batch(batch, device)
            outputs = model(**model_inputs(batch))
            losses = coupled_initialization_loss(
                outputs,
                batch["target_latent"],
                batch["action_target_norm"],
                weights=weights,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            if float(args.grad_clip) > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(args.grad_clip)
                )
            optimizer.step()
            scheduler.step()
            global_step += 1
            count = float(outputs["active"].sum().item())
            for key, value in losses.items():
                running[key] = running.get(key, 0.0) + float(value.item()) * count
            samples += count
        train_metrics = {
            key: value / max(samples, 1.0) for key, value in running.items()
        }
        val_metrics = (
            evaluate(model, val_loader, device, weights)
            if val_loader is not None
            else train_metrics
        )
        monitored = float(val_metrics.get("loss", train_metrics.get("loss", 1.0)))
        history.append(
            {
                "epoch": epoch + 1,
                "train": train_metrics,
                "val": val_metrics,
                "lr": scheduler.get_last_lr()[0],
                "elapsed": time.time() - started,
            }
        )
        if monitored < best_val:
            best_val = monitored
            torch.save(
                {
                    "config": model.config(),
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                },
                os.path.join(args.out, "checkpoint_best.pt"),
            )
        if int(args.log_every) > 0 and (
            (epoch + 1) % int(args.log_every) == 0 or epoch + 1 == int(args.epochs)
        ):
            log(
                f"epoch={epoch + 1}/{args.epochs} "
                f"train_loss={train_metrics.get('loss', 0.0):.4f} "
                f"val_loss={val_metrics.get('loss', 0.0):.4f} "
                f"val_video_mse={val_metrics.get('video_weighted_mse', 0.0):.4f} "
                f"val_action_ade={val_metrics.get('action_ade', 0.0):.4f} "
                f"anchor_ade={val_metrics.get('action_anchor_ade', 0.0):.4f} "
                f"elapsed={time.time() - started:.0f}s"
            )
    torch.save(
        {
            "config": model.config(),
            "state_dict": model.state_dict(),
            "args": vars(args),
            "epoch": int(args.epochs),
            "history": history,
        },
        os.path.join(args.out, "checkpoint_last.pt"),
    )
    summary = {
        "entries": len(entries),
        "train_entries": len(train_entries),
        "val_entries": len(val_entries),
        "skipped": skipped,
        "params": params,
        "best_val_loss": best_val,
        "best_val_metrics": min(history, key=lambda item: item["val"].get("loss", 1e9))["val"]
        if history
        else {},
        "history": history,
        "elapsed": time.time() - started,
    }
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    log(f"done best_val_loss={best_val:.4f} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
