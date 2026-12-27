"""Train the memory-route grounded multi-proposal trajectory planner."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.data import load_packed_records
from memwam.memflow.route_planner import (
    RouteGroundedPlanner,
    route_planner_loss,
)
from memwam.memflow.route_planner_data import (
    RoutePlannerDataset,
    split_planner_records,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def model_inputs(batch: dict) -> dict:
    keys = (
        "visual",
        "points",
        "speeds",
        "sigmas",
        "cand_features",
        "cand_valid",
        "route_bev",
        "action_modes",
        "action_mode_weights",
        "retrieval_candidates",
        "static_features",
        "behavior_features",
        "prior",
        "prior_weights",
        "quality",
        "context",
        "proprio",
    )
    return {key: batch[key] for key in keys}


def evaluate(
    model: RouteGroundedPlanner,
    loader: DataLoader,
    device: torch.device,
    loss_kwargs: dict,
    max_batches: int = 0,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    samples = 0.0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if max_batches > 0 and index >= max_batches:
                break
            batch = move_batch(batch, device)
            outputs = model(**model_inputs(batch))
            metrics = route_planner_loss(
                outputs, batch["target_physical"], **loss_kwargs
            )
            batch_size = int(batch["visual"].shape[0])
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value.item()) * batch_size
            samples += batch_size
    model.train()
    divisor = max(samples, 1.0)
    return {key: value / divisor for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--packed_cache", default="/tmp/memflow_packed")
    parser.add_argument("--visual_tokens", default="outputs/memflow/visual_tokens_trainval.npy")
    parser.add_argument("--route_candidates", default="outputs/memflow/route_candidates_trainval.npz")
    parser.add_argument("--route_bev_sidecar", default="outputs/memflow/route_bev_trainval.npz")
    parser.add_argument("--retrieval_sidecar", default="outputs/memflow/retrieval_posterior_trainval.npz")
    parser.add_argument("--out", default="outputs/memflow/route_planner_train")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val_fraction", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--query_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--mixture_tau", type=float, default=1.0)
    parser.add_argument("--free_proposals", type=int, default=2)
    parser.add_argument("--speed_anchors", default="0.5,1.0,1.5")
    parser.add_argument("--imitation_weight", type=float, default=1.0)
    parser.add_argument("--utility_weight", type=float, default=0.5)
    parser.add_argument("--ranking_weight", type=float, default=0.2)
    parser.add_argument("--yaw_weight", type=float, default=0.2)
    parser.add_argument("--smooth_weight", type=float, default=0.05)
    parser.add_argument("--softmin_tau", type=float, default=0.2)
    parser.add_argument("--ranking_tau", type=float, default=0.4)
    parser.add_argument("--mean_weight", type=float, default=1.0)
    parser.add_argument("--mean_yaw_weight", type=float, default=0.2)
    parser.add_argument("--soft_mean_weight", type=float, default=1.0)
    parser.add_argument("--soft_mean_yaw_weight", type=float, default=0.2)
    parser.add_argument("--mixture_weight", type=float, default=1.0)
    parser.add_argument("--mixture_yaw_weight", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--limit_batches", type=int, default=0)
    parser.add_argument("--init_from", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "visual_tokens",
        "route_candidates",
        "route_bev_sidecar",
        "retrieval_sidecar",
        "out",
        "init_from",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    torch.set_num_threads(max(int(args.num_threads), 1))
    device = torch.device(args.device)
    records = load_packed_records(args.packed_cache)
    train_records, val_records = split_planner_records(
        records, float(args.val_fraction), int(args.seed)
    )
    log(f"records={len(records)} train={len(train_records)} val={len(val_records)}")

    def make_dataset(subset):
        return RoutePlannerDataset(
            subset,
            split="trainval",
            visual_tokens=args.visual_tokens,
            route_candidates=args.route_candidates,
            route_bev_sidecar=args.route_bev_sidecar,
            retrieval_sidecar=args.retrieval_sidecar,
            packed_cache=args.packed_cache,
        )

    train_dataset = make_dataset(train_records)
    val_dataset = make_dataset(val_records) if val_records else None
    candidate_count = int(
        train_dataset.candidates["arrays"]["valid"].shape[1]
    )
    visual = train_dataset.visual
    visual_dim = int(visual.shape[2])
    visual_tokens = int(visual.shape[1])
    route_channels = int(
        train_dataset.route_bev["arrays"]["route_bev"].shape[1]
    )
    route_size = int(
        train_dataset.route_bev["arrays"]["route_bev"].shape[2]
    )
    model_kwargs = {
        "visual_dim": visual_dim,
        "visual_tokens": visual_tokens,
        "route_channels": route_channels,
        "route_size": route_size,
        "candidate_count": candidate_count,
        "centerline_points": 81,
        "centerline_step": 0.5,
        "speed_anchors": [
            float(v) for v in str(args.speed_anchors).split(",") if v.strip()
        ],
        "free_proposals": int(args.free_proposals),
        "d_model": int(args.d_model),
        "heads": int(args.heads),
        "layers": int(args.layers),
        "query_layers": int(args.query_layers),
        "dropout": float(args.dropout),
        "mixture_tau": float(args.mixture_tau),
    }
    model = RouteGroundedPlanner(**model_kwargs).to(device)
    if args.init_from:
        payload = torch.load(args.init_from, map_location=device, weights_only=False)
        report = model.load_state_dict(payload["state_dict"], strict=False)
        log(
            f"initialized from {args.init_from} "
            f"missing={len(report.missing_keys)} unexpected={len(report.unexpected_keys)}"
        )
    params = sum(p.numel() for p in model.parameters())
    log(
        f"model d_model={args.d_model} layers={args.layers} "
        f"candidates={candidate_count} params={params / 1e6:.2f}M"
    )
    loader_kwargs = {
        "num_workers": max(int(args.num_workers), 0),
        "pin_memory": True,
    }
    if int(args.num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_dataset,
        batch_size=max(int(args.batch_size), 1),
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=max(int(args.batch_size), 1),
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )
        if val_dataset is not None
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        betas=(0.9, 0.95),
    )
    steps_per_epoch = max(
        math.ceil(len(train_records) / max(int(args.batch_size), 1)), 1
    )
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
    loss_kwargs = {
        "imitation_weight": float(args.imitation_weight),
        "utility_weight": float(args.utility_weight),
        "ranking_weight": float(args.ranking_weight),
        "yaw_weight": float(args.yaw_weight),
        "smooth_weight": float(args.smooth_weight),
        "softmin_tau": float(args.softmin_tau),
        "ranking_tau": float(args.ranking_tau),
        "mean_weight": float(args.mean_weight),
        "mean_yaw_weight": float(args.mean_yaw_weight),
        "soft_mean_weight": float(args.soft_mean_weight),
        "soft_mean_yaw_weight": float(args.soft_mean_yaw_weight),
        "mixture_weight": float(args.mixture_weight),
        "mixture_yaw_weight": float(args.mixture_yaw_weight),
    }
    history = []
    best_val = float("inf")
    global_step = 0
    started = time.time()
    for epoch in range(int(args.epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running: dict[str, float] = {}
        samples = 0.0
        for batch_index, batch in enumerate(train_loader):
            if int(args.limit_batches) > 0 and batch_index >= int(args.limit_batches):
                break
            batch = move_batch(batch, device)
            batch_size = int(batch["visual"].shape[0])
            with torch.autocast(
                device_type="cuda" if str(device).startswith("cuda") else "cpu",
                dtype=torch.bfloat16,
                enabled=str(device).startswith("cuda"),
            ):
                outputs = model(**model_inputs(batch))
                metrics = route_planner_loss(
                    outputs, batch["target_physical"], **loss_kwargs
                )
            metrics["loss"].backward()
            if float(args.grad_clip) > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(args.grad_clip)
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + float(value.item()) * batch_size
            samples += batch_size
            if int(args.log_every) > 0 and global_step % int(args.log_every) == 0:
                row = {k: v / max(samples, 1.0) for k, v in running.items()}
                log(
                    f"step={global_step} loss={row['loss']:.4f} "
                    f"best={row['best_ade']:.3f} sel={row['selected_ade']:.3f} "
                    f"mean={row.get('mean_ade', 0.0):.3f} "
                    f"soft={row.get('soft_mean_ade', 0.0):.3f} "
                    f"mix={row.get('mixture_ade', 0.0):.3f} "
                    f"free={row['free_best_ade']:.3f} "
                    f"util={row['utility']:.3f} rank={row['ranking']:.3f} "
                    f"elapsed={time.time() - started:.0f}s"
                )
        train_metrics = {
            key: value / max(samples, 1.0) for key, value in running.items()
        }
        val_metrics = (
            evaluate(
                model,
                val_loader,
                device,
                loss_kwargs,
                max_batches=int(args.limit_batches),
            )
            if val_loader is not None
            else train_metrics
        )
        monitored = float(
            min(
                val_metrics.get("mean_ade", 1.0),
                val_metrics.get("soft_mean_ade", 1.0),
                val_metrics.get("mixture_ade", 1.0),
            )
        )
        entry = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "val": val_metrics,
            "step": global_step,
            "elapsed": time.time() - started,
        }
        history.append(entry)
        if monitored < best_val:
            best_val = monitored
            torch.save(
                {
                    "model_class": "route_planner",
                    "config": model.config(),
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                },
                os.path.join(args.out, "checkpoint_best.pt"),
            )
        torch.save(
            {
                "model_class": "route_planner",
                "config": model.config(),
                "state_dict": model.state_dict(),
                "args": vars(args),
                "epoch": epoch + 1,
                "history": history,
            },
            os.path.join(args.out, "checkpoint_last.pt"),
        )
        log(
            f"epoch={epoch + 1}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_best={val_metrics.get('best_ade', 0.0):.3f} "
            f"val_sel={val_metrics.get('selected_ade', 0.0):.3f} "
            f"val_mean={val_metrics.get('mean_ade', 0.0):.3f} "
            f"val_soft={val_metrics.get('soft_mean_ade', 0.0):.3f} "
            f"val_mix={val_metrics.get('mixture_ade', 0.0):.3f} "
            f"val_free={val_metrics.get('free_best_ade', 0.0):.3f} "
            f"elapsed={time.time() - started:.0f}s"
        )
    summary = {
        "model_class": "route_planner",
        "records": len(records),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "parameters": params,
        "best_val": best_val,
        "history": history,
        "elapsed": time.time() - started,
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(f"done best_val={best_val:.4f} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
