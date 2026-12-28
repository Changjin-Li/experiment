"""Train the MAC-Flow memory-conditioned coupled video-action flow prior."""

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
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.data import (
    MemFlowDataset,
    PackedMemFlowDataset,
    load_packed_records,
    load_records,
    split_records,
)
from memwam.memflow.flow_model import MemoryConditionedFlowPrior
from memwam.memflow.objectives import (
    coupled_initializer_loss,
    flow_matching_loss,
    sample_flow_state,
    spectral_initializer_loss,
)

DEFAULT_RECORDS = "outputs/memflow/joint_trainval.json"
DEFAULT_OUT = "outputs/memflow/train_joint"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


RETRIEVAL_KEYS = (
    "action_modes",
    "action_mode_weights",
    "candidate_features",
    "static_features",
    "behavior_features",
)
ROUTE_KEYS = ("route_bev",)


def model_inputs(batch: dict) -> dict:
    inputs = {
        "memory_latent": batch["memory_latent"],
        "current_latent": batch["current_latent"],
        "retime": batch["retime"],
        "retime_frames": int(batch["retime"].shape[1]),
        "frame_confidence": batch["frame_confidence"],
        "memory_reliability": batch["memory_reliability"],
        "memory_variance": batch["memory_variance"],
        "memory_band_precision": batch["memory_band_precision"],
        "action_prior_norm": batch["action_prior_norm"],
        "action_prior_weights": batch["action_prior_weights"],
        "action_quality": batch["action_quality"],
        "context": batch["context"],
        "proprio": batch["proprio"],
        "memory_mask": None,
    }
    for key in RETRIEVAL_KEYS + ROUTE_KEYS:
        if key in batch:
            inputs[key] = batch[key]
    return inputs


def evaluate(
    model: MemoryConditionedFlowPrior,
    loader: DataLoader,
    device: torch.device,
    video_weight: float,
    action_weight: float,
    max_batches: int = 0,
    spectral_band_weights=None,
    cross_static_weight: float = 1.0,
    cross_video_weight: float = 0.05,
    hypothesis_tau: float = 0.0002,
    mean_weight: float = 0.0,
    verifier_weight: float = 1.0,
    selector_weight: float = 0.05,
) -> dict[str, float]:
    model.eval()
    spectral = bool(getattr(model, "uses_spectral_initialization", False))
    coupled = bool(getattr(model, "uses_coupled_initialization", False))
    totals: dict[str, float] = {}
    samples = 0.0
    generator = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if max_batches > 0 and index >= max_batches:
                break
            batch = move_batch(batch, device)
            batch_size = int(batch["video_target"].shape[0])
            inputs = model_inputs(batch)
            inputs.pop("memory_mask")
            if not coupled:
                for key in RETRIEVAL_KEYS + ROUTE_KEYS:
                    inputs.pop(key, None)
            if spectral:
                outputs = model.predict_clean(
                    **inputs,
                    memory_mask=torch.ones(batch_size, device=device),
                )
                if coupled:
                    losses = coupled_initializer_loss(
                        outputs,
                        batch["video_target"],
                        batch["current_latent"],
                        batch["action_target"],
                        model.spectral_band_masks,
                        band_weights=spectral_band_weights
                        or (1.0, 0.5, 0.15, 0.05),
                        memory_reliability=batch["memory_reliability"],
                        action_weight=action_weight,
                        cross_static_weight=cross_static_weight,
                        cross_video_weight=cross_video_weight,
                        hypothesis_tau=hypothesis_tau,
                        mean_weight=mean_weight,
                        verifier_weight=verifier_weight,
                        selector_weight=selector_weight,
                    )
                else:
                    losses = spectral_initializer_loss(
                        outputs,
                        batch["video_target"],
                        batch["current_latent"],
                        batch["action_target"],
                        model.spectral_band_masks,
                        band_weights=spectral_band_weights
                        or (1.0, 0.5, 0.15, 0.05),
                        memory_reliability=batch["memory_reliability"],
                        action_weight=action_weight,
                    )
            else:
                timesteps = torch.full(
                    (batch_size,), 0.5, device=device, dtype=torch.float32
                )
                video_noisy, action_noisy, eps_video, eps_action = sample_flow_state(
                    batch["video_target"],
                    batch["action_target"],
                    timesteps,
                    generator=generator,
                )
                outputs = model(
                    video_latent=video_noisy,
                    action_latent=action_noisy,
                    timestep=timesteps,
                    **inputs,
                    memory_mask=torch.ones(batch_size, device=device),
                )
                losses = flow_matching_loss(
                    outputs,
                    batch["video_target"],
                    batch["action_target"],
                    eps_video,
                    eps_action,
                    video_weight=video_weight,
                    action_weight=action_weight,
                )
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.item()) * batch_size
            samples += batch_size
    model.train()
    divisor = max(samples, 1.0)
    return {key: value / divisor for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--records", default=DEFAULT_RECORDS)
    parser.add_argument("--packed-cache", default="")
    parser.add_argument("--retrieval-sidecar", default="")
    parser.add_argument("--route-sidecar", default="")
    parser.add_argument("--action-prior-sidecar", default="")
    parser.add_argument(
        "--model-class", choices=("flow", "spectral", "coupled"), default="flow"
    )
    parser.add_argument("--spectral-band-weights", default="1.0,0.5,0.15,0.05")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--resume", default="")
    parser.add_argument("--init-from", default="")
    parser.add_argument("--use-retrieval-posterior", type=int, default=1)
    parser.add_argument("--use-route-bev", type=int, default=0)
    parser.add_argument("--use-feature-head", type=int, default=0)
    parser.add_argument("--use-mean-head", type=int, default=0)
    parser.add_argument("--use-utility-verifier", type=int, default=0)
    parser.add_argument("--mean-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--persistent-workers", type=int, default=1)
    parser.add_argument("--pin-memory", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--video-weight", type=float, default=1.0)
    parser.add_argument("--action-weight", type=float, default=1.0)
    parser.add_argument("--cross-static-weight", type=float, default=1.0)
    parser.add_argument("--cross-video-weight", type=float, default=0.05)
    parser.add_argument("--hypothesis-tau", type=float, default=0.0002)
    parser.add_argument("--verifier-weight", type=float, default=1.0)
    parser.add_argument("--selector-weight", type=float, default=0.05)
    parser.add_argument("--plan-tokens", type=int, default=8)
    parser.add_argument("--hypotheses", type=int, default=4)
    parser.add_argument("--latent-channels", type=int, default=48)
    parser.add_argument("--latent-frames", type=int, default=3)
    parser.add_argument("--latent-height", type=int, default=24)
    parser.add_argument("--latent-width", type=int, default=42)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--action-dim", type=int, default=3)
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--context-dim", type=int, default=9)
    parser.add_argument("--proprio-dim", type=int, default=8)
    parser.add_argument("--patch-t", type=int, default=1)
    parser.add_argument("--patch-h", type=int, default=4)
    parser.add_argument("--patch-w", type=int, default=7)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--condition-depth", type=int, default=3)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--ffn-dim", type=int, default=3072)
    parser.add_argument("--modulation-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--memory-dropout", type=float, default=0.1)
    parser.add_argument("--retime-frames", type=int, default=9)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--limit-batches", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "records",
        "out",
        "resume",
        "init_from",
        "packed_cache",
        "retrieval_sidecar",
        "route_sidecar",
        "action_prior_sidecar",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    torch.set_num_threads(max(int(args.num_threads), 1))
    device = torch.device(args.device)
    packed_cache = args.packed_cache
    if packed_cache:
        records = load_packed_records(packed_cache)
        log(f"packed_cache={packed_cache}")
    else:
        records = load_records(args.records)
    if int(args.max_records) > 0:
        records = records[: int(args.max_records)]
    if not records:
        raise RuntimeError(f"no records in {args.records}")
    train_records, val_records = split_records(
        records, float(args.val_fraction), int(args.seed)
    )
    log(f"records={len(records)} train={len(train_records)} val={len(val_records)}")
    dataset_kwargs = {
        "latent_channels": int(args.latent_channels),
        "latent_frames": int(args.latent_frames),
        "action_horizon": int(args.action_horizon),
        "action_dim": int(args.action_dim),
        "bands": int(args.bands),
        "context_dim": int(args.context_dim),
        "proprio_dim": int(args.proprio_dim),
        "retime_frames": int(args.retime_frames),
        "retrieval_sidecar": str(args.retrieval_sidecar),
        "route_sidecar": str(args.route_sidecar),
        "action_prior_sidecar": str(args.action_prior_sidecar),
    }
    num_workers = max(int(args.num_workers), 0)
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(args.pin_memory),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(int(args.prefetch_factor), 1)
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)

    def make_dataset(subset: list[dict]):
        if packed_cache:
            return PackedMemFlowDataset(subset, packed_cache, **dataset_kwargs)
        return MemFlowDataset(subset, **dataset_kwargs)

    train_loader = DataLoader(
        make_dataset(train_records),
        batch_size=max(int(args.batch_size), 1),
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = (
        DataLoader(
            make_dataset(val_records),
            batch_size=max(int(args.batch_size), 1),
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )
        if val_records
        else None
    )
    model_kwargs = {
        "latent_channels": int(args.latent_channels),
        "latent_frames": int(args.latent_frames),
        "latent_height": int(args.latent_height),
        "latent_width": int(args.latent_width),
        "action_horizon": int(args.action_horizon),
        "action_dim": int(args.action_dim),
        "bands": int(args.bands),
        "context_dim": int(args.context_dim),
        "proprio_dim": int(args.proprio_dim),
        "patch_t": int(args.patch_t),
        "patch_h": int(args.patch_h),
        "patch_w": int(args.patch_w),
        "d_model": int(args.d_model),
        "depth": int(args.depth),
        "condition_depth": int(args.condition_depth),
        "heads": int(args.heads),
        "ffn_dim": int(args.ffn_dim),
        "modulation_hidden": int(args.modulation_hidden),
        "dropout": float(args.dropout),
        "memory_dropout": float(args.memory_dropout),
    }
    spectral = str(args.model_class) in ("spectral", "coupled")
    coupled = str(args.model_class) == "coupled"
    band_weights = [
        float(item)
        for item in str(args.spectral_band_weights).split(",")
        if item.strip()
    ]
    if spectral and len(band_weights) != int(args.bands):
        raise ValueError(
            f"spectral_band_weights has {len(band_weights)} values for bands={args.bands}"
        )
    if coupled:
        from memwam.memflow.coupled_initializer import CoupledMemoryInitializer

        model_kwargs["plan_tokens"] = int(args.plan_tokens)
        model_kwargs["hypotheses"] = int(args.hypotheses)
        model_kwargs["use_retrieval_posterior"] = bool(args.use_retrieval_posterior)
        model_kwargs["use_mean_head"] = bool(args.use_mean_head)
        model_kwargs["use_utility_verifier"] = bool(args.use_utility_verifier)
        model_kwargs["use_route_bev"] = bool(args.use_route_bev)
        model_kwargs["use_feature_head"] = bool(args.use_feature_head)
        with torch.device(device):
            model = CoupledMemoryInitializer(**model_kwargs)
    elif spectral:
        from memwam.memflow.spectral_initializer import SpectralMemoryInitializer

        with torch.device(device):
            model = SpectralMemoryInitializer(**model_kwargs)
    else:
        with torch.device(device):
            model = MemoryConditionedFlowPrior(**model_kwargs)
    if args.init_from:
        payload = torch.load(
            args.init_from, map_location=device, weights_only=False
        )
        incompatible = model.load_state_dict(payload["state_dict"], strict=False)
        log(
            f"initialized from {args.init_from} "
            f"missing={len(incompatible.missing_keys)} "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )
    if args.resume:
        payload = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        log(f"resumed from {args.resume}")
    log(
        f"model_class={args.model_class} "
        f"params={model.parameter_count() / 1e6:.3f}M"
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
            batch_size = int(batch["video_target"].shape[0])
            inputs = model_inputs(batch)
            inputs.pop("memory_mask")
            if not coupled:
                for key in RETRIEVAL_KEYS + ROUTE_KEYS:
                    inputs.pop(key, None)
            with torch.autocast(
                device_type="cuda" if str(device).startswith("cuda") else "cpu",
                dtype=torch.bfloat16,
                enabled=str(device).startswith("cuda"),
            ):
                if spectral:
                    outputs = model.predict_clean(**inputs)
                    if coupled:
                        losses = coupled_initializer_loss(
                            outputs,
                            batch["video_target"],
                            inputs["current_latent"],
                            batch["action_target"],
                            model.spectral_band_masks,
                            band_weights=band_weights,
                            memory_reliability=batch["memory_reliability"],
                            action_weight=float(args.action_weight),
                            cross_static_weight=float(args.cross_static_weight),
                            cross_video_weight=float(args.cross_video_weight),
                            hypothesis_tau=float(args.hypothesis_tau),
                            mean_weight=float(args.mean_weight),
                            verifier_weight=float(args.verifier_weight),
                            selector_weight=float(args.selector_weight),
                        )
                    else:
                        losses = spectral_initializer_loss(
                            outputs,
                            batch["video_target"],
                            inputs["current_latent"],
                            batch["action_target"],
                            model.spectral_band_masks,
                            band_weights=band_weights,
                            memory_reliability=batch["memory_reliability"],
                            action_weight=float(args.action_weight),
                        )
                else:
                    timesteps = torch.rand(
                        (batch_size,), device=device, dtype=torch.float32
                    )
                    video_noisy, action_noisy, eps_video, eps_action = (
                        sample_flow_state(
                            batch["video_target"],
                            batch["action_target"],
                            timesteps,
                        )
                    )
                    outputs = model(
                        video_latent=video_noisy,
                        action_latent=action_noisy,
                        timestep=timesteps,
                        **inputs,
                        memory_mask=None,
                    )
                    losses = flow_matching_loss(
                        outputs,
                        batch["video_target"],
                        batch["action_target"],
                        eps_video,
                        eps_action,
                        video_weight=float(args.video_weight),
                        action_weight=float(args.action_weight),
                    )
                scaled_loss = losses["loss"] / max(int(args.grad_accum), 1)
            scaled_loss.backward()
            for key, value in losses.items():
                running[key] = running.get(key, 0.0) + float(value.item()) * batch_size
            samples += batch_size
            should_step = (
                (batch_index + 1) % max(int(args.grad_accum), 1) == 0
                or batch_index + 1 == len(train_loader)
            )
            if should_step:
                if float(args.grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(args.grad_clip)
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                if int(args.log_every) > 0 and global_step % int(args.log_every) == 0:
                    if spectral:
                        log(
                            f"step={global_step} "
                            f"loss={losses['loss'].item():.4f} "
                            f"video={losses['video_spectral_mse'].item():.4f} "
                            f"action={losses['action_mse'].item():.4f} "
                            f"future={losses['future_mse'].item():.4f} "
                            f"copy={losses['copy_future_mse'].item():.4f} "
                            f"elapsed={time.time() - started:.0f}s"
                        )
                    else:
                        log(
                            f"step={global_step} "
                            f"loss={losses['loss'].item():.4f} "
                            f"video={losses['video_flow_mse'].item():.4f} "
                            f"action={losses['action_flow_mse'].item():.4f} "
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
                float(args.video_weight),
                float(args.action_weight),
                max_batches=int(args.limit_batches),
                spectral_band_weights=band_weights if spectral else None,
                cross_static_weight=float(args.cross_static_weight),
                cross_video_weight=float(args.cross_video_weight),
                hypothesis_tau=float(args.hypothesis_tau),
                mean_weight=float(args.mean_weight),
                verifier_weight=float(args.verifier_weight),
                selector_weight=float(args.selector_weight),
            )
            if val_loader is not None
            else train_metrics
        )
        monitored = float(val_metrics.get("loss", train_metrics.get("loss", 1.0)))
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
                    "model_class": args.model_class,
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
                "model_class": args.model_class,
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
            f"train_loss={train_metrics.get('loss', 0.0):.4f} "
            f"val_loss={val_metrics.get('loss', 0.0):.4f} "
            f"elapsed={time.time() - started:.0f}s"
        )
    summary = {
        "model_class": args.model_class,
        "records": len(records),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "parameters": model.parameter_count(),
        "best_val": best_val,
        "history": history,
        "elapsed": time.time() - started,
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(f"done best_val={best_val:.4f} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
