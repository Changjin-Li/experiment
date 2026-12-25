"""Train the spectral memory adapter with gradient descent.

The adapter is trained with a composite loss

    L = w_roll * L_rollout + w_prior * L_prior + w_spec * L_spectral
        + w_delta * L_delta_regularisation

where ``L_rollout`` unrolls the frozen video flow from the memory-initialized
state for a few Euler steps and measures normalised future-latent MSE,
``L_prior`` supervises the processed memory prior, ``L_spectral`` balances
error across radial frequency bands, and ``L_delta`` penalises the low-rank
correction. ``--mode surrogate`` skips the frozen-model rollout for quick
prior/gain/delta pretraining; ``--mode rollout`` trains beta, gains and delta
end-to-end through the frozen model.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection import SpectralMemoryAdapter
from memwam.injection.latent_init.video_adapter import PosteriorVideoInitializer
from memwam.injection.rollout import denoise_from_state, memory_conditioned_rollout
from memwam.injection.spectral import band_relative_mse, radial_band_masks
from memwam.memory3d.posterior import (
    derive_variance_from_reliability,
    spectral_precision_summary,
)
from memwam.paths import SIMWAM_CHECKPOINT


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    with np.load(path) as data:
        array = np.asarray(data["latents"], dtype=np.float32)
    return torch.from_numpy(array).unsqueeze(0).to(device=device)


def load_memory_clip(
    path: str, device: torch.device, bands: int = 4
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    with np.load(path) as data:
        array = np.asarray(data["latents"], dtype=np.float32)
        reliability_np = (
            np.asarray(data["reliability"], dtype=np.float32)
            if "reliability" in data.files
            else np.ones(array.shape[1:], dtype=np.float32)
        )
        variance_np = (
            np.asarray(data["variance"], dtype=np.float32)
            if "variance" in data.files
            else derive_variance_from_reliability(reliability_np)
        )
        band_np = (
            np.asarray(data["band_precision"], dtype=np.float32)
            if "band_precision" in data.files
            else spectral_precision_summary(
                array, reliability_np, bands=int(bands)
            )[0]
        )
    memory = torch.from_numpy(array).unsqueeze(0).to(device=device)
    reliability = torch.from_numpy(reliability_np).unsqueeze(0).to(device=device)
    variance = torch.from_numpy(variance_np).unsqueeze(0).to(device=device)
    band_precision = torch.from_numpy(band_np).unsqueeze(0).to(device=device)
    return memory, reliability, variance, band_precision


def load_pair(
    record: dict, device: torch.device, bands: int = 4
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    memory, reliability, variance, band_precision = load_memory_clip(
        record["memory_latent"], device, bands=bands
    )
    target = load_latent(record["target_latent"], device)
    return memory, target, reliability, variance, band_precision


def split_records(records: list[dict], val_fraction: float, seed: int) -> tuple[list, list]:
    if val_fraction <= 0.0 or len(records) < 2:
        return records, []
    keys = sorted({str(record.get("segment_key", record.get("token"))) for record in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_fraction)))
    if n_val >= len(keys):
        n_val = len(keys) - 1
    val_keys = set(keys[:n_val])

    def key_of(record: dict) -> str:
        return str(record.get("segment_key", record.get("token")))

    train = [record for record in records if key_of(record) not in val_keys]
    val = [record for record in records if key_of(record) in val_keys]
    if not train:
        return records, []
    return train, val


def prepare_inputs(
    record: dict,
    device: torch.device,
    model_dtype: torch.dtype | None = None,
    bands: int = 4,
):
    memory, target, reliability, variance, band_precision = load_pair(
        record, device, bands=bands
    )
    current = target[:, :, 0:1].clone()
    context = torch.tensor(record["context"], dtype=torch.float32, device=device).unsqueeze(0)
    retime = None
    if record.get("retime"):
        retime = torch.tensor(record["retime"], dtype=torch.float32, device=device).unsqueeze(0)
    frame_confidence = None
    if record.get("frame_confidence"):
        frame_confidence = torch.tensor(
            record["frame_confidence"], dtype=torch.float32, device=device
        ).unsqueeze(0)
    if model_dtype is not None:
        memory = memory.to(model_dtype)
        target = target.to(model_dtype)
        current = current.to(model_dtype)
    return {
        "memory": memory,
        "target": target,
        "current": current,
        "context": context,
        "retime": retime,
        "frame_confidence": frame_confidence,
        "reliability": reliability,
        "variance": variance,
        "band_precision": band_precision,
    }


def make_noise(shape, device: torch.device, seed: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32).to(dtype)


def collate_records(
    records: list[dict],
    device: torch.device,
    model_dtype: torch.dtype | None,
    seed: int,
    latent_frames: int,
    bands: int = 4,
):
    prepared = [
        prepare_inputs(record, device, model_dtype=model_dtype, bands=bands)
        for record in records
    ]
    shapes = {tuple(item["memory"].shape) for item in prepared}
    if len(shapes) != 1:
        raise ValueError(f"batch records have different shapes: {shapes}")
    memory = torch.cat([item["memory"] for item in prepared], dim=0)
    target = torch.cat([item["target"] for item in prepared], dim=0)
    current = torch.cat([item["current"] for item in prepared], dim=0)
    context = torch.cat([item["context"] for item in prepared], dim=0)
    retime = []
    confidence = []
    reliability = []
    variances = []
    band_precisions = []
    proprio = []
    frames = 9
    latent_frames_shape = int(memory.shape[2])
    latent_height = int(memory.shape[-2])
    latent_width = int(memory.shape[-1])
    for record, item in zip(records, prepared):
        if item["retime"] is not None:
            retime.append(item["retime"])
            frames = int(item["retime"].shape[1])
        else:
            retime.append(
                torch.linspace(0.0, 8.0, 9, device=device, dtype=torch.float32).unsqueeze(0)
            )
        if item["frame_confidence"] is not None:
            confidence.append(item["frame_confidence"])
        else:
            confidence.append(
                torch.ones(1, latent_frames, device=device, dtype=torch.float32)
            )
        if item["reliability"] is not None:
            reliability.append(item["reliability"])
        else:
            reliability.append(
                torch.ones(
                    (1, latent_frames_shape, latent_height, latent_width),
                    device=device,
                    dtype=torch.float32,
                )
            )
        variances.append(item["variance"])
        band_precisions.append(item["band_precision"])
        proprio.append(
            torch.tensor(
                [record.get("proprio", [0.0] * 8)],
                dtype=torch.float32,
                device=device,
            )
        )
    noise_dtype = memory.dtype if model_dtype is not None else torch.float32
    noise = make_noise(target.shape, device, seed, noise_dtype)
    return {
        "memory": memory,
        "memory_reliability": torch.cat(reliability, dim=0),
        "memory_variance": torch.cat(variances, dim=0),
        "memory_band_precision": torch.cat(band_precisions, dim=0),
        "target": target,
        "current": current,
        "context": context,
        "retime": torch.cat(retime, dim=0),
        "retime_frames": frames,
        "frame_confidence": torch.cat(confidence, dim=0),
        "proprio": torch.cat(proprio, dim=0),
        "noise": noise,
    }


def compute_loss(
    out: dict,
    target: torch.Tensor,
    masks: torch.Tensor,
    weights: dict,
    band_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    future = target[:, :, 1:].float()
    prior_future = out["memory_prior"].float()[:, :, 1:]
    denom = future.pow(2).mean().clamp_min(1e-6)
    prior_loss = (prior_future - future).pow(2).mean() / denom
    band_losses = band_relative_mse(
        out["memory_prior"][:, :, 1:], target[:, :, 1:], masks=masks
    )
    if band_weights is not None:
        spectral_loss = (band_losses * band_weights.view(1, -1)).sum(dim=1).mean() / (
            band_weights.sum().clamp_min(1e-6)
        )
    else:
        spectral_loss = band_losses.mean()
    delta_loss = out["delta"].float().pow(2).mean()
    metrics = {
        "prior": round(float(prior_loss.detach()), 5),
        "spectral": round(float(spectral_loss.detach()), 5),
        "delta": round(float(delta_loss.detach()), 5),
        "beta": round(float(out["beta"].detach().mean()), 4),
    }
    loss = (
        float(weights["prior_weight"]) * prior_loss
        + float(weights["spectral_weight"]) * spectral_loss
        + float(weights["delta_weight"]) * delta_loss
    )
    if "latents" in out:
        rollout_future = out["latents"].float()[:, :, 1:]
        rollout_loss = (rollout_future - future).pow(2).mean() / denom
        loss = loss + float(weights["rollout_weight"]) * rollout_loss
        metrics["rollout"] = round(float(rollout_loss.detach()), 5)
    return loss, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--pairs", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--init-adapter", default="")
    parser.add_argument(
        "--initializer", choices=("spectral", "posterior"), default="spectral"
    )
    parser.add_argument("--token-layers", type=int, default=1)
    parser.add_argument("--token-heads", type=int, default=4)
    parser.add_argument("--token-ffn", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--beta-init-bias", type=float, default=-0.5)
    parser.add_argument("--mode", choices=("surrogate", "rollout"), default="rollout")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance-enabled", type=int, default=1)
    parser.add_argument("--sigma-stop", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--latent-channels", type=int, default=48)
    parser.add_argument("--latent-frames", type=int, default=3)
    parser.add_argument("--grid-h", type=int, default=4)
    parser.add_argument("--grid-w", type=int, default=6)
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--beta-min", type=float, default=0.0)
    parser.add_argument("--beta-max", type=float, default=0.8)
    parser.add_argument("--band-prior-end", type=float, default=1.5)
    parser.add_argument("--spatial-gains", type=int, default=0)
    parser.add_argument("--band-weights", default="1.0,0.5,0.25,0.125")
    parser.add_argument("--prior-weight", type=float, default=0.2)
    parser.add_argument("--spectral-weight", type=float, default=1.0)
    parser.add_argument("--rollout-weight", type=float, default=1.0)
    parser.add_argument("--delta-weight", type=float, default=0.05)
    parser.add_argument("--eval-base", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=5)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    if not args.pairs or not args.out:
        raise SystemExit("--pairs and --out are required (directly or through --config)")
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    with open(args.pairs, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload["records"]
    if args.max_pairs:
        records = records[: args.max_pairs]
    if not records:
        raise ValueError("no training pairs")
    train_records, val_records = split_records(records, args.val_fraction, args.seed)
    context_dim = len(payload.get("feature_names", records[0]["context"]))
    log(
        f"pairs train={len(train_records)} val={len(val_records)} "
        f"context_dim={context_dim} mode={args.mode}"
    )

    if args.initializer == "posterior":
        with torch.device(device):
            adapter = PosteriorVideoInitializer(
                context_dim=context_dim,
                latent_channels=args.latent_channels,
                latent_frames=args.latent_frames,
                bands=args.bands,
                hidden=args.hidden,
                rank=args.rank,
                grid=(args.grid_h, args.grid_w),
                beta_min=args.beta_min,
                beta_max=args.beta_max,
                band_prior_end=args.band_prior_end,
                spatial_gains=int(args.spatial_gains),
                token_layers=int(args.token_layers),
                token_heads=int(args.token_heads),
                token_ffn=int(args.token_ffn),
                dropout=float(args.dropout),
                beta_init_bias=float(args.beta_init_bias),
            )
    else:
        adapter = SpectralMemoryAdapter(
            context_dim=context_dim,
            latent_channels=args.latent_channels,
            latent_frames=args.latent_frames,
            bands=args.bands,
            hidden=args.hidden,
            rank=args.rank,
            grid=(args.grid_h, args.grid_w),
            beta_min=args.beta_min,
            beta_max=args.beta_max,
            band_prior_end=args.band_prior_end,
            spatial_gains=int(args.spatial_gains),
        ).to(device)
    band_weight_values = [float(value) for value in args.band_weights.split(",") if value]
    if len(band_weight_values) != args.bands:
        raise ValueError(
            f"--band-weights must contain {args.bands} values, got {len(band_weight_values)}"
        )
    band_weights = torch.tensor(band_weight_values, dtype=torch.float32, device=device)
    if args.init_adapter:
        payload = torch.load(args.init_adapter, map_location=device, weights_only=False)
        adapter.load_state_dict(payload["state_dict"], strict=False)
        log(f"initialised adapter from {args.init_adapter}")
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_weights = {
        "prior_weight": args.prior_weight,
        "spectral_weight": args.spectral_weight,
        "rollout_weight": args.rollout_weight,
        "delta_weight": args.delta_weight,
    }

    model = None
    text_context = text_mask = None
    if args.mode == "rollout":
        from memwam.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig

        host = SimWAMHost(
            SimWAMHostConfig(
                checkpoint=args.checkpoint,
                load_text_encoder=True,
                prompt=DEFAULT_PROMPT,
                grad_checkpoint=True,
            )
        ).load()
        model = host._model
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        text_context = host._context[None]
        text_mask = host._context_mask[None]

    def forward_batch(batch_records: list[dict], seed: int, training: bool) -> tuple[torch.Tensor | None, dict]:
        model_dtype = torch.bfloat16 if args.mode == "rollout" else None
        batch = collate_records(
            batch_records,
            device,
            model_dtype,
            seed,
            args.latent_frames,
            bands=int(args.bands),
        )
        if (
            batch["memory"].shape[1] != args.latent_channels
            or batch["memory"].shape[2] != args.latent_frames
        ):
            raise ValueError(
                f"latent shape {tuple(batch['memory'].shape)} does not match config "
                f"channels={args.latent_channels} frames={args.latent_frames}"
            )
        masks = radial_band_masks(
            int(batch["target"].shape[-2]),
            int(batch["target"].shape[-1]),
            args.bands,
            device,
        )
        if args.mode == "rollout":
            size = batch["memory"].shape[0]
            context, context_mask = model._append_proprio_to_context(
                text_context.expand(size, -1, -1),
                text_mask.expand(size, -1),
                batch["proprio"],
            )
            out = memory_conditioned_rollout(
                model,
                adapter,
                batch["memory"],
                batch["current"],
                batch["context"],
                batch["noise"],
                context,
                context_mask,
                args.steps,
                retime=batch["retime"],
                retime_frames=batch["retime_frames"],
                frame_confidence=batch["frame_confidence"],
                memory_reliability=batch["memory_reliability"],
                memory_variance=batch["memory_variance"],
                memory_band_precision=batch["memory_band_precision"],
                use_guidance=bool(args.guidance_enabled),
                sigma_stop=args.sigma_stop,
            )
        else:
            out = adapter(
                batch["memory"],
                batch["current"],
                batch["context"],
                retime=batch["retime"],
                retime_frames=batch["retime_frames"],
                frame_confidence=batch["frame_confidence"],
                memory_reliability=batch["memory_reliability"],
                memory_variance=batch["memory_variance"],
                memory_band_precision=batch["memory_band_precision"],
            )
        loss, metrics = compute_loss(
            out, batch["target"], masks, loss_weights, band_weights=band_weights
        )
        if not training and args.mode == "rollout" and args.eval_base:
            base_latents = denoise_from_state(
                model,
                batch["noise"].clone(),
                1.0,
                args.steps,
                context,
                context_mask,
                batch["current"],
            )
            future = batch["target"].float()[:, :, 1:]
            base_error = (
                (base_latents.float()[:, :, 1:] - future).pow(2).mean()
                / future.pow(2).mean().clamp_min(1e-6)
            )
            metrics["base_rollout"] = round(float(base_error.detach()), 5)
        if training:
            return loss, metrics
        return None, metrics

    history = []
    best_val = None
    best_state = None
    global_step = 0
    batch_size = max(int(args.batch_size), 1)
    for epoch in range(args.epochs):
        adapter.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_records))
        running = {}
        started = time.time()
        for offset in range(0, len(order), batch_size):
            indices = [int(index) for index in order[offset : offset + batch_size]]
            batch_records = [train_records[index] for index in indices]
            loss, metrics = forward_batch(
                batch_records, args.seed + global_step, training=True
            )
            optimizer.zero_grad(set_to_none=True)
            assert loss is not None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value
            global_step += 1
            if global_step % max(args.log_every, 1) == 0:
                log(json.dumps({"step": global_step, **metrics}))
        steps_in_epoch = max((len(order) + batch_size - 1) // batch_size, 1)
        epoch_entry = {
            "epoch": epoch + 1,
            "seconds": round(time.time() - started, 1),
            **{
                key: round(value / steps_in_epoch, 5)
                for key, value in running.items()
            },
        }
        if val_records:
            adapter.eval()
            with torch.no_grad():
                val_metrics = []
                for offset in range(0, len(val_records), batch_size):
                    batch_records = val_records[offset : offset + batch_size]
                    _, metrics = forward_batch(
                        batch_records,
                        args.seed + 100000 + len(val_metrics),
                        training=False,
                    )
                    val_metrics.append(metrics)
            if val_metrics:
                epoch_entry["val"] = {
                    key: round(float(np.mean([item[key] for item in val_metrics])), 5)
                    for key in val_metrics[0]
                }
                selection_key = "rollout" if "rollout" in epoch_entry["val"] else "prior"
                score = float(epoch_entry["val"][selection_key])
                if best_val is None or score < best_val:
                    best_val = score
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in adapter.state_dict().items()
                    }
        history.append(epoch_entry)
        log(json.dumps(epoch_entry))

    checkpoint_payload = {
        "state_dict": best_state if best_state is not None else adapter.state_dict(),
        "context_dim": context_dim,
        "config": {
            "initializer": args.initializer,
            "latent_channels": args.latent_channels,
            "latent_frames": args.latent_frames,
            "grid_h": args.grid_h,
            "grid_w": args.grid_w,
            "bands": args.bands,
            "hidden": args.hidden,
            "rank": args.rank,
            "beta_min": args.beta_min,
            "beta_max": args.beta_max,
            "band_prior_end": args.band_prior_end,
            "guidance_enabled": args.guidance_enabled,
            "sigma_stop": args.sigma_stop,
            "spatial_gains": int(args.spatial_gains),
            "token_layers": int(args.token_layers),
            "token_heads": int(args.token_heads),
            "token_ffn": int(args.token_ffn),
            "dropout": float(args.dropout),
            "beta_init_bias": float(args.beta_init_bias),
        },
        "train_config": vars(args),
        "history": history,
    }
    checkpoint_path = os.path.join(args.out, "adapter.pt")
    torch.save(checkpoint_payload, checkpoint_path)
    summary = {
        "pairs": len(records),
        "train_pairs": len(train_records),
        "val_pairs": len(val_records),
        "mode": args.mode,
        "parameters": int(sum(parameter.numel() for parameter in adapter.parameters())),
        "best_val": best_val,
        "history": history,
        "config": vars(args),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(f"saved {checkpoint_path}")


if __name__ == "__main__":
    main()
