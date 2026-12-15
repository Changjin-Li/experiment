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

from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.injection import SpectralMemoryAdapter
from dcrm.injection.rollout import memory_conditioned_rollout
from dcrm.injection.spectral import band_relative_mse, radial_band_masks
from dcrm.paths import SIMWAM_CHECKPOINT


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    with np.load(path) as data:
        array = np.asarray(data["latents"], dtype=np.float32)
    return torch.from_numpy(array).unsqueeze(0).to(device=device)


def load_pair(record: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    memory = load_latent(record["memory_latent"], device)
    target = load_latent(record["target_latent"], device)
    return memory, target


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
):
    memory, target = load_pair(record, device)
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
    }


def make_noise(shape, device: torch.device, seed: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32).to(dtype)


def compute_loss(
    out: dict,
    target: torch.Tensor,
    masks: torch.Tensor,
    weights: dict,
    target_retime: bool = False,
) -> tuple[torch.Tensor, dict]:
    future = target[:, :, 1:].float()
    prior_future = out["memory_prior"].float()[:, :, 1:]
    denom = future.pow(2).mean().clamp_min(1e-6)
    prior_loss = (prior_future - future).pow(2).mean() / denom
    spectral_loss = band_relative_mse(
        out["memory_prior"][:, :, 1:], target[:, :, 1:], masks=masks
    ).mean()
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
    parser.add_argument("--beta-min", type=float, default=0.05)
    parser.add_argument("--beta-max", type=float, default=0.8)
    parser.add_argument("--prior-weight", type=float, default=0.5)
    parser.add_argument("--spectral-weight", type=float, default=0.5)
    parser.add_argument("--rollout-weight", type=float, default=1.0)
    parser.add_argument("--delta-weight", type=float, default=1e-3)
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
    ).to(device)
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
        from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig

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

    history = []
    global_step = 0
    for epoch in range(args.epochs):
        adapter.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_records))
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        running = {}
        started = time.time()
        for index in order:
            record = train_records[int(index)]
            model_dtype = torch.bfloat16 if args.mode == "rollout" else None
            inputs = prepare_inputs(record, device, model_dtype=model_dtype)
            if inputs["memory"].shape != inputs["target"].shape:
                continue
            if (
                inputs["memory"].shape[1] != args.latent_channels
                or inputs["memory"].shape[2] != args.latent_frames
            ):
                raise ValueError(
                    f"latent shape {tuple(inputs['memory'].shape)} does not match config "
                    f"channels={args.latent_channels} frames={args.latent_frames}"
                )
            noise = make_noise(
                inputs["target"].shape,
                device,
                args.seed + global_step,
                torch.bfloat16 if args.mode == "rollout" else torch.float32,
            )
            masks = radial_band_masks(
                int(inputs["target"].shape[-2]),
                int(inputs["target"].shape[-1]),
                args.bands,
                device,
            )
            if args.mode == "rollout":
                proprio = torch.tensor(
                    [record.get("proprio", [0.0] * 8)], dtype=torch.float32, device=device
                )
                context, context_mask = model._append_proprio_to_context(
                    text_context, text_mask, proprio
                )
                out = memory_conditioned_rollout(
                    model,
                    adapter,
                    inputs["memory"],
                    inputs["current"],
                    inputs["context"],
                    noise,
                    context,
                    context_mask,
                    args.steps,
                    retime=inputs["retime"],
                    retime_frames=int(len(record.get("retime", [])) or 9),
                    frame_confidence=inputs["frame_confidence"],
                    use_guidance=bool(args.guidance_enabled),
                    sigma_stop=args.sigma_stop,
                )
                loss, metrics = compute_loss(
                    out, inputs["target"], masks, loss_weights
                )
            else:
                out = adapter(
                    inputs["memory"],
                    inputs["current"],
                    inputs["context"],
                    retime=inputs["retime"],
                    retime_frames=int(len(record.get("retime", [])) or 9),
                    frame_confidence=inputs["frame_confidence"],
                )
                loss, metrics = compute_loss(
                    out, inputs["target"], masks, loss_weights
                )
            (loss / max(args.batch_size, 1)).backward()
            accum += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value
            global_step += 1
            if accum >= max(args.batch_size, 1):
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
            if global_step % max(args.log_every, 1) == 0:
                log(json.dumps({"step": global_step, **metrics}))
        if accum > 0:
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        count = max(global_step, 1)
        epoch_entry = {
            "epoch": epoch + 1,
            "seconds": round(time.time() - started, 1),
            **{key: round(value / max(len(train_records), 1), 5) for key, value in running.items()},
        }
        if val_records:
            adapter.eval()
            with torch.no_grad():
                val_metrics = []
                for record in val_records:
                    model_dtype = torch.bfloat16 if args.mode == "rollout" else None
                    inputs = prepare_inputs(record, device, model_dtype=model_dtype)
                    if inputs["memory"].shape != inputs["target"].shape:
                        continue
                    noise = make_noise(
                        inputs["target"].shape,
                        device,
                        args.seed + 100000 + len(val_metrics),
                        torch.bfloat16 if args.mode == "rollout" else torch.float32,
                    )
                    masks = radial_band_masks(
                        int(inputs["target"].shape[-2]),
                        int(inputs["target"].shape[-1]),
                        args.bands,
                        device,
                    )
                    if args.mode == "rollout":
                        proprio = torch.tensor(
                            [record.get("proprio", [0.0] * 8)],
                            dtype=torch.float32,
                            device=device,
                        )
                        context, context_mask = model._append_proprio_to_context(
                            text_context, text_mask, proprio
                        )
                        out = memory_conditioned_rollout(
                            model,
                            adapter,
                            inputs["memory"],
                            inputs["current"],
                            inputs["context"],
                            noise,
                            context,
                            context_mask,
                            args.steps,
                            retime=inputs["retime"],
                            retime_frames=int(len(record.get("retime", [])) or 9),
                            frame_confidence=inputs["frame_confidence"],
                            use_guidance=bool(args.guidance_enabled),
                            sigma_stop=args.sigma_stop,
                        )
                    else:
                        out = adapter(
                            inputs["memory"],
                            inputs["current"],
                            inputs["context"],
                            retime=inputs["retime"],
                            retime_frames=int(len(record.get("retime", [])) or 9),
                            frame_confidence=inputs["frame_confidence"],
                        )
                    _, metrics = compute_loss(
                        out, inputs["target"], masks, loss_weights
                    )
                    val_metrics.append(metrics)
            if val_metrics:
                epoch_entry["val"] = {
                    key: round(float(np.mean([item[key] for item in val_metrics])), 5)
                    for key in val_metrics[0]
                }
        history.append(epoch_entry)
        log(json.dumps(epoch_entry))

    checkpoint_payload = {
        "state_dict": adapter.state_dict(),
        "context_dim": context_dim,
        "config": {
            "latent_channels": args.latent_channels,
            "latent_frames": args.latent_frames,
            "grid_h": args.grid_h,
            "grid_w": args.grid_w,
            "bands": args.bands,
            "hidden": args.hidden,
            "rank": args.rank,
            "beta_min": args.beta_min,
            "beta_max": args.beta_max,
            "guidance_enabled": args.guidance_enabled,
            "sigma_stop": args.sigma_stop,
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
        "history": history,
        "config": vars(args),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(f"saved {checkpoint_path}")


if __name__ == "__main__":
    main()
