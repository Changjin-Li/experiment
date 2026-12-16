"""Train the geometry-conditioned cross-visit latent attention fusion module.

Training is self-supervised with leave-one-visit-out reconstruction: for each
prototype sample exported by the 3D pipeline, one visit is held out and the
remaining visits with their geometry maps are fused to predict the held-out
visit's low-frequency latent structure.
"""

from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import torch

from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.memory3d.attention import (
    GeometryConditionedFusion,
    low_frequency_structure,
    save_attention_checkpoint,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_samples(samples_dir: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(samples_dir, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no attention samples found in {samples_dir}")
    samples = []
    for path in files:
        with np.load(path) as payload:
            latents = np.asarray(payload["latents"], dtype=np.float32)
            static = np.asarray(payload["static"], dtype=np.float32)
            observed = np.asarray(payload["observed"], dtype=np.float32)
            appearance = np.asarray(payload["appearance"], dtype=np.float32)
            quality = np.asarray(payload["quality"], dtype=np.float32)
        if len(latents) < 2:
            continue
        geometry = np.stack(
            [static, observed, static * observed], axis=1
        ).astype(np.float32)
        scalars = np.stack([appearance, quality], axis=1).astype(np.float32)
        samples.append(
            {
                "name": os.path.basename(path),
                "latents": torch.from_numpy(latents),
                "geometry": torch.from_numpy(geometry),
                "scalars": torch.from_numpy(scalars),
            }
        )
    if not samples:
        raise ValueError("all exported attention samples have fewer than 2 visits")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--samples-dir", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--structure-bands", type=int, default=2)
    parser.add_argument("--confidence-tau", type=float, default=4.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    if not args.samples_dir:
        raise ValueError("--samples-dir is required")
    if not args.out:
        raise ValueError("--out is required")

    torch.manual_seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    samples = load_samples(args.samples_dir)
    if args.max_samples > 0:
        samples = samples[: int(args.max_samples)]
    channels = int(samples[0]["latents"].shape[1])
    for sample in samples:
        if int(sample["latents"].shape[1]) != channels:
            raise ValueError("inconsistent latent channel count in samples")
    log(f"loaded samples={len(samples)} channels={channels}")
    device = torch.device(args.device)
    model = GeometryConditionedFusion(
        channels=channels,
        geometry_channels=3,
        scalar_dim=2,
        hidden=int(args.hidden),
        bands=int(args.bands),
        structure_bands=int(args.structure_bands),
        confidence_tau=float(args.confidence_tau),
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    log(f"attention module parameters={parameter_count}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    history = []
    for epoch in range(int(args.epochs)):
        model.train()
        epoch_loss = 0.0
        steps = 0
        optimizer.zero_grad()
        order = rng.permutation(len(samples))
        for position, index in enumerate(order.tolist()):
            sample = samples[index]
            count = int(sample["latents"].shape[0])
            holdout = int(rng.integers(0, count))
            candidates = [i for i in range(count) if i != holdout]
            candidate_index = torch.tensor(candidates, dtype=torch.long)
            latents = sample["latents"].to(device)
            geometry = sample["geometry"].to(device)
            scalars = sample["scalars"].to(device)
            target = low_frequency_structure(
                latents[holdout : holdout + 1],
                int(args.bands),
                int(args.structure_bands),
            )[0]
            output = model(
                latents[candidate_index],
                geometry[candidate_index],
                scalars[candidate_index],
            )
            prediction = output["structure"]
            target_energy = target.pow(2).mean().clamp_min(1e-6)
            loss = (prediction - target).pow(2).mean() / target_energy
            normalized = loss / max(int(args.grad_accum), 1)
            normalized.backward()
            epoch_loss += float(loss.detach())
            steps += 1
            if (position + 1) % max(int(args.grad_accum), 1) == 0 or (
                position + 1
            ) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        mean_loss = epoch_loss / max(steps, 1)
        history.append(round(mean_loss, 6))
        log(f"epoch={epoch + 1}/{args.epochs} loss={mean_loss:.5f}")
    save_attention_checkpoint(
        args.out,
        model,
        extra={
            "samples": int(len(samples)),
            "epochs": int(args.epochs),
            "final_loss": history[-1] if history else None,
            "history": history,
        },
    )
    save_json(
        os.path.join(os.path.dirname(os.path.abspath(args.out)), "training.json"),
        {
            "samples": int(len(samples)),
            "parameters": int(parameter_count),
            "history": history,
        },
        config=vars(args),
    )
    log(f"saved attention module to {args.out}")


if __name__ == "__main__":
    main()
