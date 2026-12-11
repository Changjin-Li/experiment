"""Train the memory injection gate by direct PDMS policy optimization.

The gate outputs the mean of a logit-normal policy over the injection strength
``alpha``: ``z = mu(f) + sigma * eps``, ``alpha = sigmoid(z)`` and

    x_start = alpha * memory_trajectory + (1 - alpha) * noise.

PDMS is not differentiable, so the parameters are updated with the score
function estimator (REINFORCE):

    loss = -mean_i (R_i - b_i) * log pi(z_i | f_i)

where ``R_i`` is the PDMS of the sampled trajectory and ``b_i`` a baseline. The
default baseline is the batch mean reward (no extra sampling); ``--baseline
base`` instead uses the plain sampler PDMS of each visit, cached on disk.

The loop is streaming so the whole NAVSIM v1 training split is reachable: only
features, first-frame latents (cached to disk) and the optional baseline values
are kept, batches are built on the fly, and PDM scoring runs in a process pool
while the GPU samples the next batch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "SimWAM" / "src"))

from dcrm.eval.pdm_pool import PdmPool
from dcrm.host import SimWAMHost, SimWAMHostConfig
from dcrm.rollout.joint import sample_action_from_mix
from dcrm.rfwm.familiarity.gate import AlphaGate
from scripts.gate_pdm import (
    EXPOSURE_BUCKETS,
    FIXED_PROMPT,
    H,
    action_to_traj,
    features_of,
    stratified_sample,
    traj_to_action,
)

FEATURE_NAMES = (
    "log_exposure",
    "n_mem",
    "dpos",
    "dyaw",
    "log_dt",
    "speed_ratio",
    "speed",
    "accel",
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class PolicyGate(torch.nn.Module):
    """Linear mean of a logit-normal injection policy."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = torch.nn.Linear(dim, 1)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.std.copy_(torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def mu(self, feats: torch.Tensor) -> torch.Tensor:
        # Keep the policy mean inside sigmoid(+-3) so a single noisy batch cannot
        # drive the injection strength to a saturated 0 or 1.
        return self.linear((feats - self.mean) / self.std).reshape(-1).clamp(-3.0, 3.0)


class LatentCache:
    """Disk cache of first-frame VAE latents, filled on demand.

    Encoding is IO bound, so images are loaded and resized in a thread pool and
    only the VAE call runs on the GPU.
    """

    def __init__(self, host, directory: str, threads: int = 8):
        self.host = host
        self.model = host._model
        self.device = host.cfg.device
        self.directory = directory
        self.threads = max(1, int(threads))
        os.makedirs(directory, exist_ok=True)

    def _path(self, token: str) -> str:
        return os.path.join(self.directory, f"{token}.pt")

    def _preprocess_cpu(self, path: str) -> torch.Tensor:
        from PIL import Image
        from torchvision import transforms

        image = np.asarray(Image.open(path).convert("RGB"))
        tensor = transforms.functional.to_tensor(Image.fromarray(image))
        tensor = transforms.functional.resize(
            tensor,
            list(self.host.cfg.video_size),
            interpolation=transforms.functional.InterpolationMode.BILINEAR,
            antialias=True,
        )
        tensor = transforms.functional.normalize(tensor, [0.5] * 3, [0.5] * 3)
        return tensor.unsqueeze(0)

    def get_many(self, records: list[dict]) -> torch.Tensor:
        latents: list[torch.Tensor | None] = [None] * len(records)
        missing = []
        for index, record in enumerate(records):
            path = self._path(record["token"])
            if os.path.exists(path):
                latents[index] = torch.load(path, map_location=self.device, weights_only=True)
            else:
                missing.append(index)
        if missing:
            with ThreadPoolExecutor(max_workers=self.threads) as executor:
                images = list(
                    executor.map(lambda i: self._preprocess_cpu(records[i]["path"]), missing)
                )
            with torch.no_grad():
                for index, image in zip(missing, images):
                    image = image.to(device=self.device, dtype=torch.bfloat16)
                    latent = self.model._encode_input_image_latents_tensor(image).cpu()
                    torch.save(latent, self._path(records[index]["token"]))
                    latents[index] = latent.to(self.device)
        return torch.cat(latents, dim=0)


def build_context(host, records: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    model = host._model
    proprio = torch.from_numpy(
        np.stack(
            [
                np.concatenate(
                    [
                        np.asarray(record["ego"], dtype=np.float32),
                        np.asarray(record["command"], dtype=np.float32),
                    ]
                )
                for record in records
            ]
        )
    ).to(device=host.cfg.device)
    context = host._context[None].expand(len(records), -1, -1)
    mask = host._context_mask[None].expand(len(records), -1)
    return model._append_proprio_to_context(context, mask, proprio)


def actions_to_traj(actions: np.ndarray) -> np.ndarray:
    """Action [N, T, 3] -> metric waypoints [N, T, 2]."""
    return np.stack([action_to_traj(item) for item in np.asarray(actions, dtype=np.float64)])


def trainable_records(path: str, limit: int, stratify: bool) -> list[dict]:
    records = json.load(open(path, encoding="utf-8"))
    if limit and len(records) > limit:
        records = (
            stratified_sample(records, limit)
            if stratify
            else records[:: max(len(records) // limit, 1)][:limit]
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--limit", type=int, default=0, help="0 keeps every record of the split")
    parser.add_argument("--stratify", action="store_true")
    parser.add_argument("--pool-size", type=int, default=0, help="cap the records used for training")
    parser.add_argument("--epoch-samples", type=int, default=0, help="0 uses the whole pool per epoch")
    parser.add_argument("--val-samples", type=int, default=100)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--latent-cache", default="")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--policy-sigma", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    records = trainable_records(args.records, args.limit, args.stratify)
    if args.pool_size and len(records) > args.pool_size:
        step = max(len(records) // args.pool_size, 1)
        records = records[::step][: args.pool_size]
    if not records:
        raise ValueError("no training records")
    log(f"eligible records={len(records)}")

    raw = np.stack([features_of(record) for record in records]).astype(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite memory features: check dt sign and exposure columns")
    mean, std = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
    feats = torch.from_numpy((raw - mean) / std)

    priors = torch.from_numpy(
        np.stack([traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32)) for record in records])
    )
    noises = torch.from_numpy(
        np.stack(
            [
                np.random.RandomState(int(record["token"][:8], 16) % (2**31)).randn(H, 3).astype(np.float32)
                for record in records
            ]
        )
    )

    places = sorted({record["place"] for record in records})
    val_places = set(places[::5])
    val_index = [i for i, record in enumerate(records) if record["place"] in val_places]
    train_index = [i for i, record in enumerate(records) if record["place"] not in val_places]
    val_index = val_index[: args.val_samples]
    log(f"train pool={len(train_index)} val={len(val_index)} places={len(places)}")

    cfg = SimWAMHostConfig(n_samples=1, video_size=(384, 672), load_text_encoder=True, prompt=FIXED_PROMPT)
    if args.checkpoint:
        cfg.checkpoint = args.checkpoint
    host = SimWAMHost(cfg).load()
    model = host._model
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    log("model ready (frozen)")

    latent_cache = LatentCache(host, args.latent_cache or os.path.join(args.out, "latents"), args.threads)

    gate = PolicyGate(raw.shape[1]).to(device=host.cfg.device)
    gate.set_stats(mean, std)
    optimizer = torch.optim.Adam(gate.parameters(), lr=args.lr)

    history = []
    with PdmPool(args.split, workers=args.workers) as pool:
        for epoch in range(args.epochs):
            order = np.random.RandomState(args.seed + epoch).permutation(len(train_index))
            take = args.epoch_samples or len(train_index)
            order = order[: min(take, len(order))]
            rewards, alphas = [], []
            for start in range(0, len(order), args.batch):
                chunk = [train_index[i] for i in order[start : start + args.batch]]
                batch_records = [records[i] for i in chunk]
                latents = latent_cache.get_many(batch_records)
                context, mask = build_context(host, batch_records)
                prior = priors[chunk].to(device=host.cfg.device, dtype=torch.bfloat16)
                noise = noises[chunk].to(device=host.cfg.device, dtype=torch.bfloat16)

                mu = gate.mu(feats[chunk].to(host.cfg.device))
                eps = torch.randn(len(chunk), device=host.cfg.device)
                z = mu + args.policy_sigma * eps
                alpha = torch.sigmoid(z)
                with torch.no_grad():
                    actions = sample_action_from_mix(
                        model,
                        image_latents=latents,
                        context=context,
                        context_mask=mask,
                        prior=prior,
                        noise=noise,
                        alpha=alpha,
                        steps=args.steps,
                    ).float().cpu().numpy()
                trajs = actions_to_traj(actions)
                scores = pool.score(
                    [
                        (record["log"], record["token"], traj)
                        for record, traj in zip(batch_records, trajs)
                    ]
                )
                rewards.extend(scores)
                alphas.extend(alpha.detach().float().cpu().tolist())
                rewards_np = np.asarray(scores)
                valid = np.isfinite(rewards_np)
                if not valid.any():
                    continue
                # Batch mean reward as the baseline: no extra sampling, and the
                # advantage is still centred per update.
                advantage = np.where(valid, rewards_np - np.nanmean(rewards_np), 0.0)
                scale = float(np.std(advantage[valid])) + 1e-6
                # Score function: z is the sampled action, so it must be detached.
                # With z = mu + sigma * eps attached, autograd would see
                # log N(z; mu, sigma) as constant in mu and produce a zero gradient.
                logp = torch.distributions.Normal(mu, args.policy_sigma).log_prob(z.detach())
                loss = -torch.sum(
                    torch.as_tensor(advantage / scale, device=logp.device, dtype=logp.dtype) * logp
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
                optimizer.step()
                if (start // args.batch + 1) % args.log_every == 0:
                    log(
                        f"epoch {epoch + 1} batch {start // args.batch + 1} "
                        f"reward={np.nanmean(rewards_np):.3f} alpha={np.mean(alphas):.3f}"
                    )
            history.append(
                {
                    "epoch": epoch + 1,
                    "reward": round(float(np.nanmean(rewards)), 4),
                    "alpha_mean": round(float(np.mean(alphas)), 3),
                    "samples": len(rewards),
                }
            )
            log(f"epoch {epoch + 1}/{args.epochs} {history[-1]}")

        validation = evaluate(
            host, records, val_index, latent_cache, pool, gate, feats, priors, noises, args
        )
    log(f"val {validation}")

    out_gate = AlphaGate(
        w=gate.linear.weight.detach().cpu().numpy().reshape(-1),
        b=float(gate.linear.bias.detach().cpu()),
        mean=mean,
        std=std,
        steps=args.steps,
    )
    out_gate.save(os.path.join(args.out, "alpha.npz"))

    alpha_all = out_gate.predict_alpha(raw)
    by_exposure = {}
    for lo, hi in EXPOSURE_BUCKETS:
        subset = [i for i, record in enumerate(records) if lo <= record["exposure"] <= hi]
        if subset:
            by_exposure[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
                "n": len(subset),
                "alpha_mean": round(float(np.mean(alpha_all[subset])), 3),
            }
    summary = {
        "records": len(records),
        "train_pool": len(train_index),
        "val_records": len(val_index),
        "places": len(places),
        "steps": args.steps,
        "epochs": args.epochs,
        "batch": args.batch,
        "epoch_samples": args.epoch_samples or len(train_index),
        "lr": args.lr,
        "policy_sigma": args.policy_sigma,
        "history": history,
        "val_pdms": validation,
        "alpha_weights": {
            name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, out_gate.w)
        },
        "alpha_bias": round(out_gate.b, 4),
        "alpha_by_exposure": by_exposure,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


def evaluate(host, records, index, latent_cache, pool, gate, feats, priors, noises, args) -> dict:
    """PDMS of the learned policy and fixed references on held-out places."""
    if not index:
        return {}
    gate_alpha = torch.sigmoid(gate.mu(feats[index].to(host.cfg.device))).detach().cpu().numpy()
    table = {}
    for name, values in (
        ("policy", gate_alpha),
        ("alpha0.6", np.full(len(index), 0.6)),
        ("alpha1.0", np.full(len(index), 1.0)),
    ):
        scores = []
        for start in range(0, len(index), args.batch):
            chunk = index[start : start + args.batch]
            batch_records = [records[i] for i in chunk]
            latents = latent_cache.get_many(batch_records)
            context, mask = build_context(host, batch_records)
            alpha = torch.as_tensor(
                values[start : start + len(chunk)], device=host.cfg.device, dtype=torch.float32
            )
            with torch.no_grad():
                actions = sample_action_from_mix(
                    host._model,
                    image_latents=latents,
                    context=context,
                    context_mask=mask,
                    prior=priors[chunk].to(device=host.cfg.device, dtype=torch.bfloat16),
                    noise=noises[chunk].to(device=host.cfg.device, dtype=torch.bfloat16),
                    alpha=alpha,
                    steps=args.steps,
                ).float().cpu().numpy()
            trajs = actions_to_traj(actions)
            scores.extend(
                pool.score(
                    [
                        (record["log"], record["token"], traj)
                        for record, traj in zip(batch_records, trajs)
                    ]
                )
            )
        table[name] = round(float(np.nanmean(scores)), 4)
    table["alpha_mean"] = round(float(np.mean(gate_alpha)), 3)
    table["n"] = len(index)
    return table


if __name__ == "__main__":
    main()
