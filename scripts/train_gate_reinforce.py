"""Train the memory injection gates by direct PDMS policy optimization.

Two gates share one feature vector (memory reliability descriptors):

* ``alpha = sigmoid(mu_a + sigma_a * eps)`` sets the action-flow initialization
  ``x_start = alpha * memory_trajectory + (1 - alpha) * noise``;
* ``b = mu_b + sigma_b * eps`` is an additive attention bias for the video memory
  K/V of the earlier visit, so ``b -> -inf`` hides the visual memory.

PDMS is not differentiable, so the parameters are updated with the score
function estimator (REINFORCE):

    loss = -mean_i (R_i - b_i) * [log pi(z_i) + log pi(b_i)]

where ``R_i`` is the PDMS of the sampled trajectory and the baseline is the
batch mean reward. The sampled latents must be detached in the log-prob terms;
otherwise autograd sees log N(z; mu, sigma) as constant in mu.

The loop is streaming so the whole NAVSIM v1 training split is reachable: only
features, priors and first-frame / memory-clip latents (cached to disk) are
kept, batches are built on the fly, and PDM scoring runs in a process pool while
the GPU samples the next batch.
"""

from __future__ import annotations

import argparse
import gc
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
from dcrm.rollout.joint import sample_action_from_mix, sample_action_with_memory_kv
from dcrm.rollout.kv import encode_clip_latents, prefill_memory_batch
from dcrm.rfwm.familiarity.gate import AlphaGate, BiasGate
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
MEMORY_FRAMES = 9


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resident_mb(pid: int = 0) -> float:
    """Resident set size in MB read from /proc (0 means the current process)."""
    path = f"/proc/{pid}/status" if pid else "/proc/self/status"
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return float("nan")
    return float("nan")


class RecyclingPool:
    """PDM pool that respawns its workers every ``refresh`` scored items.

    Each scored item loads that log's scene and map in the worker and NAVSIM
    keeps part of it, so the workers of a long run grow by a few MB per new log.
    Respawning bounds that growth; the spawn cost is small next to sampling one
    batch and PDM scoring itself.
    """

    def __init__(self, split: str, workers: int, refresh: int):
        self.split = split
        self.workers = workers
        self.refresh = max(int(refresh), 1)
        self._pool = None
        self._scored = 0

    def _start(self) -> None:
        self._pool = PdmPool(self.split, workers=self.workers)
        self._scored = 0

    def _stop(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    @property
    def pids(self) -> list[int]:
        return self._pool.pids if self._pool is not None else []

    def score(self, items):
        if self._pool is None:
            self._start()
        scores = self._pool.score(items)
        self._scored += len(items)
        if self._scored >= self.refresh:
            self._stop()
        return scores

    def close(self) -> None:
        self._stop()

    def __enter__(self) -> "RecyclingPool":
        return self

    def __exit__(self, *_exc) -> None:
        self._stop()


def save_gates(
    gate: PolicyGate, mean: np.ndarray, std: np.ndarray, steps: int, out_dir: str
) -> AlphaGate:
    """Write the inference-side copies of the alpha gate and the video bias gate."""
    weight = gate.linear.weight.detach().cpu().numpy()
    bias = gate.linear.bias.detach().cpu().numpy()
    alpha_gate = AlphaGate(w=weight[0], b=float(bias[0]), mean=mean, std=std, steps=steps)
    alpha_gate.save(os.path.join(out_dir, "alpha.npz"))
    if gate.video_memory:
        BiasGate(w=weight[1], b=float(bias[1]), mean=mean, std=std).save(
            os.path.join(out_dir, "video_gate.npz")
        )
    return alpha_gate


class PolicyGate(torch.nn.Module):
    """Linear means of the logit-normal alpha policy and the Gaussian bias policy."""

    def __init__(self, dim: int, video_memory: bool, bias_init: float = -3.0):
        super().__init__()
        self.video_memory = bool(video_memory)
        self.linear = torch.nn.Linear(dim, 2 if video_memory else 1)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        if video_memory:
            with torch.no_grad():
                self.linear.bias[1] = bias_init

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.std.copy_(torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        out = self.linear((feats - self.mean) / self.std)
        # Keep the policy means bounded so a noisy batch cannot saturate them.
        alpha_mu = out[:, 0].clamp(-3.0, 3.0)
        if not self.video_memory:
            return alpha_mu, None
        return alpha_mu, out[:, 1].clamp(-10.0, 10.0)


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
        # One pool for the whole run: a fresh executor per batch allocates new
        # glibc arenas per thread and those are never returned, which leaks a
        # few hundred MB per batch and OOMs a long training run.
        self._executor = ThreadPoolExecutor(max_workers=self.threads)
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
            images = list(
                self._executor.map(lambda i: self._preprocess_cpu(records[i]["path"]), missing)
            )
            with torch.no_grad():
                for index, image in zip(missing, images):
                    image = image.to(device=self.device, dtype=torch.bfloat16)
                    latent = self.model._encode_input_image_latents_tensor(image).cpu()
                    torch.save(latent, self._path(records[index]["token"]))
                    latents[index] = latent.to(self.device)
        return torch.cat(latents, dim=0)


class MemoryClipCache(LatentCache):
    """Disk cache of the earlier visit's clip latent, used for video-side memory."""

    def __init__(self, host, directory: str, paths_by_token: dict, threads: int = 8):
        super().__init__(host, directory, threads)
        self.paths_by_token = paths_by_token

    def get_many(self, records: list[dict]) -> list[torch.Tensor]:
        clips: list[torch.Tensor | None] = [None] * len(records)
        missing = []
        for index, record in enumerate(records):
            path = self._path(record["token"])
            if os.path.exists(path):
                clips[index] = torch.load(path, map_location=self.device, weights_only=True)
            else:
                missing.append(index)
        if missing:
            def load(index: int) -> list[torch.Tensor]:
                return [
                    self._preprocess_cpu(path)[0]
                    for path in self.paths_by_token[records[index]["token"]]
                ]

            frame_lists = list(self._executor.map(load, missing))
            with torch.no_grad():
                for index, frames in zip(missing, frame_lists):
                    frames = [frame.to(self.device) for frame in frames]
                    clip = encode_clip_latents(self.model, frames, MEMORY_FRAMES).cpu()
                    torch.save(clip, self._path(records[index]["token"]))
                    clips[index] = clip.to(self.device)
        return clips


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


def sample_actions(
    host,
    records: list[dict],
    latents,
    clips,
    priors,
    noises,
    alpha,
    bias,
    steps: int,
) -> np.ndarray:
    """Sample one trajectory per record with optional video-side memory K/V."""
    context, mask = build_context(host, records)
    prior = torch.stack([priors[record["token"]] for record in records]).to(
        device=host.cfg.device, dtype=torch.bfloat16
    )
    noise = torch.stack([noises[record["token"]] for record in records]).to(
        device=host.cfg.device, dtype=torch.bfloat16
    )
    with torch.no_grad():
        if clips is None:
            actions = sample_action_from_mix(
                host._model,
                image_latents=latents,
                context=context,
                context_mask=mask,
                prior=prior,
                noise=noise,
                alpha=alpha,
                steps=steps,
            )
        else:
            memory_kv = prefill_memory_batch(host._model, clips, context, mask)
            actions = sample_action_with_memory_kv(
                host._model,
                image_latents=latents,
                context=context,
                context_mask=mask,
                memory_kv=memory_kv,
                memory_bias=bias,
                prior=prior,
                noise=noise,
                alpha=alpha,
                steps=steps,
            )
    return actions.float().cpu().numpy()


def compact_memory_paths(records: list[dict], frames_index: dict, num_frames: int = MEMORY_FRAMES) -> dict:
    """Token -> image paths of the earlier visit's clip.

    Keeping only the paths lets the full clip index (hundreds of MB of frames)
    be dropped before the scoring workers start, which matters on hosts with a
    small memory cgroup.
    """
    table = {}
    for record in records:
        if "mem_log" not in record:
            continue
        frames = frames_index[record["mem_log"]]
        start = int(record["mem_k"])
        indices = list(range(start, min(start + num_frames, len(frames))))
        table[record["token"]] = [frames[i]["path"] for i in indices]
    return table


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
    parser.add_argument("--video-memory", action="store_true")
    parser.add_argument("--memory-index", default="")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--policy-sigma", type=float, default=0.8)
    parser.add_argument("--bias-init", type=float, default=-3.0)
    parser.add_argument("--bias-sigma", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pool-refresh", type=int, default=100, help="respawn PDM workers after N scored items")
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
    memory_paths = None
    if args.video_memory:
        if not args.memory_index:
            raise ValueError("--video-memory requires --memory-index")
        clip_index = json.load(open(args.memory_index, encoding="utf-8"))
        memory_paths = compact_memory_paths(records, clip_index)
        del clip_index
        gc.collect()
    log(f"eligible records={len(records)} video_memory={bool(memory_paths)}")

    raw = np.stack([features_of(record) for record in records]).astype(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite memory features: check dt sign and exposure columns")
    mean, std = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
    feats = torch.from_numpy((raw - mean) / std)

    priors = {
        record["token"]: torch.from_numpy(
            traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32))
        )
        for record in records
    }
    noises = {
        record["token"]: torch.from_numpy(
            np.random.RandomState(int(record["token"][:8], 16) % (2**31))
            .randn(H, 3)
            .astype(np.float32)
        )
        for record in records
    }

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
    for parameter in host._model.parameters():
        parameter.requires_grad_(False)
    log("model ready (frozen)")

    latent_dir = args.latent_cache or os.path.join(args.out, "latents")
    latent_cache = LatentCache(host, latent_dir, args.threads)
    clip_cache = (
        MemoryClipCache(host, os.path.join(latent_dir, "memory"), memory_paths, args.threads)
        if memory_paths is not None
        else None
    )

    gate = PolicyGate(raw.shape[1], bool(memory_paths), args.bias_init).to(device=host.cfg.device)
    gate.set_stats(mean, std)
    optimizer = torch.optim.Adam(gate.parameters(), lr=args.lr)

    history = []
    with RecyclingPool(args.split, args.workers, args.pool_refresh) as pool:
        for epoch in range(args.epochs):
            order = np.random.RandomState(args.seed + epoch).permutation(len(train_index))
            take = args.epoch_samples or len(train_index)
            order = order[: min(take, len(order))]
            rewards, alphas, biases = [], [], []
            for start in range(0, len(order), args.batch):
                chunk = [train_index[i] for i in order[start : start + args.batch]]
                batch_records = [records[i] for i in chunk]
                latents = latent_cache.get_many(batch_records)
                clips = clip_cache.get_many(batch_records) if clip_cache is not None else None

                alpha_mu, bias_mu = gate(feats[chunk].to(host.cfg.device))
                eps_a = torch.randn(len(chunk), device=host.cfg.device)
                z = alpha_mu + args.policy_sigma * eps_a
                alpha = torch.sigmoid(z)
                if bias_mu is None:
                    bias = None
                else:
                    eps_b = torch.randn(len(chunk), device=host.cfg.device)
                    bias = bias_mu + args.bias_sigma * eps_b
                actions = sample_actions(
                    host,
                    batch_records,
                    latents,
                    clips,
                    priors,
                    noises,
                    alpha,
                    bias,
                    args.steps,
                )
                scores = pool.score(
                    [
                        (record["log"], record["token"], traj)
                        for record, traj in zip(batch_records, actions_to_traj(actions))
                    ]
                )
                rewards.extend(scores)
                alphas.extend(alpha.detach().float().cpu().tolist())
                if bias is not None:
                    biases.extend(bias.detach().float().cpu().tolist())
                rewards_np = np.asarray(scores)
                valid = np.isfinite(rewards_np)
                if not valid.any():
                    continue
                advantage = np.where(valid, rewards_np - np.nanmean(rewards_np), 0.0)
                scale = float(np.std(advantage[valid])) + 1e-6
                # Score function: sampled latents must be detached, otherwise
                # log N(z; mu, sigma) is constant in mu and the gradient vanishes.
                logp = torch.distributions.Normal(alpha_mu, args.policy_sigma).log_prob(z.detach())
                if bias_mu is not None:
                    logp = logp + torch.distributions.Normal(bias_mu, args.bias_sigma).log_prob(
                        bias.detach()
                    )
                loss = -torch.sum(
                    torch.as_tensor(advantage / scale, device=logp.device, dtype=logp.dtype) * logp
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
                optimizer.step()
                if (start // args.batch + 1) % args.log_every == 0:
                    extra = f" bias={np.mean(biases):.2f}" if biases else ""
                    workers_ram = " ".join(f"{pid}:{resident_mb(pid):.0f}" for pid in pool.pids)
                    log(
                        f"epoch {epoch + 1} batch {start // args.batch + 1} "
                        f"reward={np.nanmean(rewards_np):.3f} alpha={np.mean(alphas):.3f}{extra} "
                        f"ram self={resident_mb():.0f}MB pool=[{workers_ram}]"
                    )
            history.append(
                {
                    "epoch": epoch + 1,
                    "reward": round(float(np.nanmean(rewards)), 4),
                    "alpha_mean": round(float(np.mean(alphas)), 3),
                    "bias_mean": round(float(np.mean(biases)), 3) if biases else None,
                    "samples": len(rewards),
                }
            )
            log(f"epoch {epoch + 1}/{args.epochs} {history[-1]}")
            # Persist after every epoch: a long run can be killed by the host
            # memory cgroup, and the gates are the only state worth keeping.
            save_gates(gate, mean, std, args.steps, args.out)

        validation = evaluate(
            host, records, val_index, latent_cache, clip_cache, priors, noises, pool, gate, feats, args
        )
    log(f"val {validation}")

    weight = gate.linear.weight.detach().cpu().numpy()
    out_gate = save_gates(gate, mean, std, args.steps, args.out)

    alpha_all = out_gate.predict_alpha(raw)
    bias_all = None
    if memory_paths is not None:
        bias_all = ((raw - mean) / std) @ weight[1] + float(gate.linear.bias.detach().cpu()[1])
    by_exposure = {}
    for lo, hi in EXPOSURE_BUCKETS:
        subset = [i for i, record in enumerate(records) if lo <= record["exposure"] <= hi]
        if subset:
            entry = {"n": len(subset), "alpha_mean": round(float(np.mean(alpha_all[subset])), 3)}
            if bias_all is not None:
                entry["bias_mean"] = round(float(np.mean(bias_all[subset])), 3)
            by_exposure[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = entry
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
        "bias_sigma": args.bias_sigma,
        "video_memory": bool(memory_paths),
        "history": history,
        "val_pdms": validation,
        "alpha_weights": {
            name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, out_gate.w)
        },
        "alpha_bias": round(out_gate.b, 4),
        "alpha_by_exposure": by_exposure,
    }
    if memory_paths is not None:
        summary["video_weights"] = {
            name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, weight[1])
        }
        summary["video_bias"] = round(float(gate.linear.bias.detach().cpu()[1]), 4)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


def evaluate(host, records, index, latent_cache, clip_cache, priors, noises, pool, gate, feats, args) -> dict:
    """PDMS of the learned gates and fixed references on held-out places."""
    if not index:
        return {}
    alpha_mu, bias_mu = gate(feats[index].to(host.cfg.device))
    gate_alpha = torch.sigmoid(alpha_mu).detach().cpu().numpy()
    gate_bias = bias_mu.detach().cpu().numpy() if bias_mu is not None else None
    policies = [("policy", gate_alpha, gate_bias)]
    policies.append(("action_only", gate_alpha, None))
    policies.append(("replay", np.ones(len(index)), None))
    table = {}
    for name, alpha_values, bias_values in policies:
        scores = []
        for start in range(0, len(index), args.batch):
            chunk = index[start : start + args.batch]
            batch_records = [records[i] for i in chunk]
            latents = latent_cache.get_many(batch_records)
            clips = clip_cache.get_many(batch_records) if bias_values is not None else None
            alpha = torch.as_tensor(
                alpha_values[start : start + len(chunk)], device=host.cfg.device, dtype=torch.float32
            )
            bias = (
                torch.as_tensor(
                    bias_values[start : start + len(chunk)], device=host.cfg.device, dtype=torch.float32
                )
                if bias_values is not None
                else None
            )
            actions = sample_actions(
                host, batch_records, latents, clips, priors, noises, alpha, bias, args.steps
            )
            scores.extend(
                pool.score(
                    [
                        (record["log"], record["token"], traj)
                        for record, traj in zip(batch_records, actions_to_traj(actions))
                    ]
                )
            )
        table[name] = round(float(np.nanmean(scores)), 4)
    table["alpha_mean"] = round(float(np.mean(gate_alpha)), 3)
    if gate_bias is not None:
        table["bias_mean"] = round(float(np.mean(gate_bias)), 3)
    table["n"] = len(index)
    return table


if __name__ == "__main__":
    main()
