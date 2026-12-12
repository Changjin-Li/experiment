"""Train the learned memory prior (``MemoryPriorGate``) on paired memory clips.

The gate maps ``(z_mem, z_first, meta)`` to the latent the video ODE is started
from.  The training signal is the frozen model's own denoising error at the
starting level ``sigma`` (see ``dcrm/rfwm/memory/prior.py`` for the derivation):

    L = w_d * ||z0 - z*||^2
      + w_c * ||x0_hat((1-sigma) z0 + sigma eps, sigma) - z*||^2
      + w_a * ||z0 - z_mem||^2
      + w_g * mean(gate)

with ``z*`` the VAE latent of the record's real clip (supervision available on
the training split only) and ``x0_hat = x_sigma - sigma * v`` the flow-matching
posterior mean of the frozen video DiT.  ``z0`` is initialized to ``z_mem``
(delta conv zero-init), so training starts from the raw-memory baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.host import SimWAMHost, SimWAMHostConfig
from dcrm.paths import clip_index_path
from dcrm.rfwm.memory.prior import MemoryPriorConfig, MemoryPriorGate, meta_features
from dcrm.rollout.kv import video_velocity
from scripts.eval_video_init import FIXED_PROMPT, encode_and_cache


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def clip_paths(index: dict, log_name: str, key: int, frames: int) -> list[str]:
    return [index[log_name][key + step]["path"] for step in range(frames)]


def prepare(host, model, cache: str, sub: str, token: str, paths: list[str]) -> torch.Tensor:
    """Load (or VAE-encode and cache) one clip latent on CPU as bf16."""
    path = os.path.join(cache, sub, f"{token}.pt") if sub else os.path.join(cache, f"{token}.pt")
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    return encode_and_cache(model, host, paths, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--index", default=clip_index_path("trainval"))
    parser.add_argument("--memory-index", default=clip_index_path("trainval"))
    parser.add_argument("--latent-cache", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--val-stride", type=int, default=20)
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sigmas", default="", help="unused; the starting level is predicted")
    parser.add_argument("--w-direct", type=float, default=1.0)
    parser.add_argument("--w-cons", type=float, default=1.0)
    parser.add_argument("--w-level", type=float, default=1.0)
    parser.add_argument("--w-anchor", type=float, default=0.1)
    parser.add_argument("--w-gate", type=float, default=1e-3)
    parser.add_argument("--w-entropy", type=float, default=1e-2)
    parser.add_argument("--teacher-grad", action="store_true")
    parser.add_argument("--no-warm-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    records = json.load(open(args.records, encoding="utf-8"))[:: args.stride][: args.limit]
    index = json.load(open(args.index, encoding="utf-8"))
    memory_index = json.load(open(args.memory_index, encoding="utf-8"))
    positions = {
        (log_name, str(frame["token"])): k
        for log_name, frames in index.items()
        for k, frame in enumerate(frames)
    }
    memory_positions = {
        (log_name, str(frame["token"])): k
        for log_name, frames in memory_index.items()
        for k, frame in enumerate(frames)
    }
    usable = []
    for record in records:
        key = positions.get((record["log"], record["token"]))
        mem_key = memory_positions.get((record["mem_log"], str(record["mem_token"])))
        if key is None or mem_key is None:
            continue
        if key + args.frames > len(index[record["log"]]):
            continue
        if mem_key + args.frames > len(memory_index[record["mem_log"]]):
            continue
        usable.append(record)
    validation = usable[:: args.val_stride]
    held = {id(record) for record in validation}
    training = [record for record in usable if id(record) not in held]
    log(f"usable={len(usable)} train={len(training)} val={len(validation)}")

    cfg = SimWAMHostConfig(
        n_samples=1,
        video_size=(args.height, args.width),
        load_text_encoder=True,
        prompt=FIXED_PROMPT,
    )
    if args.checkpoint:
        cfg.checkpoint = args.checkpoint
    host = SimWAMHost(cfg).load()
    model = host._model
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = host.cfg.device
    log("model ready")

    gate = MemoryPriorGate(MemoryPriorConfig()).to(device=device)
    log(f"gate parameters={gate.n_parameters}")
    def load_sample(record) -> dict:
        token = record["token"]
        key = positions[(record["log"], record["token"])]
        future = prepare(
            host,
            model,
            args.latent_cache,
            "future",
            token,
            clip_paths(index, record["log"], key, args.frames),
        )
        # The VAE is causal in time, so the 1-frame condition latent equals the
        # clip's first frame; that is exactly what ``infer_action`` encodes.
        first = future[:, :, 0:1]
        mem_key = memory_positions[(record["mem_log"], str(record["mem_token"]))]
        memory = prepare(
            host,
            model,
            args.latent_cache,
            "memory",
            token,
            clip_paths(memory_index, record["mem_log"], mem_key, args.frames),
        )
        proprio = np.concatenate(
            [np.asarray(record["ego"], dtype=np.float32), np.asarray(record["command"], dtype=np.float32)]
        )
        return {
            "token": token,
            "first": first,
            "future": future,
            "memory": memory,
            "meta": meta_features(record),
            "proprio": torch.from_numpy(proprio),
        }

    def collate(samples: list[dict]):
        dtype = torch.bfloat16
        memory = torch.stack([s["memory"] for s in samples]).to(device=device, dtype=dtype)
        first = torch.stack([s["first"] for s in samples]).to(device=device, dtype=dtype)
        future = torch.stack([s["future"] for s in samples]).to(device=device, dtype=dtype)
        meta = torch.stack([torch.from_numpy(s["meta"]) for s in samples]).to(device=device)
        proprio = torch.stack([s["proprio"] for s in samples]).to(device=device, dtype=dtype)
        context = host._context[None].expand(len(samples), -1, -1)
        context_mask = host._context_mask[None].expand(len(samples), -1)
        context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)
        return memory, first, future, meta, context, context_mask

    def losses(memory, first, future, meta, context, context_mask, generator, sampler):
        prototype, gate_map, level = gate(memory, first, meta)
        batch = prototype.shape[0]
        scale = max(float(future.float().pow(2).mean()), 1e-6)
        direct = (prototype.float() - future.float()).pow(2).mean() / scale
        anchor = (prototype.float() - memory.float()).pow(2).mean() / scale
        del sampler  # the starting level is now predicted, not sampled
        noise = torch.randn(prototype.shape, generator=generator, device=device, dtype=torch.float32)
        content = prototype.new_zeros(batch)
        target_residual = prototype.new_zeros(batch)
        for index, value in enumerate(gate.levels.tolist()):
            sigma = torch.full((batch,), float(value), device=device, dtype=torch.float32)
            shrink = sigma.view(batch, 1, 1, 1, 1)
            x_sigma = (1.0 - shrink) * prototype.float() + shrink * noise
            x_sigma[:, :, 0:1] = first.float()
            x_sigma = x_sigma.to(dtype=prototype.dtype)
            timestep = (sigma * float(model.infer_video_scheduler.num_train_timesteps)).to(
                dtype=prototype.dtype
            )
            velocity = video_velocity(
                model, x_sigma, timestep, context, context_mask, gradient=args.teacher_grad
            )
            x0_hat = x_sigma.float() - shrink * velocity.float()
            error = x0_hat - future.float()
            target_residual = target_residual + level[:, index] * (
                error.detach().pow(2).flatten(1).mean(1) / scale
            )
            if args.teacher_grad:
                content = content + level[:, index].detach() * (
                    error.pow(2).flatten(1).mean(1) / scale
                )
            else:
                # Stop-gradient teacher: differentiate the linear part of the
                # state, ``(1 - sigma) * prototype``, against the frozen residual.
                content = content + level[:, index].detach() * (
                    2.0 * (error.detach() * ((1.0 - shrink) * prototype.float())).flatten(1).mean(1) / scale
                )
        consistency = content.mean()
        level_loss = target_residual.mean()
        entropy = -(level * torch.log(level.clamp_min(1e-8))).sum(dim=-1).mean()
        total = (
            args.w_direct * direct
            + args.w_cons * consistency
            + args.w_level * level_loss
            + args.w_anchor * anchor
            + args.w_gate * gate_map.float().mean()
            - args.w_entropy * entropy
        )
        return total, {
            "direct": float(direct.detach()),
            "cons": float(consistency.detach()),
            "level": float(level_loss.detach()),
            "anchor": float(anchor.detach()),
            "gate": float(gate_map.float().mean().detach()),
            "sigma": float(gate.injection_level(level).mean()),
            "probs": [round(float(value), 3) for value in level.mean(dim=0)],
        }

    @torch.no_grad()
    def evaluate() -> dict:
        if not validation:
            return {}
        rows = []
        level_mass = []
        for start in range(0, len(validation), args.batch):
            samples = [load_sample(record) for record in validation[start : start + args.batch]]
            memory, first, future, meta, context, context_mask = collate(samples)
            prototype, gate_map, level = gate(memory, first, meta)
            sigma_hat = gate.injection_level(level)
            level_mass.append(level.mean(dim=0).cpu().numpy())
            generator = torch.Generator(device=device).manual_seed(args.seed)
            noise = torch.randn(
                prototype.shape, generator=generator, device=device, dtype=torch.float32
            ).to(dtype=prototype.dtype)
            fixed = torch.full_like(sigma_hat, 0.7)
            for name, candidate, sigma in (
                ("memory@0.7", memory, fixed),
                ("gate@0.7", prototype, fixed),
                ("gate@auto", prototype, sigma_hat),
            ):
                shrink = sigma.view(-1, 1, 1, 1, 1)
                x_sigma = ((1.0 - shrink) * candidate.float() + shrink * noise).to(dtype=candidate.dtype)
                x_sigma[:, :, 0:1] = first
                timestep = (sigma * float(model.infer_video_scheduler.num_train_timesteps)).to(
                    dtype=candidate.dtype
                )
                velocity = video_velocity(model, x_sigma, timestep, context, context_mask)
                estimate = x_sigma.float() - shrink * velocity.float()
                rows.append(
                    {
                        "name": name,
                        "rel_l2": float(
                            (estimate - future.float()).norm()
                            / max(float(future.float().norm()), 1e-6)
                        ),
                        "sigma": float(sigma.mean()),
                    }
                )
        summary = {}
        for name in ("memory@0.7", "gate@0.7", "gate@auto"):
            subset = [row for row in rows if row["name"] == name]
            summary[name] = {
                "estimate_rel_l2": round(float(np.mean([row["rel_l2"] for row in subset])), 4),
                "sigma": round(float(np.mean([row["sigma"] for row in subset])), 3),
            }
        summary["level_mass"] = [
            round(float(value), 3) for value in np.mean(level_mass, axis=0)
        ]
        return summary

    if not args.no_warm_cache:
        started = time.time()
        for number, record in enumerate(usable):
            load_sample(record)
            if (number + 1) % 200 == 0:
                log(f"cached {number + 1}/{len(usable)} clips in {time.time() - started:.0f}s")
        log(f"latent cache ready in {time.time() - started:.0f}s")

    optimizer = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.1
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    sampler = torch.Generator().manual_seed(args.seed)
    history: list[dict] = []
    best = None
    for step in range(1, args.steps + 1):
        batch = [
            training[int(torch.randint(len(training), (1,), generator=sampler))]
            for _ in range(args.batch)
        ]
        memory, first, future, meta, context, context_mask = collate(
            [load_sample(record) for record in batch]
        )
        total, parts = losses(
            memory, first, future, meta, context, context_mask, generator, sampler
        )
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % args.log_every == 0:
            parts["step"] = step
            parts["loss"] = float(total.detach())
            history.append(parts)
            log(
                f"step {step}/{args.steps} loss={parts['loss']:.4f} "
                f"direct={parts['direct']:.4f} cons={parts['cons']:.4f} "
                f"level={parts['level']:.4f} anchor={parts['anchor']:.4f} "
                f"gate={parts['gate']:.3f} sigma={parts['sigma']:.3f} "
                f"probs={parts['probs']}"
            )
        if step % args.val_every == 0 or step == args.steps:
            summary = evaluate()
            log(f"validation {json.dumps(summary)}")
            torch.save(
                {
                    "config": gate.config.__dict__,
                    "state_dict": gate.state_dict(),
                    "step": step,
                    "validation": summary,
                    "args": vars(args),
                },
                os.path.join(args.out, "gate.pt"),
            )
            score = summary.get("gate@auto", {}).get("estimate_rel_l2")
            if score is not None and (best is None or score < best):
                best = score
                torch.save(
                    {
                        "config": gate.config.__dict__,
                        "state_dict": gate.state_dict(),
                        "step": step,
                        "validation": summary,
                    },
                    os.path.join(args.out, "gate_best.pt"),
                )
    with open(os.path.join(args.out, "history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=1)
    log(f"done best={best}")


if __name__ == "__main__":
    main()
