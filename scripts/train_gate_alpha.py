"""Train the memory injection gates with a trajectory-level surrogate (baseline).

Two coupled gates share one feature vector (memory reliability descriptors):

* ``alpha = sigmoid(w_a . f + b_a)`` sets the action-flow initialization
  ``x_start = alpha * memory_trajectory + (1 - alpha) * noise``;
* ``video_bias = w_v . f + b_v`` is an additive attention bias for the memory
  clip K/V of the earlier visit, so ``bias -> -inf`` hides the visual memory and
  ``bias > 0`` strengthens it.

Both enter a fixed Euler sampler, so they are differentiable and are learned by
gradient descent through it. PDM scores are not differentiable (simulation
based, discrete events), so training minimises a trajectory-level surrogate:

    L = ADE + 0.5 * FDE + dev_weight * ||pred - base|| + curv_weight * curvature

This is the ADE-based variant kept for comparison: ADE rewards replaying the
memory trajectory, so it drives ``alpha`` towards 1 and does not match PDMS.
``scripts/train_gate_reinforce.py`` optimizes PDMS directly instead.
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
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "SimWAM" / "src"))

from dcrm.host import SimWAMHost, SimWAMHostConfig
from dcrm.rollout.joint import sample_action_from_mix, sample_action_with_memory_kv
from dcrm.rollout.kv import encode_clip_latents, prefill_memory_batch
from dcrm.rfwm.familiarity.gate import AlphaGate
from scripts.gate_pdm import (
    BASE_STEPS,
    EXPOSURE_BUCKETS,
    FIXED_PROMPT,
    H,
    N_SAMPLES,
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


class AlphaModel(torch.nn.Module):
    """Linear gate with running feature standardization.

    Output 0 is the action injection strength (sigmoid), output 1 is the video
    memory attention bias (raw logit) when video memory is enabled.
    """

    def __init__(self, dim: int, video_memory: bool):
        super().__init__()
        self.video_memory = bool(video_memory)
        self.linear = torch.nn.Linear(dim, 2 if video_memory else 1)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.std.copy_(torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def forward(self, feats: torch.Tensor):
        out = self.linear((feats - self.mean) / self.std)
        alpha = torch.sigmoid(out[:, 0])
        if not self.video_memory:
            return alpha, None
        return alpha, out[:, 1]


def traj_of(action: torch.Tensor) -> torch.Tensor:
    """Normalized action [B, T, 3] -> metric waypoints [B, T, 2]."""
    x = (action[..., 0] + 1.0) / 2.0 * 66.74 - 1.57
    y = (action[..., 1] + 1.0) / 2.0 * 42.0 - 19.68
    return torch.stack([x, y], dim=-1)


def action_traj_numpy(action) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    return np.stack(
        [(action[:, 0] + 1.0) / 2.0 * 66.74 - 1.57, (action[:, 1] + 1.0) / 2.0 * 42.0 - 19.68],
        axis=-1,
    )


def load_records(path: str, limit: int, stratify: bool) -> list[dict]:
    records = json.load(open(path, encoding="utf-8"))
    if limit and len(records) > limit:
        records = (
            stratified_sample(records, limit)
            if stratify
            else records[:: max(len(records) // limit, 1)][:limit]
        )
    return records


def prepare_cache(records: list[dict], host, memory_index: dict | None) -> list[dict]:
    """Freeze per-record tensors: image latent, prior, noise, base, GT, memory clip."""
    model = host._model
    cache = []
    for number, record in enumerate(records):
        image = host._preprocess(record["path"])
        proprio = torch.from_numpy(
            np.concatenate(
                [
                    np.asarray(record["ego"], dtype=np.float32),
                    np.asarray(record["command"], dtype=np.float32),
                ]
            )
        ).to(device=host.cfg.device)
        with torch.no_grad():
            latent = model._encode_input_image_latents_tensor(image)
            context, mask = model._append_proprio_to_context(
                host._context[None], host._context_mask[None], proprio[None]
            )
            base = model.infer_action(
                prompt=None,
                input_image=image,
                action_horizon=H,
                proprio=proprio,
                context=context,
                context_mask=mask,
                num_inference_steps=BASE_STEPS,
                seed=0,
                num_samples=N_SAMPLES,
            )["action"]
        if torch.is_tensor(base):
            base = base.detach().float().cpu().numpy()
        base_traj = np.stack([action_traj_numpy(item) for item in np.asarray(base, dtype=np.float64)])
        generator = torch.Generator().manual_seed(1000 + number)
        entry = {
            "latent": latent,
            "prior": torch.from_numpy(traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32))),
            "noise": torch.randn((H, 3), generator=generator, dtype=torch.float32),
            "future": torch.from_numpy(np.asarray(record["future"], dtype=np.float32)),
            "base": torch.from_numpy(base_traj.mean(axis=0)).float(),
        }
        if memory_index is not None:
            frames = memory_index[record["mem_log"]]
            start = int(record["mem_k"])
            indices = list(range(start, min(start + MEMORY_FRAMES, len(frames))))
            tensors = [host._preprocess(frames[i]["path"])[0] for i in indices]
            entry["clip"] = encode_clip_latents(model, tensors, MEMORY_FRAMES)
        cache.append(entry)
        torch.cuda.empty_cache()
        if (number + 1) % 25 == 0:
            log(f"cache {number + 1}/{len(records)}")
    return cache


def make_batch(records, index, cache, host, with_memory: bool):
    device = host.cfg.device
    contexts = []
    for i in index:
        proprio = torch.from_numpy(
            np.concatenate(
                [
                    np.asarray(records[i]["ego"], dtype=np.float32),
                    np.asarray(records[i]["command"], dtype=np.float32),
                ]
            )
        )[None].to(device=device)
        with torch.no_grad():
            context, _ = host._model._append_proprio_to_context(
                host._context[None], host._context_mask[None], proprio
            )
        contexts.append(context[0])
    context = torch.stack(contexts)
    batch = {
        "image_latents": torch.cat([cache[i]["latent"] for i in index], dim=0),
        "context": context,
        "context_mask": torch.ones(context.shape[:2], dtype=torch.bool, device=device),
        "prior": torch.stack([cache[i]["prior"] for i in index]).to(device=device, dtype=torch.bfloat16),
        "noise": torch.stack([cache[i]["noise"] for i in index]).to(device=device, dtype=torch.bfloat16),
        "future": torch.stack([cache[i]["future"] for i in index]).to(device=device),
        "base": torch.stack([cache[i]["base"] for i in index]).to(device=device),
    }
    if with_memory:
        with torch.no_grad():
            batch["memory_kv"] = prefill_memory_batch(
                host._model,
                [cache[i]["clip"] for i in index],
                context,
                batch["context_mask"],
            )
    return batch


def run_gate(model, batch, alpha, bias, steps: int) -> torch.Tensor:
    if batch.get("memory_kv") is None:
        action = sample_action_from_mix(
            model,
            image_latents=batch["image_latents"],
            context=batch["context"],
            context_mask=batch["context_mask"],
            prior=batch["prior"],
            noise=batch["noise"],
            alpha=alpha,
            steps=steps,
        )
    else:
        action = sample_action_with_memory_kv(
            model,
            image_latents=batch["image_latents"],
            context=batch["context"],
            context_mask=batch["context_mask"],
            memory_kv=batch["memory_kv"],
            memory_bias=bias,
            prior=batch["prior"],
            noise=batch["noise"],
            alpha=alpha,
            steps=steps,
        )
    return traj_of(action.float())


def loss_of(traj, batch, args):
    ade = (traj - batch["future"]).norm(dim=-1).mean()
    fde = (traj[:, -1] - batch["future"][:, -1]).norm(dim=-1).mean()
    deviation = (traj - batch["base"]).norm(dim=-1).mean()
    curvature = (traj[:, 2:] - 2.0 * traj[:, 1:-1] + traj[:, :-2]).norm(dim=-1).mean()
    total = ade + 0.5 * fde + args.dev_weight * deviation + args.curv_weight * curvature
    return total, {"ade": float(ade), "fde": float(fde), "deviation": float(deviation)}


def evaluate(host, records, cache, gate, mask, feats, steps, references=((0.0, 0.0), (0.5, 0.0), (0.9, 0.0), (1.0, 0.0))):
    """ADE of the learned gates and of fixed injection references on a subset."""
    index = [i for i, use in enumerate(mask) if use]
    with_memory = cache[index[0]].get("clip") is not None
    with torch.no_grad():
        batch = make_batch(records, index, cache, host, with_memory)
        alpha, bias = gate(feats[torch.as_tensor(index, device=feats.device)])
        if bias is None:
            bias = torch.full_like(alpha, 0.0)
        traj = run_gate(host._model, batch, alpha, bias, steps)
        table = {
            "n": len(index),
            "gate_ade": round(float((traj - batch["future"]).norm(dim=-1).mean()), 3),
            "alpha_mean": round(float(alpha.mean()), 3),
        }
        if with_memory:
            table["bias_mean"] = round(float(bias.mean()), 3)
        for ref_alpha, ref_bias in references:
            traj_ref = run_gate(
                host._model,
                batch,
                torch.full_like(alpha, ref_alpha),
                torch.full_like(alpha, ref_bias),
                steps,
            )
            table[f"ade_alpha{ref_alpha:g}_bias{ref_bias:g}"] = round(
                float((traj_ref - batch["future"]).norm(dim=-1).mean()), 3
            )
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--stratify", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--dev-weight", type=float, default=1.0)
    parser.add_argument("--curv-weight", type=float, default=0.5)
    parser.add_argument("--video-memory", action="store_true")
    parser.add_argument("--memory-index", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    records = load_records(args.records, args.limit, args.stratify)
    memory_index = None
    if args.video_memory:
        if not args.memory_index:
            raise ValueError("--video-memory requires --memory-index")
        memory_index = json.load(open(args.memory_index, encoding="utf-8"))
    log(f"records={len(records)} video_memory={bool(memory_index)}")

    cfg = SimWAMHostConfig(n_samples=1, video_size=(384, 672), load_text_encoder=True, prompt=FIXED_PROMPT)
    if args.checkpoint:
        cfg.checkpoint = args.checkpoint
    host = SimWAMHost(cfg).load()
    model = host._model
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    log("model ready (frozen)")

    cache = prepare_cache(records, host, memory_index)

    raw = np.stack([features_of(record) for record in records]).astype(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite memory features: check dt sign and exposure columns")
    mean, std = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
    feats = torch.from_numpy((raw - mean) / std).to(host.cfg.device)

    places = sorted({record["place"] for record in records})
    val_places = set(places[::5])
    val_mask = np.asarray([record["place"] in val_places for record in records])
    train_index = [i for i, use in enumerate(val_mask) if not use]
    log(f"train={len(train_index)} val={int(val_mask.sum())} places={len(places)}")

    gate = AlphaModel(raw.shape[1], bool(memory_index)).to(device=host.cfg.device)
    gate.set_stats(mean, std)
    optimizer = torch.optim.Adam(gate.parameters(), lr=args.lr)
    history = []
    for epoch in range(args.epochs):
        order = np.random.RandomState(args.seed + epoch).permutation(len(train_index))
        totals, parts = [], []
        for start in range(0, len(order), args.batch):
            chunk = [train_index[i] for i in order[start : start + args.batch]]
            batch = make_batch(records, chunk, cache, host, bool(memory_index))
            alpha, bias = gate(feats[torch.as_tensor(chunk, device=feats.device)])
            if bias is None:
                bias = torch.full_like(alpha, 0.0)
            traj = run_gate(model, batch, alpha, bias, args.steps)
            loss, metrics = loss_of(traj, batch, args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            optimizer.step()
            totals.append(float(loss))
            parts.append(metrics)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": round(float(np.mean(totals)), 3),
                "ade": round(float(np.mean([p["ade"] for p in parts])), 3),
                "deviation": round(float(np.mean([p["deviation"] for p in parts])), 3),
            }
        )
        log(f"epoch {epoch + 1}/{args.epochs} {history[-1]}")

    validation = evaluate(host, records, cache, gate, val_mask, feats, args.steps)
    log(f"val {validation}")

    weight = gate.linear.weight.detach().cpu().numpy()
    out_gate = AlphaGate(
        w=weight[0],
        b=float(gate.linear.bias.detach().cpu()[0]),
        mean=mean,
        std=std,
        steps=args.steps,
    )
    out_gate.save(os.path.join(args.out, "alpha.npz"))
    if memory_index:
        np.savez(
            os.path.join(args.out, "video_gate.npz"),
            kind=np.array(["video_bias"]),
            w=weight[1],
            b=float(gate.linear.bias.detach().cpu()[1]),
            mean=mean,
            std=std,
        )

    alpha_all = out_gate.predict_alpha(raw)
    by_exposure = {}
    for lo, hi in EXPOSURE_BUCKETS:
        subset = [i for i, record in enumerate(records) if lo <= record["exposure"] <= hi]
        if subset:
            entry = {"n": len(subset), "alpha_mean": round(float(np.mean(alpha_all[subset])), 3)}
            if memory_index:
                bias_all = ((raw - mean) / std) @ weight[1] + float(gate.linear.bias.detach().cpu()[1])
                entry["bias_mean"] = round(float(np.mean(bias_all[subset])), 3)
            by_exposure[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = entry
    summary = {
        "records": len(records),
        "train": len(train_index),
        "val_records": int(val_mask.sum()),
        "places": len(places),
        "steps": args.steps,
        "epochs": args.epochs,
        "lr": args.lr,
        "dev_weight": args.dev_weight,
        "curv_weight": args.curv_weight,
        "video_memory": bool(memory_index),
        "history": history,
        "val": validation,
        "alpha_weights": {
            name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, out_gate.w)
        },
        "alpha_bias": round(out_gate.b, 4),
        "alpha_by_exposure": by_exposure,
    }
    if memory_index:
        summary["video_weights"] = {
            name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, weight[1])
        }
        summary["video_bias"] = round(float(gate.linear.bias.detach().cpu()[1]), 4)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
