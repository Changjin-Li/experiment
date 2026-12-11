"""Train the memory injection gate by direct PDMS policy optimization.

The gate outputs the mean of a logit-normal policy over the injection strength
``alpha``: ``z = mu(f) + sigma * eps``, ``alpha = sigmoid(z)`` and

    x_start = alpha * memory_trajectory + (1 - alpha) * noise.

PDMS is not differentiable, so the parameters are updated with the score
function estimator (REINFORCE) instead of backpropagating through the sampler:

    loss = -mean_i (R_i - b_i) * log pi(z_i | f_i)

where ``R_i`` is the PDMS of the sampled trajectory and ``b_i`` the PDMS of the
plain sampler on the same visit (used as a per-visit baseline). Advantages are
divided by their batch standard deviation only to keep the step size stable.
Training therefore optimizes PDMS itself, with no surrogate metric and no
discrete candidate grid.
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
from dcrm.rollout.joint import sample_action_from_mix
from dcrm.rfwm.familiarity.gate import AlphaGate
from scripts.gate_pdm import (
    BASE_STEPS,
    EXPOSURE_BUCKETS,
    FIXED_PROMPT,
    H,
    N_SAMPLES,
    action_to_traj,
    build_metric_cache_helpers,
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


def run_policy(model, entry, alpha: torch.Tensor, steps: int) -> np.ndarray:
    """Sample one trajectory at the given injection strength."""
    action = sample_action_from_mix(
        model,
        image_latents=entry["latent"],
        context=entry["context"],
        context_mask=entry["mask"],
        prior=entry["prior"][None],
        noise=entry["noise"][None],
        alpha=alpha.reshape(1),
        steps=steps,
    )
    return action_to_traj(action[0].float().cpu().numpy())


def prepare_cache(records, host, scorer) -> tuple[list[dict], np.ndarray, list[dict], np.ndarray]:
    """Cache per-visit tensors, the plain sampler baseline PDMS and the features."""
    model = host._model
    cache, raw, keep, baselines = [], [], [], []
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
            base = np.asarray(
                model.infer_action(
                    prompt=None,
                    input_image=image,
                    action_horizon=H,
                    proprio=proprio,
                    context=context,
                    context_mask=mask,
                    num_inference_steps=BASE_STEPS,
                    seed=0,
                    num_samples=N_SAMPLES,
                )["action"],
                dtype=np.float32,
            )
        try:
            base_scores = [
                scorer.score(record["log"], record["token"], action_to_traj(item)) for item in base
            ]
        except KeyError:
            log(f"skip {record['token']}: not a valid PDM token")
            continue
        generator = torch.Generator().manual_seed(1000 + number)
        cache.append(
            {
                "latent": latent,
                "context": context,
                "mask": mask,
                "prior": torch.from_numpy(
                    traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32))
                ).to(device=host.cfg.device, dtype=torch.bfloat16),
                "noise": torch.randn((H, 3), generator=generator, dtype=torch.float32).to(
                    device=host.cfg.device, dtype=torch.bfloat16
                ),
                "log": record["log"],
                "token": record["token"],
            }
        )
        keep.append(record)
        raw.append(features_of(record))
        baselines.append(float(np.mean(base_scores)))
        if (number + 1) % 25 == 0:
            log(f"cache {number + 1}/{len(records)}")
    torch.cuda.empty_cache()
    return cache, np.stack(raw).astype(np.float32), keep, np.asarray(baselines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--stratify", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--policy-sigma", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    records = json.load(open(args.records, encoding="utf-8"))
    if args.limit and len(records) > args.limit:
        records = (
            stratified_sample(records, args.limit)
            if args.stratify
            else records[:: max(len(records) // args.limit, 1)][: args.limit]
        )
    log(f"records={len(records)}")

    cfg = SimWAMHostConfig(n_samples=1, video_size=(384, 672), load_text_encoder=True, prompt=FIXED_PROMPT)
    if args.checkpoint:
        cfg.checkpoint = args.checkpoint
    host = SimWAMHost(cfg).load()
    model = host._model
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    scorer = build_metric_cache_helpers(args.split)
    log("model+scorer ready")

    cache, raw, records, base_pdms = prepare_cache(records, host, scorer)
    log(f"cache ready n={len(cache)}")

    mean, std = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
    feats = torch.from_numpy((raw - mean) / std).to(host.cfg.device)

    places = sorted({record["place"] for record in records})
    val_places = set(places[::5])
    val_mask = np.asarray([record["place"] in val_places for record in records])
    train_index = [i for i, use in enumerate(val_mask) if not use]
    log(f"train={len(train_index)} val={int(val_mask.sum())}")

    gate = PolicyGate(raw.shape[1]).to(device=host.cfg.device)
    gate.set_stats(mean, std)
    optimizer = torch.optim.Adam(gate.parameters(), lr=args.lr)

    history = []
    for epoch in range(args.epochs):
        order = np.random.RandomState(args.seed + epoch).permutation(len(train_index))
        rewards, advantages, alphas = [], [], []
        for start in range(0, len(order), args.batch):
            chunk = [train_index[i] for i in order[start : start + args.batch]]
            entries = []
            for i in chunk:
                mu = gate.mu(feats[i : i + 1])
                eps = torch.randn(1, device=host.cfg.device)
                z = mu + args.policy_sigma * eps
                alpha = torch.sigmoid(z)
                with torch.no_grad():
                    traj = run_policy(model, cache[i], alpha, args.steps)
                    reward = scorer.score(cache[i]["log"], cache[i]["token"], traj)
                # Score function of the logit-normal policy: log pi(z | f).
                logp = torch.distributions.Normal(mu, args.policy_sigma).log_prob(z).sum()
                entries.append((logp, reward - float(base_pdms[i])))
                rewards.append(reward)
                alphas.append(float(alpha))
            advantage = np.asarray([entry[1] for entry in entries])
            scale = float(np.std(advantage)) + 1e-6
            loss = -sum(
                float(entry[1] / scale) * entry[0] for entry in entries
            ) / len(entries)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            optimizer.step()
            advantages.extend(advantage.tolist())
        history.append(
            {
                "epoch": epoch + 1,
                "pdms": round(float(np.mean(rewards)), 4),
                "base_pdms": round(float(np.mean(base_pdms[train_index])), 4),
                "advantage": round(float(np.mean(advantages)), 4),
                "advantage_std": round(float(np.std(advantages)) + 1e-6, 4),
                "alpha_mean": round(float(np.mean(alphas)), 3),
            }
        )
        log(f"epoch {epoch + 1}/{args.epochs} {history[-1]}")

    with torch.no_grad():
        val_mu = gate.mu(feats)
        val_alpha = torch.sigmoid(val_mu)
        table = {}
        for name, alphas in (
            ("policy", val_alpha),
            ("alpha0.6", torch.full_like(val_alpha, 0.6)),
            ("alpha0.9", torch.full_like(val_alpha, 0.9)),
            ("alpha1.0", torch.full_like(val_alpha, 1.0)),
        ):
            scores = []
            for i in range(len(records)):
                if not val_mask[i]:
                    continue
                traj = run_policy(model, cache[i], alphas[i : i + 1], args.steps)
                scores.append(scorer.score(cache[i]["log"], cache[i]["token"], traj))
            table[name] = round(float(np.mean(scores)), 4)
        table["base"] = round(float(np.mean(base_pdms[val_mask])), 4)
    log(f"val {table}")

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
        "train": len(train_index),
        "val": int(val_mask.sum()),
        "steps": args.steps,
        "epochs": args.epochs,
        "lr": args.lr,
        "policy_sigma": args.policy_sigma,
        "history": history,
        "val_pdms": table,
        "alpha_weights": {
            name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, out_gate.w)
        },
        "alpha_bias": round(out_gate.b, 4),
        "alpha_by_exposure": by_exposure,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
