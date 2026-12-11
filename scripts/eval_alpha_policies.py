"""Paired multi-seed PDMS comparison of memory injection policies.

Single-sample PDMS is very noisy, so every policy is evaluated with the same set
of sampler seeds (paired design): the per-record difference against the plain
sampler is much tighter than comparing independent runs. The learned gate is
evaluated alongside fixed injection strengths to check whether training actually
lands near the best strength.

With ``--video-memory`` the learned video-side K/V bias is added. Three extra
rows then use the *same* joint sampler and the *same* noise per seed, so the two
memory channels can be separated:

* ``joint_alpha*``    - fixed flow initialization, no visual memory;
* ``joint_policy``    - learned alpha, no visual memory;
* ``joint_policy_video`` - learned alpha plus learned K/V bias.

``joint_policy_video - joint_policy`` is the contribution of the video channel.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.eval.pdm_pool import PdmPool, build_pdm_scorer
from dcrm.rollout import infer_action_with_prior
from dcrm.rfwm.familiarity.gate import AlphaGate, BiasGate
from scripts.gate_pdm import (
    BASE_STEPS,
    FIXED_PROMPT,
    H,
    N_SAMPLES,
    action_to_traj,
    features_of,
    load_model,
    stratified_sample,
    traj_to_action,
)
from scripts.train_gate_reinforce import (
    LatentCache,
    MemoryClipCache,
    compact_memory_paths,
    sample_actions,
)


def log(message: str) -> None:
    print(message, flush=True)


def noise_for(token: str, seed: int) -> torch.Tensor:
    """Deterministic start noise per (token, seed) so all joint rows are paired."""
    state = np.random.RandomState((int(token[:8], 16) + 7919 * seed) % (2**31))
    return torch.from_numpy(state.randn(H, 3).astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--stratify", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--alpha-model", default="")
    parser.add_argument("--alphas", default="0.3,0.6,0.9,1.0")
    parser.add_argument("--video-memory", action="store_true")
    parser.add_argument("--video-gate", default="")
    parser.add_argument("--memory-index", default="")
    parser.add_argument("--video-alpha", type=float, default=0.6)
    parser.add_argument("--latent-cache", default="")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    records = json.load(open(args.records, encoding="utf-8"))
    if args.limit and len(records) > args.limit:
        records = (
            stratified_sample(records, args.limit)
            if args.stratify
            else records[:: max(len(records) // args.limit, 1)][: args.limit]
        )
    alphas = [float(part) for part in args.alphas.split(",") if part.strip()]

    if args.video_memory:
        if not args.alpha_model or not args.memory_index or not args.video_gate:
            raise SystemExit("--video-memory requires --alpha-model, --memory-index and --video-gate")

    host = load_model(prompt=FIXED_PROMPT, checkpoint=args.checkpoint)
    # The main-process scorer warms each metric cache sequentially; policy
    # scores then run in the pool without two workers racing on one token.
    scorer = build_pdm_scorer(args.split)
    model = host._model
    gate = AlphaGate.load(args.alpha_model) if args.alpha_model else None
    bias_gate = BiasGate.load(args.video_gate) if args.video_memory else None

    latent_cache = clip_cache = None
    if bias_gate is not None:
        clip_index = json.load(open(args.memory_index, encoding="utf-8"))
        memory_paths = compact_memory_paths(records, clip_index)
        del clip_index
        gc.collect()
        cache_dir = args.latent_cache or os.path.join(args.out, "latents")
        latent_cache = LatentCache(host, cache_dir, args.threads)
        clip_cache = MemoryClipCache(host, os.path.join(cache_dir, "memory"), memory_paths, args.threads)
        log(f"video memory paths={len(memory_paths)}")

    joint_names = (
        [f"joint_alpha{args.video_alpha:g}", "joint_policy", "joint_policy_video"]
        if bias_gate is not None
        else []
    )
    policy_names = [f"alpha{alpha:g}" for alpha in alphas]
    if gate is not None:
        policy_names.append("policy")
    policy_names.extend(joint_names)
    log(f"ready records={len(records)} alphas={alphas} seeds={args.seeds} joint={joint_names}")

    rows = []
    with PdmPool(args.split, workers=args.workers) as pool:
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
            context = host._context[None]
            context_mask = host._context_mask[None]
            prior = torch.from_numpy(traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32)))

            with torch.no_grad():
                base = np.asarray(
                    model.infer_action(
                        prompt=None,
                        input_image=image,
                        action_horizon=H,
                        proprio=proprio,
                        context=context,
                        context_mask=context_mask,
                        num_inference_steps=BASE_STEPS,
                        seed=0,
                        num_samples=N_SAMPLES,
                    )["action"],
                    dtype=np.float32,
                )
            base_scores = [
                scorer.score(record["log"], record["token"], action_to_traj(item)) for item in base
            ]
            row = {
                "token": record["token"],
                "exposure": record["exposure"],
                "base": float(np.mean(base_scores)),
            }
            policies = {f"alpha{alpha:g}": alpha for alpha in alphas}
            if gate is not None:
                policies["policy"] = float(gate.predict_alpha(features_of(record)[None, :])[0])
            requests, names = [], []
            for name, alpha in policies.items():
                for seed in range(args.seeds):
                    with torch.no_grad():
                        action = np.asarray(
                            infer_action_with_prior(
                                model,
                                image,
                                context,
                                context_mask,
                                priors=[prior],
                                start_sigmas=[1.0 - alpha],
                                steps=args.steps,
                                proprio=proprio,
                                seed=seed,
                            )[0].float().cpu(),
                            dtype=np.float32,
                        )
                    requests.append((record["log"], record["token"], action_to_traj(action)))
                    names.append(name)
            joint = []
            if bias_gate is not None and "mem_log" in record:
                alpha_policy = float(gate.predict_alpha(features_of(record)[None, :])[0])
                bias_policy = float(bias_gate.predict_bias(features_of(record)[None, :])[0])
                row["policy_alpha"] = alpha_policy
                row["policy_bias"] = bias_policy
                joint = [
                    (joint_names[0], args.video_alpha, False),
                    (joint_names[1], alpha_policy, False),
                    (joint_names[2], alpha_policy, True),
                ]
                latents = latent_cache.get_many([record])
                priors = {record["token"]: prior}
                clips = clip_cache.get_many([record])
                for name, alpha_value, use_bias in joint:
                    for seed in range(args.seeds):
                        noises = {record["token"]: noise_for(record["token"], seed)}
                        actions = sample_actions(
                            host,
                            [record],
                            latents,
                            clips if use_bias else None,
                            priors,
                            noises,
                            torch.tensor([alpha_value], device=host.cfg.device),
                            torch.tensor([bias_policy], device=host.cfg.device) if use_bias else None,
                            args.steps,
                        )
                        requests.append((record["log"], record["token"], action_to_traj(actions[0])))
                        names.append(name)
                for name, alpha_value, _ in joint:
                    row[f"{name}_alpha"] = alpha_value
            scores = pool.score(requests)
            for name in policies:
                values = [score for score, key in zip(scores, names) if key == name]
                row[name] = float(np.nanmean(values))
                row[f"{name}_alpha"] = policies[name]
            for name, _, _ in joint:
                values = [score for score, key in zip(scores, names) if key == name]
                row[name] = float(np.nanmean(values))
            rows.append(row)
            with open(os.path.join(args.out, f"{record['token']}.json"), "w", encoding="utf-8") as handle:
                json.dump(row, handle)
            summary = {"n": len(rows), "base": round(float(np.mean([r["base"] for r in rows])), 4)}
            for name in policy_names:
                available = [r[name] for r in rows if name in r]
                summary[name] = round(float(np.mean(available)), 4) if available else None
            log(f"{number + 1}/{len(records)} {summary}")

    summary = {"n": len(rows), "seeds": args.seeds, "steps": args.steps}
    summary["base"] = round(float(np.mean([r["base"] for r in rows])), 4)
    for name in policy_names:
        present = [r for r in rows if name in r]
        values = np.asarray([r[name] for r in present])
        base = np.asarray([r["base"] for r in present])
        entry = {
            "pdms": round(float(np.nanmean(values)), 4),
            "gain_vs_base": round(float(np.nanmean(values - base)), 4),
            "gain_se": round(float(np.nanstd(values - base, ddof=1) / np.sqrt(len(present))), 4),
            "wins": int(np.nansum(values > base)),
            "n": len(present),
        }
        if f"{name}_alpha" in present[0]:
            entry["alpha_mean"] = round(float(np.mean([r[f"{name}_alpha"] for r in present])), 3)
        summary[name] = entry
    if "policy_bias" in rows[0]:
        summary["policy_bias_mean"] = round(float(np.mean([r["policy_bias"] for r in rows])), 3)
    for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 20), (21, 10**9)):
        subset = [r for r in rows if lo <= r["exposure"] <= hi]
        if not subset:
            continue
        entry = {"n": len(subset), "base": round(float(np.mean([r["base"] for r in subset])), 4)}
        for name in policy_names:
            available = [r[name] for r in subset if name in r]
            if available:
                entry[name] = round(float(np.mean(available)), 4)
        summary[f"exp{lo}-{hi if hi < 10**9 else 'inf'}"] = entry
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
