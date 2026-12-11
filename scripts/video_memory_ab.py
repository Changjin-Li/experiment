"""A/B test: does video-side memory K/V injection change PDMS?

For each visit the script runs three policies with identical noise and memory
prior:

1. ``base``     plain SimWAM sampling (no memory),
2. ``off``      action-flow initialized from the memory prior, video memory
                columns masked out (bias -> -inf),
3. ``on``       same action initialization plus video memory K/V of the best
                matching earlier visit, attended with a positive bias.

The memory clip is the earlier visit's own frame plus its next eight frames,
VAE-encoded once and prefilled through the frozen video DiT.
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

from dcrm.eval.pdm_pool import build_pdm_scorer
from dcrm.rollout.joint import sample_action_with_memory_kv
from dcrm.rollout.kv import encode_clip_latents, prefill_video_kv
from dcrm.rfwm.familiarity.gate import AlphaGate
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

MEMORY_FRAMES = 9
OFF_BIAS = -1e4


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def memory_clip(model, host, frames: list[dict], start: int) -> torch.Tensor:
    """VAE-encode the earlier visit's clip [1, C, T, h, w]."""
    indices = list(range(start, min(start + MEMORY_FRAMES, len(frames))))
    tensors = [host._preprocess(frames[i]["path"])[0] for i in indices]
    return encode_clip_latents(model, tensors, MEMORY_FRAMES)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--memory-index", required=True, help="clip index that holds the memory visit frames")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--stratify", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--alpha-model", default="")
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--alpha-steps", type=int, default=10)
    parser.add_argument("--video-bias", default=str(OFF_BIAS) + ",2.0")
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
    memory_index = json.load(open(args.memory_index, encoding="utf-8"))
    biases = [float(part) for part in args.video_bias.split(",") if part.strip()]

    host = load_model(prompt=FIXED_PROMPT, checkpoint=args.checkpoint)
    scorer = build_pdm_scorer(args.split)
    model = host._model
    gate = AlphaGate.load(args.alpha_model) if args.alpha_model else None
    log(f"ready records={len(records)} biases={biases}")

    rows = []
    for number, record in enumerate(records):
        frames = memory_index[record["mem_log"]]
        start = int(record["mem_k"])
        if start + 2 >= len(frames):
            log(f"skip {record['token']}: no memory clip")
            continue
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
        base_scores = [scorer.score(record["log"], record["token"], action_to_traj(item)) for item in base]

        alpha = (
            float(gate.predict_alpha(features_of(record)[None, :])[0])
            if gate is not None
            else float(args.alpha)
        )
        with torch.no_grad():
            latent = memory_clip(model, host, frames, start)
            context_p, mask_p = model._append_proprio_to_context(context, context_mask, proprio[None])
            memory = prefill_video_kv(model, latent, context_p, mask_p)
            memory_kv = [{"k": layer["k"], "v": layer["v"]} for layer in memory.layers]

            first = model._encode_input_image_latents_tensor(image)
            prior = torch.from_numpy(
                traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32))
            )[None].to(device=host.cfg.device, dtype=torch.bfloat16)
            generator = torch.Generator().manual_seed(0)
            noise = torch.randn((1, H, 3), generator=generator, dtype=torch.float32).to(
                device=host.cfg.device, dtype=torch.bfloat16
            )

            row = {
                "place": record["place"],
                "log": record["log"],
                "token": record["token"],
                "exposure": record["exposure"],
                "alpha": alpha,
                "base_mean": float(np.mean(base_scores)),
                "base_max": float(np.max(base_scores)),
                "mem_prior_ade": float(record["mem_ade"]),
            }
            future = np.asarray(record["future"], dtype=np.float64)
            for bias in biases:
                action = sample_action_with_memory_kv(
                    model,
                    image_latents=first,
                    context=context_p,
                    context_mask=mask_p,
                    memory_kv=memory_kv,
                    memory_bias=torch.tensor([bias], device=host.cfg.device),
                    prior=prior,
                    noise=noise,
                    alpha=torch.tensor([alpha], device=host.cfg.device),
                    steps=args.alpha_steps,
                )[0].float().cpu().numpy()
                traj = action_to_traj(action)
                key = "off" if bias < -100 else f"bias{bias:g}"
                row[f"pdms_{key}"] = float(scorer.score(record["log"], record["token"], traj))
                row[f"ade_{key}"] = float(np.linalg.norm(traj - future, axis=1).mean())
        rows.append(row)
        with open(os.path.join(args.out, f"{record['token']}.json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle)
        summary = {"base": round(float(np.mean([r["base_mean"] for r in rows])), 4)}
        for bias in biases:
            key = "off" if bias < -100 else f"bias{bias:g}"
            summary[key] = round(float(np.mean([r[f"pdms_{key}"] for r in rows])), 4)
        log(f"{number + 1}/{len(records)} alpha={alpha:.2f} {summary}")

    summary = {"n": len(rows), "alpha": "gate" if gate is not None else args.alpha}
    summary["base_mean"] = round(float(np.mean([r["base_mean"] for r in rows])), 4)
    summary["base_max"] = round(float(np.mean([r["base_max"] for r in rows])), 4)
    summary["mem_prior_ade"] = round(float(np.mean([r["mem_prior_ade"] for r in rows])), 4)
    for bias in biases:
        key = "off" if bias < -100 else f"bias{bias:g}"
        summary[f"pdms_{key}"] = round(float(np.mean([r[f"pdms_{key}"] for r in rows])), 4)
        summary[f"ade_{key}"] = round(float(np.mean([r[f"ade_{key}"] for r in rows])), 4)
    for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 20), (21, 10**9)):
        subset = [r for r in rows if lo <= r["exposure"] <= hi]
        if not subset:
            continue
        entry = {
            "n": len(subset),
            "base": round(float(np.mean([r["base_mean"] for r in subset])), 4),
        }
        for bias in biases:
            key = "off" if bias < -100 else f"bias{bias:g}"
            entry[key] = round(float(np.mean([r[f"pdms_{key}"] for r in subset])), 4)
        summary[f"exp{lo}-{hi if hi < 10**9 else 'inf'}"] = entry
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
