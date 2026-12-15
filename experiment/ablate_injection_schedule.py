"""Small-scale ablation of the shared memory delivery schedule.

Compares the old constant-per-step guidance (``constant``, sigma_stop=-1: final
step included) with the unified budgeted schedule (``budget``, sigma_stop=0:
cumulative memory retention equals lambda and the final low-noise step is
model-driven) on the same test pairs, noise samples and memory preparation.
Reports latent fidelity and decoded PSNR / SSIM / LPIPS on future frames.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dcrm.eval.video_metrics import LpipsMetric, cosine, psnr, rel_l2, ssim
from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rfwm.injection.appearance import prepare_memory
from dcrm.rfwm.injection.delivery import denoise_with_memory
from dcrm.rollout.video import denoise_video

METRICS = ("rel_l2", "cosine", "psnr", "ssim", "lpips")
HIGHER_IS_BETTER = {
    "rel_l2": False,
    "cosine": True,
    "psnr": True,
    "ssim": True,
    "lpips": False,
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    with np.load(path) as data:
        latent = torch.from_numpy(np.asarray(data["latents"], dtype=np.float32))
    return latent.unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def frame_metrics(
    latents: torch.Tensor,
    real: torch.Tensor,
    model,
    real_frames: list[np.ndarray],
    lpips_metric: LpipsMetric,
) -> dict:
    frames = [np.asarray(frame) for frame in model._decode_latents(latents)]
    future = list(range(1, 9))
    return {
        "rel_l2": rel_l2(latents, real),
        "cosine": cosine(latents, real),
        "psnr": float(np.mean([psnr(frames[t], real_frames[t]) for t in future])),
        "ssim": float(np.mean([ssim(frames[t], real_frames[t]) for t in future])),
        "lpips": float(
            np.mean(
                lpips_metric.per_frame(
                    [frames[t] for t in future], [real_frames[t] for t in future]
                )
            )
        ),
    }


def paired(rows: list[dict], left: str, right: str, metric: str) -> dict:
    delta = np.asarray(
        [row[left][metric] - row[right][metric] for row in rows], dtype=np.float64
    )
    higher = HIGHER_IS_BETTER[metric]
    wins = int((delta > 0).sum()) if higher else int((delta < 0).sum())
    losses = int((delta < 0).sum()) if higher else int((delta > 0).sum())
    return {
        "delta": round(float(delta.mean()), 6),
        "se": round(float(delta.std(ddof=1) / np.sqrt(len(delta))), 6),
        "wins": wins,
        "losses": losses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-appearance", default="lowpass4")
    parser.add_argument(
        "--variants",
        default="constant:-1,budget:-1",
        help="comma list of schedule:sigma_stop",
    )
    parser.add_argument("--strengths", default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    if not args.pairs or not args.out:
        raise SystemExit("--pairs and --out are required (directly or through --config)")

    variants = []
    for item in args.variants.split(","):
        if not item:
            continue
        schedule, stop = item.split(":")
        variants.append((schedule, float(stop)))
    strengths = [float(value) for value in args.strengths.split(",") if value]
    with open(args.pairs, encoding="utf-8") as handle:
        records = json.load(handle)["records"]
    if args.limit:
        records = records[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    log(f"records={len(records)} variants={variants} strengths={strengths}")

    cfg = SimWAMHostConfig(
        checkpoint=args.checkpoint,
        load_text_encoder=True,
        prompt=DEFAULT_PROMPT,
    )
    host = SimWAMHost(cfg).load()
    model = host._model
    device = torch.device(cfg.device)
    context = host._context[None]
    context_mask = host._context_mask[None]
    lpips_metric = LpipsMetric(net=args.lpips_net, device=str(device))
    log("model and LPIPS ready")

    rows = []
    rows_path = os.path.join(args.out, "rows.jsonl")
    handle = open(rows_path, "w", encoding="utf-8")
    started = time.time()
    for number, record in enumerate(records):
        memory = load_latent(record["memory"]["path"], device)
        real = load_latent(record["target"]["path"], device)
        if memory.shape != real.shape:
            log(f"skip {record['target']['token']}: shape mismatch")
            continue
        first_frame = real[:, :, 0:1]
        memory_inj = prepare_memory(
            memory,
            first_frame,
            anchor=True,
            appearance=args.memory_appearance,
        )
        proprio = torch.tensor([record["proprio"]], dtype=torch.float32, device=device)
        ctx, ctx_mask = model._append_proprio_to_context(context, context_mask, proprio)
        noise = torch.randn(
            real.shape,
            generator=torch.Generator(device=device).manual_seed(args.seed + number),
            device=device,
            dtype=torch.float32,
        ).to(real.dtype)
        real_frames = [
            np.asarray(frame) for frame in model._decode_latents(real)
        ]
        row = {"token": record["target"]["token"]}
        with torch.no_grad():
            base = denoise_video(
                model, noise.clone(), 1.0, args.steps, ctx, ctx_mask, first_frame
            )
            row["base"] = frame_metrics(base, real, model, real_frames, lpips_metric)
            for schedule, sigma_stop in variants:
                for strength in strengths:
                    name = f"{schedule}_stop{sigma_stop}_fixed{strength}"
                    latents = denoise_with_memory(
                        model,
                        memory_inj,
                        noise,
                        first_frame,
                        strength,
                        args.steps,
                        ctx,
                        ctx_mask,
                        schedule=schedule,
                        sigma_stop=sigma_stop,
                    )
                    row[name] = frame_metrics(
                        latents, real, model, real_frames, lpips_metric
                    )
        rows.append(row)
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        if (number + 1) % 5 == 0 or number == 0:
            log(f"{number + 1}/{len(records)} {time.time() - started:.0f}s")
    handle.close()

    conditions = ["base"] + [
        f"{schedule}_stop{sigma_stop}_fixed{strength}"
        for schedule, sigma_stop in variants
        for strength in strengths
    ]
    summary = {"n": len(rows), "steps": args.steps, "conditions": {}}
    for name in conditions:
        block = {
            metric: round(float(np.mean([row[name][metric] for row in rows])), 5)
            for metric in METRICS
        }
        summary["conditions"][name] = block
        if name != "base":
            summary["conditions"][name]["vs_base"] = {
                metric: paired(rows, name, "base", metric) for metric in METRICS
            }
    summary["variant_pairs"] = {}
    for strength in strengths:
        left = f"{variants[0][0]}_stop{variants[0][1]}_fixed{strength}"
        for schedule, sigma_stop in variants[1:]:
            right = f"{schedule}_stop{sigma_stop}_fixed{strength}"
            summary["variant_pairs"][f"{right}_vs_{left}"] = {
                metric: paired(rows, right, left, metric) for metric in METRICS
            }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary["conditions"], indent=1))


if __name__ == "__main__":
    main()
