"""Memory-clip quality comparison for the VGGT static-memory prototype.

Compares a list of pair files / memory pipelines on the same 56 test pairs:
anchored memory clip (optionally low-passed) against the real target clip, both
in latent space (rel-L2 / cosine) and in decoded pixel space on the 8 future
frames (PSNR / SSIM / LPIPS).  The target clip is shared, so variants are paired.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dcrm.eval.video_metrics import LpipsMetric, psnr, rel_l2, ssim
from dcrm.experiments.provenance import save_json
from dcrm.experiments.video_memory import build_vae
from dcrm.rfwm.injection.appearance import appearance_reference


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    with np.load(path) as data:
        latent = torch.from_numpy(np.asarray(data["latents"], dtype=np.float32))
    return latent.unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def decode_frames(vae, latent: torch.Tensor, device: str) -> list[np.ndarray]:
    with torch.no_grad():
        video = vae.decode(latent, device=device)[0].float().clamp(-1, 1)
        video = ((video + 1.0) * 127.5).to(torch.uint8)
    return [
        video[:, t].permute(1, 2, 0).cpu().numpy() for t in range(video.shape[1])
    ]


def metric_block(gen: list[np.ndarray], real: list[np.ndarray], lpips_model) -> dict:
    future = list(range(1, 9))
    psnrs = [psnr(gen[t], real[t]) for t in future]
    ssims = [ssim(gen[t], real[t]) for t in future]
    lpips_values = lpips_model.per_frame(
        [gen[t] for t in future], [real[t] for t in future]
    )
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "lpips": float(np.mean(lpips_values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spec",
        required=True,
        help="comma list name=path[:appearance], e.g. raw=a.json,lowpass=a.json:lowpass4",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "cuda"
    device_obj = torch.device(device)

    variants = []
    for item in args.spec.split(","):
        name, rest = item.split("=", 1)
        if ":" in rest:
            path, appearance = rest.split(":", 1)
        else:
            path, appearance = rest, ""
        variants.append((name.strip(), path, appearance.strip()))
    payloads = {}
    for name, path, _ in variants:
        with open(path, "r", encoding="utf-8") as handle:
            payloads[name] = json.load(handle)["records"]
    n = min(len(records) for records in payloads.values())
    if args.limit:
        n = min(n, args.limit)
    records0 = payloads[variants[0][0]][:n]
    for name, records in payloads.items():
        tokens = [record["target"]["token"] for record in records[:n]]
        if tokens != [record["target"]["token"] for record in records0]:
            raise ValueError(f"variant {name} has a different target order")

    vae = build_vae(device)
    lpips_model = LpipsMetric(net="alex", device=device)
    log(f"variants={[name for name, _, _ in variants]} pairs={n}")

    rows = []
    started = time.time()
    for index, base_record in enumerate(records0):
        token = base_record["target"]["token"]
        target = load_latent(base_record["target"]["path"], device_obj)
        real_frames = decode_frames(vae, target, device)
        first_frame = target[:, :, 0:1]
        row = {"token": token, "variants": {}}
        for name, path, appearance in variants:
            record = payloads[name][index]
            memory = load_latent(record["memory"]["path"], device_obj)
            if memory.shape != target.shape:
                raise ValueError(f"{token} {name}: shape mismatch {memory.shape} vs {target.shape}")
            memory = memory + (first_frame - memory[:, :, 0:1])
            if appearance:
                memory = appearance_reference(memory, first_frame, appearance)
            latent_rel_l2 = rel_l2(memory, target)
            frames = decode_frames(vae, memory, device)
            block = metric_block(frames, real_frames, lpips_model)
            block["rel_l2"] = float(latent_rel_l2)
            row["variants"][name] = block
        rows.append(row)
        if (index + 1) % 10 == 0 or index + 1 == n:
            log(f"{index + 1}/{n} {time.time() - started:.0f}s")

    metrics = ("rel_l2", "psnr", "ssim", "lpips")
    summary = {"n": n, "variants": {}, "paired": {}}
    for name, _, _ in variants:
        summary["variants"][name] = {
            metric: round(float(np.mean([row["variants"][name][metric] for row in rows])), 5)
            for metric in metrics
        }
    reference = variants[0][0]
    for name, _, _ in variants[1:]:
        paired = {}
        for metric in metrics:
            deltas = np.asarray(
                [
                    row["variants"][name][metric] - row["variants"][reference][metric]
                    for row in rows
                ],
                dtype=np.float64,
            )
            higher_better = metric in ("psnr", "ssim")
            wins = int((deltas > 0).sum()) if higher_better else int((deltas < 0).sum())
            losses = int((deltas < 0).sum()) if higher_better else int((deltas > 0).sum())
            paired[metric] = {
                "delta": round(float(deltas.mean()), 6),
                "se": round(float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6),
                "wins": wins,
                "losses": losses,
                "ties": int(len(deltas) - wins - losses),
            }
        summary["paired"][f"{name}_vs_{reference}"] = paired
    save_json(args.out, summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
