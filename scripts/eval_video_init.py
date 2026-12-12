"""Compare memory-conditioned video rollouts against plain sampling.

Conditions (all share the same current frame and seed):

* ``random-20`` / ``random-4``: plain sampling from Gaussian noise, 20 and 4
  steps; the first is the quality reference, the second the latency reference.
* ``memctx-4`` / ``memctx-20``: the earlier visit's clip is prefilled once at
  timestep 0 and appended as fixed attention context, so every generated frame
  can attend it while the clip itself is never updated.

This is the "unfamiliar scene starts from noise, familiar scene starts from the
remembered clip" contrast, measured on the world model's own rollout.

Metrics per sample: future-latent rel-L2 / cosine against the VAE encoding of the
real clip, decoded last-frame PSNR and SSIM, temporal difference, optical-flow
warp error and wall clock.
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
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.eval.video_metrics import cosine, rel_l2
from dcrm.host import SimWAMHost, SimWAMHostConfig
from dcrm.paths import clip_index_path
from dcrm.rollout.kv import denoise_video, encode_clip_latents

FIXED_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Based on the past 2 seconds videos, predict and generate the next 4 seconds of "
    "realistic driving continuation, Maintain temporal consistency, stable camera "
    "perspective, natural motion flow without jitter or artifacts, clear details, and "
    "realistic physics. "
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float(10.0 * np.log10(255.0**2 / max(mse, 1e-8)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def warp_error(frames: list[Image.Image]) -> float:
    """Mean photometric error after warping a frame by the flow to the previous one.

    No ground-truth flow is available, so the flow is estimated with Farneback and
    the residual is used as a temporal-consistency proxy: lower means the generated
    clip moves coherently instead of flickering.
    """
    import cv2

    arrays = [np.asarray(frame, dtype=np.uint8) for frame in frames]
    residuals = []
    for index in range(len(arrays) - 1):
        previous = cv2.cvtColor(arrays[index], cv2.COLOR_RGB2GRAY)
        current = cv2.cvtColor(arrays[index + 1], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        height, width = previous.shape
        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
        warped = cv2.remap(
            arrays[index + 1],
            (grid_x + flow[..., 0]).astype(np.float32),
            (grid_y + flow[..., 1]).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        residuals.append(float(np.abs(warped.astype(np.float32) - arrays[index]).mean()))
    return float(np.mean(residuals)) if residuals else 0.0


def prepare_frame(host, path: str) -> torch.Tensor:
    """Decode one frame to the model's [3, H, W] float tensor on CPU."""
    image = Image.open(path).convert("RGB")
    image = image.resize((host.cfg.video_size[1], host.cfg.video_size[0]), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1)


def encode_and_cache(model, host, frames: list[str], path: str) -> torch.Tensor:
    """VAE-encode a clip from image paths and store it in the latent cache."""
    tensors = [prepare_frame(host, frame) for frame in frames]
    latent = encode_clip_latents(model, tensors, len(tensors)).cpu()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(latent, path)
    return latent


def temporal_diff(frames: list[Image.Image]) -> float:
    arrays = [np.asarray(frame, dtype=np.float32) for frame in frames]
    if len(arrays) < 2:
        return 0.0
    return float(np.mean([np.abs(arrays[i + 1] - arrays[i]).mean() for i in range(len(arrays) - 1)]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--index", default=clip_index_path("test"))
    parser.add_argument(
        "--memory-index",
        default=clip_index_path("trainval"),
        help="index that holds the earlier visit (memory) clips",
    )
    parser.add_argument("--latent-cache", required=True, help="dir with <token>.pt and memory/<token>.pt")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    records = json.load(open(args.records, encoding="utf-8"))[:: args.stride][: args.limit]
    index = json.load(open(args.index, encoding="utf-8"))
    positions = {
        (log_name, str(frame["token"])): k
        for log_name, frames in index.items()
        for k, frame in enumerate(frames)
    }
    memory_index = json.load(open(args.memory_index, encoding="utf-8"))
    memory_positions = {
        (log_name, str(frame["token"])): k
        for log_name, frames in memory_index.items()
        for k, frame in enumerate(frames)
    }
    log(f"records={len(records)}")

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
    context = host._context[None]
    context_mask = host._context_mask[None]
    log("model ready")

    conditions = {
        "random-20": {"context_latents": None, "steps": 20},
        "random-4": {"context_latents": None, "steps": 4},
        "memctx-4": {"context_latents": "memory", "steps": 4},
        "memctx-20": {"context_latents": "memory", "steps": 20},
    }
    rows = []
    rows_path = os.path.join(args.out, "rows.jsonl")
    rows_handle = open(rows_path, "w", encoding="utf-8")
    for number, record in enumerate(records):
        token = record["token"]
        key = positions.get((record["log"], token))
        if key is None or key + args.frames > len(index[record["log"]]):
            log(f"skip {token}: clip not in the index")
            continue

        try:
            first_path = os.path.join(args.latent_cache, f"{token}.pt")
            if os.path.exists(first_path):
                first_latent = torch.load(first_path, map_location="cpu", weights_only=True)
            else:
                first_latent = encode_and_cache(model, host, [record["path"]], first_path)
            first_latent = first_latent.to(device=host.cfg.device, dtype=torch.bfloat16)

            memory_path = os.path.join(args.latent_cache, "memory", f"{token}.pt")
            if os.path.exists(memory_path):
                memory_latent = torch.load(memory_path, map_location="cpu", weights_only=True)
            else:
                memory_key = memory_positions.get((record["mem_log"], str(record["mem_token"])))
                if memory_key is None or memory_key + args.frames > len(memory_index[record["mem_log"]]):
                    log(f"skip {token}: memory clip not in the index")
                    continue
                memory_frames = [
                    memory_index[record["mem_log"]][memory_key + step]["path"]
                    for step in range(args.frames)
                ]
                memory_latent = encode_and_cache(model, host, memory_frames, memory_path)
            memory_latent = memory_latent.to(device=host.cfg.device, dtype=torch.bfloat16)

            clip_paths = [index[record["log"]][key + step]["path"] for step in range(args.frames)]
            clip_frames = [prepare_frame(host, path) for path in clip_paths]
            real_latent = encode_clip_latents(model, clip_frames, args.frames)
            real_last = np.asarray(
                Image.open(clip_paths[-1]).convert("RGB").resize((args.width, args.height))
            )

            for name, spec in conditions.items():
                start = time.time()
                with torch.no_grad():
                    latent = denoise_video(
                        model,
                        first_latent,
                        num_frames=args.frames,
                        height=args.height,
                        width=args.width,
                        context=context,
                        context_mask=context_mask,
                        context_latents=memory_latent if spec["context_latents"] == "memory" else None,
                        num_inference_steps=spec["steps"],
                        seed=args.seed,
                        return_latents=True,
                    )
                latency = time.time() - start
                frames = model._decode_latents(latent)
                last = np.asarray(frames[-1])
                rows.append(
                    {
                        "token": token,
                        "condition": name,
                        "steps": spec["steps"],
                        "exposure": record.get("exposure"),
                        "mem_ade": record.get("mem_ade"),
                        "latent_rel_l2": rel_l2(latent, real_latent),
                        "latent_cosine": cosine(latent, real_latent),
                        "last_psnr": psnr(last, real_last),
                        "last_ssim": ssim(last, real_last),
                        "temporal_diff": temporal_diff(frames),
                        "warp_error": warp_error(frames),
                        "latency_s": latency,
                    }
                )
                rows_handle.write(json.dumps(rows[-1]) + "\n")
                rows_handle.flush()
                log(
                    f"{number + 1}/{len(records)} {name} psnr={rows[-1]['last_psnr']:.2f} "
                    f"latency={latency:.2f}s"
                )
        except Exception as error:  # a single unreadable clip must not stop the sweep
            log(f"skip {token}: {type(error).__name__}: {error}")
            continue
    rows_handle.close()

    summary = {}
    for name in conditions:
        subset = [row for row in rows if row["condition"] == name]
        if not subset:
            continue
        summary[name] = {
            "n": len(subset),
            "latent_rel_l2": round(float(np.mean([row["latent_rel_l2"] for row in subset])), 4),
            "latent_cosine": round(float(np.mean([row["latent_cosine"] for row in subset])), 4),
            "last_psnr": round(float(np.mean([row["last_psnr"] for row in subset])), 3),
            "last_ssim": round(float(np.mean([row["last_ssim"] for row in subset])), 4),
            "temporal_diff": round(float(np.mean([row["temporal_diff"] for row in subset])), 3),
            "warp_error": round(float(np.mean([row["warp_error"] for row in subset])), 3),
            "latency_s": round(float(np.mean([row["latency_s"] for row in subset])), 3),
        }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"conditions": summary, "rows": rows}, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
