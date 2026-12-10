"""Feasibility smoke test for SimWAM video rollout (world-model side).

Runs ``infer_joint`` at low resolution / few frames, records latency and peak
VRAM, checks that the first frame is pinned to the condition image and that the
generated frames are not degenerate.

The memory-side plan (two-layer KV memory) only makes sense if this works.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.paths import (
    OUTPUTS_ROOT,
    RFWM_RESULTS,
    SIMWAM_SRC,
    navsim_split_dirs,
)

sys.path.insert(0, SIMWAM_SRC)

from dcrm.adapters.opencene import OpenSceneSource
from dcrm.host_simwam import SimWAMHost, SimWAMHostConfig

META, SENSOR = navsim_split_dirs("mini")
LOG = os.path.join(OUTPUTS_ROOT, "autonomy_log.md")

FIXED_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Based on the past 2 seconds videos, predict and generate the next 4 seconds of "
    "realistic driving continuation, Maintain temporal consistency, stable camera "
    "perspective, natural motion flow without jitter or artifacts, clear details, and "
    "realistic physics. "
)


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def pick_frame(source: OpenSceneSource):
    for frame in source.iter_frames(max_frames=1):
        return frame
    raise RuntimeError("no frame with CAM_F0 image found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--width", type=int, default=336)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--text", action="store_true", help="load the text encoder and use the training prompt")
    ap.add_argument("--out", default=os.path.join(RFWM_RESULTS, "rollout_smoke"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    source = OpenSceneSource(META, SENSOR)
    frame = pick_frame(source)
    log(f"rollout smoke frame log={frame.log_name} token={frame.frame_id}")

    cfg = SimWAMHostConfig(
        n_samples=1,
        num_inference_steps=args.steps,
        video_size=(args.height, args.width),
        load_text_encoder=args.text,
        prompt=FIXED_PROMPT if args.text else None,
    )
    t0 = time.time()
    host = SimWAMHost(cfg).load()
    log(f"rollout smoke: model loaded in {time.time() - t0:.1f}s")
    model = host._model
    ve = model.video_expert
    log(
        "rollout smoke: video_expert "
        f"layers={len(ve.blocks)} hidden={ve.hidden_dim} heads={ve.num_heads} "
        f"attn_dim={ve.attn_head_dim}"
    )
    torch.cuda.reset_peak_memory_stats()

    tensor = host._preprocess(frame.image_path)
    proprio = torch.from_numpy(frame.ego.astype(np.float32)).to(cfg.device)

    t0 = time.time()
    with torch.no_grad():
        out = model.infer_joint(
            prompt=None,
            input_image=tensor,
            num_video_frames=args.frames,
            action_horizon=cfg.action_horizon,
            proprio=proprio,
            context=host._context,
            context_mask=host._context_mask,
            num_inference_steps=args.steps,
            seed=0,
            test_action_with_infer_action=False,
        )
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**3
    log(
        f"rollout smoke: infer_joint {args.frames}f {args.height}x{args.width} "
        f"steps={args.steps} in {dt:.2f}s peak={peak:.2f}GB"
    )
    log(f"rollout smoke: video frames={len(out['video'])} size={out['video'][0].size}")
    log(
        f"rollout smoke: action shape={tuple(out['action'].shape)} "
        f"absmax={float(out['action'].abs().max()):.3f}"
    )

    frames = [np.asarray(im, dtype=np.float32) for im in out["video"]]
    inp = (tensor[0].float().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255.0
    log(f"rollout smoke: input mean={inp.mean():.1f} std={inp.std():.1f}")
    for i, f in enumerate(frames):
        log(f"rollout smoke: frame {i} mean={f.mean():.1f} std={f.std():.1f}")
    log(f"rollout smoke: first-frame MAE vs input = {np.abs(frames[0] - inp).mean():.2f}")
    if len(frames) > 1:
        diffs = [float(np.abs(frames[i] - frames[i - 1]).mean()) for i in range(1, len(frames))]
        log(f"rollout smoke: frame-to-frame MAE = {[round(x, 2) for x in diffs]}")

    for i in (0, len(frames) // 2, len(frames) - 1):
        Image.fromarray(frames[i].astype(np.uint8)).save(
            os.path.join(args.out, f"f{i:02d}.png")
        )
    with open(os.path.join(args.out, "timing.json"), "w") as f:
        f.write(
            f'{{"frames": {args.frames}, "height": {args.height}, "width": {args.width}, '
            f'"steps": {args.steps}, "seconds": {dt:.3f}, "peak_gb": {peak:.3f}}}\n'
        )
    log(f"rollout smoke: saved frames to {args.out}")


if __name__ == "__main__":
    main()
