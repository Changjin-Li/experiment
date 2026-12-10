"""Fast-path sweep on mini place pairs.

Sweeps prototype start sigma / denoising steps and random-init steps, and adds
decoded-frame PSNR so the latent ranking can be checked against a pixel metric.
Reuses the pair selection and metrics from ``eval_fast_slow``.
"""

from __future__ import annotations

import argparse
import json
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
    QUAL_DIR,
    SIMWAM_SRC,
    clip_index_path,
    result_path,
)

sys.path.insert(0, SIMWAM_SRC)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts"))
sys.path.insert(0, os.path.join(OUTPUTS_ROOT, "rfwm"))

from dcrm.host_simwam import SimWAMHost, SimWAMHostConfig
from dcrm.rollout_joint import denoise_joint_with_memory
from build_video_memory import encode_clip
from eval_fast_slow import cosine, pick_pairs, rel_l2

INDEX = clip_index_path("mini")
OUT = result_path("fast_sweep.json")
QUAL = QUAL_DIR

# name, kind, steps, t0
CONDITIONS = [
    ("proto_0", "raw", 0, None),
    ("proto_K2_t0.3", "proto", 2, 0.3),
    ("proto_K4_t0.3", "proto", 4, 0.3),
    ("proto_K8_t0.3", "proto", 8, 0.3),
    ("proto_K4_t0.5", "proto", 4, 0.5),
    ("rand_K2", "rand", 2, None),
    ("rand_K4", "rand", 4, None),
    ("rand_K8", "rand", 8, None),
    ("rand_K20", "rand", 20, None),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float(10.0 * np.log10(255.0 ** 2 / max(mse, 1e-8)))


def load_real_frames(paths, size):
    frames = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
        frames.append(np.asarray(im, dtype=np.uint8))
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=672)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(QUAL, exist_ok=True)
    size = (args.height, args.width)

    index = json.load(open(INDEX))
    pairs = pick_pairs(args.pairs)
    log(f"pairs={len(pairs)}")

    host = SimWAMHost(SimWAMHostConfig(n_samples=1, video_size=size, load_text_encoder=False)).load()
    model = host._model
    device = host.cfg.device
    context = host._context[None]
    context_mask = host._context_mask[None]
    log("model ready")

    encoded = []
    for pair in pairs:
        pf = index[pair["proto_log"]][pair["proto_k"] : pair["proto_k"] + args.frames]
        tf = index[pair["target_log"]][pair["target_k"] : pair["target_k"] + args.frames]
        zp, _ = encode_clip(model, pf, size)
        zr, _ = encode_clip(model, tf, size)
        encoded.append(
            (
                torch.from_numpy(zp).to(device=device, dtype=torch.bfloat16)[None],
                torch.from_numpy(zr).to(device=device, dtype=torch.bfloat16)[None],
                tf,
            )
        )
    log("clips encoded")

    results = []
    for n, (pair, (z_proto, z_real, tf)) in enumerate(zip(pairs, encoded)):
        cond = host._preprocess(tf[0]["path"])
        z_cond = model._encode_input_image_latents_tensor(cond).to(dtype=torch.bfloat16)
        g = torch.Generator(device="cpu").manual_seed(2000 + n)
        noise = torch.randn(z_proto.shape, generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        real_frames = load_real_frames([f["path"] for f in tf], size)

        row = {"place": pair["place"], "exposure": pair["exposure"], "conditions": {}}
        for name, kind, steps, t0 in CONDITIONS:
            t_start = time.time()
            if kind == "raw":
                z_gen = z_proto
            else:
                kwargs = {}
                if kind == "proto":
                    z_init = (1.0 - t0) * z_proto + t0 * noise
                    z_init[:, :, 0:1] = z_cond
                    kwargs = {"init_latents_video": z_init, "start_sigma": t0}
                out = denoise_joint_with_memory(
                    model, z_cond, num_frames=args.frames, height=args.height, width=args.width,
                    context=context, context_mask=context_mask, memory=None,
                    num_inference_steps=steps, seed=0, action_horizon=8,
                    return_latents=True, **kwargs,
                )
                z_gen = out["latents_video"]
            sec = time.time() - t_start

            frames = model._decode_latents(z_gen)
            gen_last = np.asarray(frames[-1], dtype=np.uint8)
            row["conditions"][name] = {
                "rel_l2": round(rel_l2(z_gen, z_real), 4),
                "cos": round(cosine(z_gen, z_real), 4),
                "psnr_last": round(psnr(gen_last, real_frames[-1]), 2),
                "seconds": round(sec, 3),
            }
            if name in ("proto_K4_t0.3", "rand_K20") and n < 3:
                Image.fromarray(gen_last).save(os.path.join(QUAL, f"{pair['place']}_{name}.png"))
        row["first_frame_maxdiff"] = float((z_gen[:, :, 0:1] - z_cond).abs().max())
        results.append(row)
        log(f"{n + 1}/{len(pairs)} " + " ".join(
            f"{k}={v['rel_l2']:.3f}/{v['psnr_last']:.1f}dB" for k, v in row["conditions"].items()
        ))

    agg = {}
    for name, *_ in CONDITIONS:
        vals = [r["conditions"][name] for r in results]
        agg[name] = {
            "rel_l2_mean": round(float(np.mean([v["rel_l2"] for v in vals])), 4),
            "cos_mean": round(float(np.mean([v["cos"] for v in vals])), 4),
            "psnr_last_mean": round(float(np.mean([v["psnr_last"] for v in vals])), 2),
            "seconds_mean": round(float(np.mean([v["seconds"] for v in vals])), 3),
        }
    summary = {"n_pairs": len(results), "resolution": list(size), "aggregate": agg, "per_pair": results}
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    log("AGG " + json.dumps(agg))
    log(f"-> {args.out}")


if __name__ == "__main__":
    main()
