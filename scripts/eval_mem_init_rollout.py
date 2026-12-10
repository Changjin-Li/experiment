"""Memory-initialized rollout vs the SimWAM baseline (text-conditioned).

Only the rollout path is evaluated here: a consolidated place prototype
warm-starts a few-step denoising run.  Baselines are the same model rolled out
from Gaussian noise at 4 steps (speed-matched) and 20 steps (quality reference).

Metrics: future-latent rel-L2 / cosine, decoded last-frame PSNR, and latency,
stratified by place exposure.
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
    SIMWAM_SRC,
    clip_index_path,
    place_index_path,
    result_path,
)

sys.path.insert(0, SIMWAM_SRC)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts"))
sys.path.insert(0, os.path.join(OUTPUTS_ROOT, "rfwm"))

from dcrm.host_simwam import SimWAMHost, SimWAMHostConfig
from dcrm.rollout_joint import denoise_joint_with_memory
from build_video_memory import encode_clip
from eval_fast_slow import cosine, pick_pairs, rel_l2

INDEX = clip_index_path("trainval")
PLACE = place_index_path("trainval")
OUT = result_path("mem_init_rollout.json")

FIXED_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Based on the past 2 seconds videos, predict and generate the next 4 seconds of "
    "realistic driving continuation, Maintain temporal consistency, stable camera "
    "perspective, natural motion flow without jitter or artifacts, clear details, and "
    "realistic physics. "
)

CONDITIONS = [
    ("proto_raw", "raw", 0, None),
    ("mem_K2_t0.5", "mem", 2, 0.5),
    ("mem_K4_t0.5", "mem", 4, 0.5),
    ("mem_K8_t0.5", "mem", 8, 0.5),
    ("rand_K4", "rand", 4, None),
    ("rand_K20", "rand", 20, None),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float(10.0 * np.log10(255.0 ** 2 / max(mse, 1e-8)))


def load_real_frame(path: str, size) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=24)
    ap.add_argument("--min-exposure", type=int, default=2)
    ap.add_argument("--max-exposure", type=int, default=10**9)
    ap.add_argument("--max-proto-visits", type=int, default=5)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=672)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--place-index", default=PLACE)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    size = (args.height, args.width)

    index = json.load(open(args.index))
    places = json.load(open(args.place_index))["places"]
    pairs = pick_pairs(args.pairs, args.min_exposure, args.max_exposure, args.index, args.place_index)
    log(f"pairs={len(pairs)}")

    host = SimWAMHost(
        SimWAMHostConfig(
            n_samples=1,
            num_inference_steps=20,
            video_size=size,
            load_text_encoder=True,
            prompt=FIXED_PROMPT,
        )
    ).load()
    model = host._model
    device = host.cfg.device
    context = host._context[None]
    context_mask = host._context_mask[None]
    log("model ready (text)")

    pos = {(lg, str(fr["token"])): k for lg, frames in index.items() for k, fr in enumerate(frames)}

    encoded = []
    for pair in pairs:
        tf = index[pair["target_log"]][pair["target_k"] : pair["target_k"] + args.frames]
        if len(tf) < args.frames:
            encoded.append(None)
            continue
        target_visit = next(
            (v for v in places[pair["place"]]["visits"] if str(v["token"]) == pair["target_token"]),
            None,
        )
        t_ref = float(target_visit["entry_time"]) if target_visit else 0.0
        visits = sorted(
            [
                v
                for v in places[pair["place"]]["visits"]
                if (v["log"], str(v["token"])) != (pair["target_log"], pair["target_token"])
            ],
            key=lambda v: abs(float(v["entry_time"]) - t_ref),
        )[: args.max_proto_visits]
        vecs = []
        for v in visits:
            k = pos.get((v["log"], str(v["token"])))
            if k is None:
                continue
            clip = index[v["log"]][k : k + args.frames]
            if len(clip) < args.frames:
                continue
            zv, _ = encode_clip(model, clip, size)
            vecs.append(np.asarray(zv, dtype=np.float32))
            if len(vecs) >= args.max_proto_visits:
                break
        if not vecs:
            encoded.append(None)
            continue
        z_proto = np.mean(np.stack(vecs, axis=0), axis=0)
        z_real, _ = encode_clip(model, tf, size)
        encoded.append(
            (
                torch.from_numpy(z_proto).to(device=device, dtype=torch.bfloat16)[None],
                torch.from_numpy(np.asarray(z_real, dtype=np.float32)).to(device=device, dtype=torch.bfloat16)[None],
                tf,
                len(vecs),
            )
        )
    log("clips encoded")

    results = []
    for n, (pair, item) in enumerate(zip(pairs, encoded)):
        if item is None:
            continue
        z_proto, z_real, tf, n_proto = item
        cond_img = host._preprocess(tf[0]["path"])
        z_cond = model._encode_input_image_latents_tensor(cond_img).to(dtype=torch.bfloat16)
        g = torch.Generator(device="cpu").manual_seed(3000 + n)
        noise = torch.randn(z_proto.shape, generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        real_last = load_real_frame(tf[-1]["path"], size)

        row = {"place": pair["place"], "exposure": pair["exposure"], "n_proto": int(n_proto), "conditions": {}}
        for name, kind, steps, t0 in CONDITIONS:
            t_start = time.time()
            if kind == "raw":
                z_gen = z_proto
            else:
                kwargs = {}
                if kind == "mem":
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
            row["conditions"][name] = {
                "rel_l2": round(rel_l2(z_gen, z_real), 4),
                "cos": round(cosine(z_gen, z_real), 4),
                "psnr_last": round(psnr(np.asarray(frames[-1], dtype=np.uint8), real_last), 2),
                "seconds": round(sec, 3),
            }
        results.append(row)
        log(f"{n + 1}/{len(pairs)} exp={pair['exposure']} " + " ".join(
            f"{k}={v['rel_l2']:.3f}/{v['psnr_last']:.1f}dB" for k, v in row["conditions"].items()
        ))

    def aggregate(rows):
        out = {}
        for name, *_ in CONDITIONS:
            vals = [r["conditions"][name] for r in rows]
            out[name] = {
                "rel_l2": round(float(np.mean([v["rel_l2"] for v in vals])), 4),
                "cos": round(float(np.mean([v["cos"] for v in vals])), 4),
                "psnr_last": round(float(np.mean([v["psnr_last"] for v in vals])), 2),
                "seconds": round(float(np.mean([v["seconds"] for v in vals])), 3),
            }
        return out

    by_exp = {}
    for b in ("2", "3", "4", "5+"):
        sel = [r for r in results if (r["exposure"] >= 5 if b == "5+" else r["exposure"] == int(b))]
        if sel:
            by_exp[b] = {"n": len(sel), **aggregate(sel)}

    summary = {
        "n_pairs": len(results),
        "resolution": list(size),
        "prompt": FIXED_PROMPT.strip(),
        "overall": aggregate(results),
        "by_exposure": by_exp,
        "per_pair": results,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    log("AGG " + json.dumps(summary["overall"]))
    log(f"-> {args.out}")


if __name__ == "__main__":
    main()
