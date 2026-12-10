"""E2-lite: is a prototype-initialized fast rollout closer to the real future?

For cross-log repeat visits of the same place, use visit A's future VAE latent as
the prototype, visit B as the target.  Compare the latent error against B's real
4 s future for:

  proto_0     : raw prototype, no denoising
  proto_K4    : 4 denoising steps from the prototype at t0=0.3
  rand_K4     : 4 steps from pure noise
  rand_K20    : 20 steps from pure noise (slow reference)

If proto_K4 clearly beats rand_K4 and approaches rand_K20, the fast path is
viable at a fraction of the steps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.paths import (
    SIMWAM_SRC,
    clip_index_path,
    place_index_path,
    result_path,
)

sys.path.insert(0, SIMWAM_SRC)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts"))

from dcrm.host_simwam import SimWAMHost, SimWAMHostConfig
from dcrm.rollout_joint import denoise_joint_with_memory
from build_video_memory import encode_clip

INDEX = clip_index_path("mini")
PLACE = place_index_path("mini")
OUT = result_path("fast_slow_eval.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pick_pairs(limit: int, min_exp: int = 2, max_exp: int = 10**9,
               index_path: str = INDEX, place_path: str = PLACE) -> list[dict]:
    place_data = json.load(open(place_path))["places"]
    index = json.load(open(index_path))
    pos = {(log, str(fr["token"])): k for log, frames in index.items() for k, fr in enumerate(frames)}
    cands = []
    for key, info in place_data.items():
        e = info["exposures"]
        if e < min_exp or e > max_exp:
            continue
        visits = []
        for v in info["visits"]:
            k = pos.get((v["log"], str(v["token"])))
            if k is None or k + 8 >= len(index[v["log"]]):
                continue
            visits.append((v["log"], k))
        if len(visits) < 2:
            continue
        pairs_here = []
        for a in range(len(visits)):
            for b in range(a + 1, len(visits)):
                if visits[a][0] != visits[b][0]:
                    pairs_here.append((visits[a], visits[b]))
            if len(pairs_here) >= 2:
                break
        for (la, ka), (lb, kb) in pairs_here[:2]:
            cands.append(
                {
                    "place": key,
                    "exposure": e,
                    "proto_log": la,
                    "proto_k": ka,
                    "proto_token": str(index[la][ka]["token"]),
                    "target_log": lb,
                    "target_k": kb,
                    "target_token": str(index[lb][kb]["token"]),
                }
            )
    cands.sort(key=lambda c: (c["exposure"], c["place"]))
    if not cands:
        return []
    step = max(len(cands) // limit, 1)
    return cands[::step][:limit]


def rel_l2(gen: torch.Tensor, real: torch.Tensor) -> float:
    g = gen[:, :, 1:].float()
    r = real[:, :, 1:].float()
    return float(torch.linalg.vector_norm(g - r) / torch.linalg.vector_norm(r))


def cosine(gen: torch.Tensor, real: torch.Tensor) -> float:
    g = gen[:, :, 1:].float().flatten()
    r = real[:, :, 1:].float().flatten()
    return float(torch.dot(g, r) / (torch.linalg.vector_norm(g) * torch.linalg.vector_norm(r)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--min-exposure", type=int, default=2)
    ap.add_argument("--max-exposure", type=int, default=10**9)
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--place-index", default=PLACE)
    ap.add_argument("--proto-mode", default="single", choices=("single", "mean"))
    ap.add_argument("--max-proto-visits", type=int, default=5)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=672)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--t0", type=float, default=0.3)
    ap.add_argument("--fast-steps", type=int, default=4)
    ap.add_argument("--slow-steps", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    index = json.load(open(args.index))
    pairs = pick_pairs(args.pairs, args.min_exposure, args.max_exposure, args.index, args.place_index)
    log(f"pairs={len(pairs)}")

    host = SimWAMHost(
        SimWAMHostConfig(n_samples=1, video_size=(args.height, args.width), load_text_encoder=False)
    ).load()
    model = host._model
    device = host.cfg.device
    context = host._context[None]
    context_mask = host._context_mask[None]
    log("model ready")

    results = []
    encoded = []
    places = json.load(open(args.place_index))["places"]
    pos = {}
    for log_name, frames in index.items():
        for k, fr in enumerate(frames):
            pos[(log_name, str(fr["token"]))] = k

    def encode_place_visits(place_key, exclude, limit):
        vecs = []
        for v in places[place_key]["visits"]:
            if (v["log"], str(v["token"])) == exclude:
                continue
            k = pos.get((v["log"], str(v["token"])))
            if k is None:
                continue
            clip = index[v["log"]][k : k + args.frames]
            if len(clip) < args.frames:
                continue
            zv, _ = encode_clip(model, clip, (args.height, args.width))
            vecs.append(np.asarray(zv, dtype=np.float32))
            if len(vecs) >= limit:
                break
        return vecs

    for pair in pairs:
        tf = index[pair["target_log"]][pair["target_k"] : pair["target_k"] + args.frames]
        if len(tf) < args.frames:
            encoded.append(None)
            continue
        z_real_np, _ = encode_clip(model, tf, (args.height, args.width))
        n_proto = 1
        if args.proto_mode == "mean":
            vecs = encode_place_visits(
                pair["place"], (pair["target_log"], pair["target_token"]), args.max_proto_visits
            )
            n_proto = len(vecs)
            if vecs:
                z_proto_np = np.mean(np.stack(vecs, axis=0), axis=0)
            else:
                pf = index[pair["proto_log"]][pair["proto_k"] : pair["proto_k"] + args.frames]
                z_proto_np, _ = encode_clip(model, pf, (args.height, args.width))
        else:
            pf = index[pair["proto_log"]][pair["proto_k"] : pair["proto_k"] + args.frames]
            z_proto_np, _ = encode_clip(model, pf, (args.height, args.width))
        encoded.append(
            (
                torch.from_numpy(np.asarray(z_proto_np, dtype=np.float32)).to(
                    device=device, dtype=torch.bfloat16
                )[None],
                torch.from_numpy(np.asarray(z_real_np, dtype=np.float32)).to(
                    device=device, dtype=torch.bfloat16
                )[None],
                n_proto,
            )
        )
    log("clips encoded")

    for n, pair in enumerate(pairs):
        if encoded[n] is None:
            continue
        z_proto, z_real, n_proto = encoded[n]
        wrong_idx = (n + max(len(encoded) // 2, 1)) % len(encoded)
        for _ in range(len(encoded)):
            if encoded[wrong_idx] is not None:
                break
            wrong_idx = (wrong_idx + 1) % len(encoded)
        z_wrong = encoded[wrong_idx][0] if encoded[wrong_idx] is not None else z_proto

        tf = index[pair["target_log"]][pair["target_k"] : pair["target_k"] + args.frames]
        cond = host._preprocess(tf[0]["path"])
        z_cond = model._encode_input_image_latents_tensor(cond)
        z_cond = z_cond.to(dtype=torch.bfloat16)

        g = torch.Generator(device="cpu").manual_seed(1000 + n)
        noise = torch.randn(z_proto.shape, generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        z_init = (1.0 - args.t0) * z_proto + args.t0 * noise
        z_init[:, :, 0:1] = z_cond
        z_init_wrong = (1.0 - args.t0) * z_wrong + args.t0 * noise
        z_init_wrong[:, :, 0:1] = z_cond

        runs = {}
        t0 = time.time()
        out = denoise_joint_with_memory(
            model, z_cond, num_frames=args.frames, height=args.height, width=args.width,
            context=context, context_mask=context_mask, memory=None,
            num_inference_steps=args.fast_steps, seed=0, action_horizon=8,
            return_latents=True, init_latents_video=z_init, start_sigma=args.t0,
        )
        runs["proto_fast"] = (out["latents_video"], time.time() - t0)

        t0 = time.time()
        out = denoise_joint_with_memory(
            model, z_cond, num_frames=args.frames, height=args.height, width=args.width,
            context=context, context_mask=context_mask, memory=None,
            num_inference_steps=args.fast_steps, seed=0, action_horizon=8,
            return_latents=True, init_latents_video=z_init_wrong, start_sigma=args.t0,
        )
        runs["wrong_proto_fast"] = (out["latents_video"], time.time() - t0)

        t0 = time.time()
        out = denoise_joint_with_memory(
            model, z_cond, num_frames=args.frames, height=args.height, width=args.width,
            context=context, context_mask=context_mask, memory=None,
            num_inference_steps=args.fast_steps, seed=0, action_horizon=8, return_latents=True,
        )
        runs["rand_fast"] = (out["latents_video"], time.time() - t0)

        t0 = time.time()
        out = denoise_joint_with_memory(
            model, z_cond, num_frames=args.frames, height=args.height, width=args.width,
            context=context, context_mask=context_mask, memory=None,
            num_inference_steps=args.slow_steps, seed=0, action_horizon=8, return_latents=True,
        )
        runs["rand_slow"] = (out["latents_video"], time.time() - t0)

        row = {
            "place": pair["place"],
            "exposure": pair["exposure"],
            "n_proto_visits": int(n_proto),
            "proto_log": pair["proto_log"],
            "target_log": pair["target_log"],
        }
        row["proto_0"] = {"rel_l2": rel_l2(z_proto, z_real), "cos": cosine(z_proto, z_real), "seconds": 0.0}
        for name, (z_gen, sec) in runs.items():
            row[name] = {"rel_l2": rel_l2(z_gen, z_real), "cos": cosine(z_gen, z_real), "seconds": sec}
        row["first_frame_maxdiff"] = float((runs["proto_fast"][0][:, :, 0:1] - z_cond).abs().max())
        results.append(row)
        log(f"{n + 1}/{len(pairs)} {pair['place']} " + " ".join(
            f"{k}={v['rel_l2']:.3f}" for k, v in row.items() if isinstance(v, dict)
        ))

    agg = {}
    for name in ("proto_0", "proto_fast", "wrong_proto_fast", "rand_fast", "rand_slow"):
        vals = [r[name] for r in results]
        agg[name] = {
            "rel_l2_mean": round(float(np.mean([v["rel_l2"] for v in vals])), 4),
            "rel_l2_median": round(float(np.median([v["rel_l2"] for v in vals])), 4),
            "cos_mean": round(float(np.mean([v["cos"] for v in vals])), 4),
            "seconds_mean": round(float(np.mean([v["seconds"] for v in vals])), 3),
        }
    by_exp = {}
    for r in results:
        by_exp.setdefault(str(r["exposure"]), []).append(r)
    agg["by_exposure"] = {
        e: {
            "n_pairs": len(rs),
            **{
                k: round(float(np.mean([r[k]["rel_l2"] for r in rs])), 4)
                for k in ("proto_0", "proto_fast", "wrong_proto_fast", "rand_fast", "rand_slow")
            },
        }
        for e, rs in sorted(by_exp.items(), key=lambda kv: int(kv[0]))
    }
    summary = {
        "n_pairs": len(results),
        "resolution": [args.height, args.width],
        "frames": args.frames,
        "t0": args.t0,
        "fast_steps": args.fast_steps,
        "slow_steps": args.slow_steps,
        "aggregate": agg,
        "per_pair": results,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    log("AGG " + json.dumps(agg))
    log(f"-> {args.out}")


if __name__ == "__main__":
    main()
