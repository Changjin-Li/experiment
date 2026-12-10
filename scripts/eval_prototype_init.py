"""Compare rollout initializations built from consolidated place prototypes.

The ``--vae-only`` mode compares the initializations before any denoising,
which only needs the frozen VAE. The default (full) mode seeds a SimWAM
denoising run with the same initializations, but requires the 5B DiT in memory.

Conditions
----------
cond_repeat : repeat the current frame over the horizon
proto_raw   : raw prototype clip
proto_aligned : prototype future transplanted on the current frame
proto_mismatch : another place's prototype (control for any-delta effects)

The ``--vae-only`` mode reports two noise levels from the same encodings: the
clean initialization (``t0=0``) and the noisy initialization that is actually
fed to a denoiser (``t0=--init-t0``, reported with a ``_noisy`` suffix).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

from dcrm.eval.video_metrics import cosine, rel_l2
from dcrm.experiments.pairs import pick_pairs
from dcrm.experiments.video_memory import build_model, build_vae, encode_clip
from dcrm.paths import SIMWAM_SRC, clip_index_path, place_index_path, result_path
from dcrm.rfwm.rollout.memory_init import cond_repeat, init_from_memory

sys.path.insert(0, SIMWAM_SRC)

from dcrm.host import SimWAMHost, SimWAMHostConfig
from dcrm.rollout import denoise_joint_with_memory

CONDITIONS = ("cond_repeat", "proto_raw", "proto_aligned", "proto_mismatch")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def speed_bucket(speed: float) -> int:
    return int(round(min(float(speed), 30.0) / 5.0) * 5)


def to_tensor(array: np.ndarray, device: torch.device, dtype=torch.bfloat16) -> torch.Tensor:
    """Convert a ``[C, T, H, W]`` latent clip to a batched tensor."""
    return torch.from_numpy(np.asarray(array, dtype=np.float32)).to(
        device=device, dtype=dtype
    )[None]


def as_latent_tensor(array: np.ndarray) -> torch.Tensor:
    """Keep a ``[C, T, H, W]`` latent clip on CPU as ``[1, C, T, H, W]``."""
    return torch.from_numpy(np.asarray(array, dtype=np.float32))[None]


def select_prototype(memory, query: np.ndarray, context: dict, exclude_log: str):
    """Pick the prototype whose clip start is closest to the current frame."""
    selected = memory.select(query, context=context, top_k=1, exclude_log=exclude_log)
    return selected[0][0] if selected else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", required=True)
    parser.add_argument("--split", default="mini")
    parser.add_argument("--version", choices=("v1", "v2"), default=None)
    parser.add_argument("--index", default="")
    parser.add_argument("--place-index", default="")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--t0", type=float, default=0.3, help="noise level for the denoising rollout")
    parser.add_argument("--init-t0", type=float, default=0.3, help="noise level for the VAE-only noisy init variant")
    parser.add_argument("--fast-steps", type=int, default=4)
    parser.add_argument("--slow-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vae-only", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    index_path = args.index or clip_index_path(args.split, args.version)
    place_path = args.place_index or place_index_path(args.split, args.version)
    out_path = args.out or result_path("prototype_init_eval.json", args.version)

    with open(args.store, "rb") as handle:
        payload = pickle.load(handle)
    store = payload["places"]
    store_cfg = payload.get("config", {})
    frames = args.frames or int(store_cfg.get("frames", 9))
    height = args.height or int(store_cfg.get("height", 384))
    width = args.width or int(store_cfg.get("width", 672))

    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)

    candidates = [
        pair
        for pair in pick_pairs(10**6, index_path=index_path, place_path=place_path)
        if pair["place"] in store
    ]
    if len(candidates) > args.pairs:
        step = max(len(candidates) // args.pairs, 1)
        candidates = candidates[::step][: args.pairs]
    pairs = candidates
    log(f"pairs={len(pairs)} places_in_store={len(store)} frames={frames} size={height}x{width}")

    host = None
    if args.vae_only:
        model = build_vae("cuda")
        device = next(model.parameters()).device
        context = context_mask = None
        log(f"vae device={device} cuda_available={torch.cuda.is_available()}")
    else:
        host = SimWAMHost(
            SimWAMHostConfig(n_samples=1, video_size=(height, width), load_text_encoder=False)
        ).load()
        model = host._model
        device = host.cfg.device
        context = host._context[None]
        context_mask = host._context_mask[None]
    log("model ready")

    encoded = []
    for number, pair in enumerate(pairs):
        target_frames = index[pair["target_log"]][pair["target_k"] : pair["target_k"] + frames]
        if len(target_frames) < frames:
            continue
        z_real_np, _ = encode_clip(model, target_frames, (height, width))
        cond_np = z_real_np[:, 0:1]
        command = str(tuple(int(value) for value in target_frames[0]["cmd"]))
        ego = np.asarray(target_frames[0]["ego"], dtype=np.float64)
        prototype = select_prototype(
            store[pair["place"]]["memory"],
            z_real_np[:, 0],
            context={"command": command, "speed": str(speed_bucket(float(np.linalg.norm(ego[:2]))))},
            exclude_log=pair["target_log"],
        )
        if prototype is None:
            continue
        prototype_np = np.asarray(prototype.latent, dtype=np.float32)
        if prototype_np.shape[1] != z_real_np.shape[1]:
            log(f"skip {pair['place']}: prototype {prototype_np.shape} vs target {z_real_np.shape}")
            continue
        encoded.append(
            {
                "pair": pair,
                "z_real": z_real_np,
                "cond": cond_np,
                "prototype": prototype_np,
            }
        )
        log(f"encoded {number + 1}/{len(pairs)} {pair['place']}")

    mismatched = [encoded[(n + max(len(encoded) // 2, 1)) % len(encoded)]["prototype"] for n in range(len(encoded))]

    rows = []
    for number, item in enumerate(encoded):
        pair = item["pair"]
        z_real_np = item["z_real"]
        cond_np = item["cond"]
        cond = cond_np[None]
        z_real = as_latent_tensor(z_real_np)
        frames_proto = item["prototype"].shape[1]
        variants = [("", 0.0)]
        if args.vae_only:
            if args.init_t0 > 0.0:
                variants.append(("_noisy", args.init_t0))
        else:
            variants = [("", args.t0)]

        row = {
            "place": pair["place"],
            "exposure": pair["exposure"],
            "target_log": pair["target_log"],
            "proto_log": pair["proto_log"],
        }
        inits = {}
        for suffix, init_t0 in variants:
            rng = np.random.default_rng(args.seed + number)
            repeat = cond_repeat(cond, frames=frames_proto, t0=init_t0, rng=rng)
            rng = np.random.default_rng(args.seed + number)
            raw = init_from_memory(item["prototype"], cond, t0=init_t0, layout="raw", rng=rng)
            rng = np.random.default_rng(args.seed + number)
            aligned = init_from_memory(item["prototype"], cond, t0=init_t0, layout="aligned", rng=rng)
            rng = np.random.default_rng(args.seed + number)
            mismatch = init_from_memory(mismatched[number], cond, t0=init_t0, layout="aligned", rng=rng)
            for name, initial in (
                ("cond_repeat", repeat),
                ("proto_raw", raw),
                ("proto_aligned", aligned),
                ("proto_mismatch", mismatch),
            ):
                row[f"{name}{suffix}"] = {
                    "rel_l2": rel_l2(as_latent_tensor(initial), z_real),
                    "cos": cosine(as_latent_tensor(initial), z_real),
                    "seconds": 0.0,
                }
            inits = {
                "cond_repeat": repeat,
                "proto_raw": raw,
                "proto_aligned": aligned,
                "proto_mismatch": mismatch,
            }

        if host is not None:
            z_cond = to_tensor(cond_np, device)
            for name, initial in inits.items():
                started = time.time()
                generated = denoise_joint_with_memory(
                    model,
                    z_cond,
                    num_frames=frames,
                    height=height,
                    width=width,
                    context=context,
                    context_mask=context_mask,
                    memory=None,
                    num_inference_steps=args.fast_steps,
                    seed=0,
                    action_horizon=8,
                    return_latents=True,
                    init_latents_video=to_tensor(initial, device),
                    start_sigma=args.t0,
                )["latents_video"]
                row[f"{name}_K{args.fast_steps}"] = {
                    "rel_l2": rel_l2(generated, z_real.to(generated.device)),
                    "cos": cosine(generated, z_real.to(generated.device)),
                    "seconds": time.time() - started,
                }
            for steps in (args.fast_steps, args.slow_steps):
                started = time.time()
                generated = denoise_joint_with_memory(
                    model,
                    z_cond,
                    num_frames=frames,
                    height=height,
                    width=width,
                    context=context,
                    context_mask=context_mask,
                    memory=None,
                    num_inference_steps=steps,
                    seed=0,
                    action_horizon=8,
                    return_latents=True,
                )["latents_video"]
                row[f"noise_K{steps}"] = {
                    "rel_l2": rel_l2(generated, z_real.to(generated.device)),
                    "cos": cosine(generated, z_real.to(generated.device)),
                    "seconds": time.time() - started,
                }

        rows.append(row)
        log(
            f"{number + 1}/{len(encoded)} {pair['place']} "
            + " ".join(f"{k}={v['rel_l2']:.3f}" for k, v in row.items() if isinstance(v, dict))
        )

    names = list(CONDITIONS)
    if args.vae_only and args.init_t0 > 0.0:
        names += [f"{name}_noisy" for name in CONDITIONS]
    if host is not None:
        names += [f"{name}_K{args.fast_steps}" for name in CONDITIONS]
        names += [f"noise_K{args.fast_steps}", f"noise_K{args.slow_steps}"]
    aggregate = {}
    for name in names:
        values = [row[name] for row in rows if name in row]
        if not values:
            continue
        aggregate[name] = {
            "n": len(values),
            "rel_l2_mean": round(float(np.mean([v["rel_l2"] for v in values])), 4),
            "cos_mean": round(float(np.mean([v["cos"] for v in values])), 4),
            "seconds_mean": round(float(np.mean([v["seconds"] for v in values])), 3),
        }

    summary = {
        "config": {**vars(args), "frames": frames, "height": height, "width": width},
        "n_pairs": len(rows),
        "aggregate": aggregate,
        "per_pair": rows,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps(aggregate, indent=1), flush=True)
    log(f"-> {out_path}")


if __name__ == "__main__":
    main()
