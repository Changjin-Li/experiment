"""Compare rollout initializations from consolidated place prototypes.

Conditions
----------
cond_repeat_K4 : repeat the current frame over the horizon
proto_raw_K4   : raw prototype clip, 4 steps
proto_aligned_K4 : prototype future transplanted on the current frame, 4 steps
noise_K4       : pure noise, 4 steps
proto_raw_K20 / proto_aligned_K20 : same initializations with 20 steps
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
from dcrm.experiments.video_memory import build_model, encode_clip
from dcrm.paths import SIMWAM_SRC, clip_index_path, place_index_path, result_path
from dcrm.rfwm.rollout.memory_init import cond_repeat, init_from_memory

sys.path.insert(0, SIMWAM_SRC)

from dcrm.host import SimWAMHost, SimWAMHostConfig
from dcrm.rollout import denoise_joint_with_memory


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def speed_bucket(speed: float) -> int:
    return int(round(min(float(speed), 30.0) / 5.0) * 5)


def to_tensor(array: np.ndarray, device: torch.device, dtype=torch.bfloat16) -> torch.Tensor:
    return torch.from_numpy(np.asarray(array, dtype=np.float32)).to(
        device=device, dtype=dtype
    )[None]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", required=True)
    parser.add_argument("--split", default="mini")
    parser.add_argument("--version", choices=("v1", "v2"), default=None)
    parser.add_argument("--index", default="")
    parser.add_argument("--place-index", default="")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--t0", type=float, default=0.3)
    parser.add_argument("--fast-steps", type=int, default=4)
    parser.add_argument("--slow-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    index_path = args.index or clip_index_path(args.split, args.version)
    place_path = args.place_index or place_index_path(args.split, args.version)
    out_path = args.out or result_path("prototype_init_eval.json", args.version)

    with open(args.store, "rb") as handle:
        store = pickle.load(handle)["places"]
    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)

    pairs = [
        pair
        for pair in pick_pairs(args.pairs, index_path=index_path, place_path=place_path)
        if pair["place"] in store
    ]
    log(f"pairs={len(pairs)} places_in_store={len(store)}")

    host = SimWAMHost(
        SimWAMHostConfig(n_samples=1, video_size=(args.height, args.width), load_text_encoder=False)
    ).load()
    model = host._model
    device = host.cfg.device
    context = host._context[None]
    context_mask = host._context_mask[None]
    log("model ready")

    rows = []
    for number, pair in enumerate(pairs):
        target_frames = index[pair["target_log"]][pair["target_k"] : pair["target_k"] + args.frames]
        if len(target_frames) < args.frames:
            continue
        z_real_np, _ = encode_clip(model, target_frames, (args.height, args.width))
        cond = host._preprocess(target_frames[0]["path"])
        z_cond = model._encode_input_image_latents_tensor(cond).to(dtype=torch.bfloat16)
        cond_np = z_cond.detach().cpu().numpy()

        entry = store[pair["place"]]
        memory = entry["memory"]
        command = str(tuple(int(v) for v in target_frames[0]["cmd"]))
        ego = np.asarray(target_frames[0]["ego"], dtype=np.float64)
        query = cond_np.reshape(-1)
        selected = memory.select(
            query,
            context={"command": command, "speed": str(speed_bucket(float(np.linalg.norm(ego[:2]))))},
            top_k=1,
            exclude_log=pair["target_log"],
        )
        if not selected:
            continue
        prototype = selected[0][0].latent

        rng = np.random.default_rng(args.seed + number)
        z_aligned = to_tensor(
            init_from_memory(prototype, cond_np, t0=args.t0, layout="aligned", rng=rng), device
        )
        rng = np.random.default_rng(args.seed + number)
        z_raw = to_tensor(
            init_from_memory(prototype, cond_np, t0=args.t0, layout="raw", rng=rng), device
        )
        z_repeat = to_tensor(
            cond_repeat(cond_np, frames=prototype.shape[1], t0=args.t0, rng=rng), device
        )

        def run(init_latents, steps):
            started = time.time()
            out = denoise_joint_with_memory(
                model,
                z_cond,
                num_frames=args.frames,
                height=args.height,
                width=args.width,
                context=context,
                context_mask=context_mask,
                memory=None,
                num_inference_steps=steps,
                seed=0,
                action_horizon=8,
                return_latents=True,
                init_latents_video=init_latents,
                start_sigma=args.t0,
            )
            return out["latents_video"], time.time() - started

        z_real = to_tensor(z_real_np, device)
        row = {
            "place": pair["place"],
            "exposure": pair["exposure"],
            "target_log": pair["target_log"],
            "proto_log": pair["proto_log"],
        }
        for name, initial, steps in (
            ("cond_repeat_K4", z_repeat, args.fast_steps),
            ("proto_raw_K4", z_raw, args.fast_steps),
            ("proto_aligned_K4", z_aligned, args.fast_steps),
            ("proto_raw_K20", z_raw, args.slow_steps),
            ("proto_aligned_K20", z_aligned, args.slow_steps),
        ):
            generated, seconds = run(initial, steps)
            row[name] = {
                "rel_l2": rel_l2(generated, z_real),
                "cos": cosine(generated, z_real),
                "seconds": seconds,
            }
        for steps in (args.fast_steps, args.slow_steps):
            started = time.time()
            out = denoise_joint_with_memory(
                model,
                z_cond,
                num_frames=args.frames,
                height=args.height,
                width=args.width,
                context=context,
                context_mask=context_mask,
                memory=None,
                num_inference_steps=steps,
                seed=0,
                action_horizon=8,
                return_latents=True,
            )
            row[f"noise_K{steps}"] = {
                "rel_l2": rel_l2(out["latents_video"], z_real),
                "cos": cosine(out["latents_video"], z_real),
                "seconds": time.time() - started,
            }

        rows.append(row)
        log(
            f"{number + 1}/{len(pairs)} {pair['place']} "
            + " ".join(f"{k}={v['rel_l2']:.3f}" for k, v in row.items() if isinstance(v, dict))
        )

    names = [
        "cond_repeat_K4",
        "proto_raw_K4",
        "proto_aligned_K4",
        "noise_K4",
        "proto_raw_K20",
        "proto_aligned_K20",
        "noise_K20",
    ]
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

    payload = {
        "config": vars(args),
        "n_pairs": len(rows),
        "aggregate": aggregate,
        "per_pair": rows,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
    print(json.dumps(aggregate, indent=1), flush=True)
    log(f"-> {out_path}")


if __name__ == "__main__":
    main()
