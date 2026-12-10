"""P0: encode the real future of each place visit with the frozen VAE.

``eval_place_unit`` compares future latents of repeated visits to the same
place against futures from different places.  Visits come from
``place_index.json``; the encoded clips use consecutive 2 Hz records
(stride 1 = 4 s horizon).  Latents are stored flat as
``{log}_{token}_s1.npz`` so the evaluator can find them directly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_SCRIPTS_DIR = os.path.join(_PROJECT_ROOT, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from dcrm.paths import PLACE_LATENTS_DIR, clip_index_path, place_index_path
from dcrm.experiments.video_memory import build_model, encode_clip, save_npz

INDEX = clip_index_path("mini")
PLACE = place_index_path("mini")
OUT = PLACE_LATENTS_DIR


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--place-index", default=PLACE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-exposures", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1, choices=(1, 5))
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=672)
    ap.add_argument("--keep-current", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-visits", type=int, default=0, help="cap visits per place (0 = no cap)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    size = (args.height, args.width)

    index = json.load(open(args.index))
    positions = {}
    for log_name, frames in index.items():
        for k, fr in enumerate(frames):
            positions[(log_name, str(fr["token"]))] = k

    places = json.load(open(args.place_index))["places"]
    targets, seen = [], set()
    for key, info in places.items():
        if info["exposures"] < args.min_exposures:
            continue
        visits = info["visits"][: args.max_visits] if args.max_visits else info["visits"]
        for v in visits:
            pair = (v["log"], str(v["token"]))
            if pair in seen:
                continue
            seen.add(pair)
            targets.append(pair)
    if args.limit:
        targets = targets[: args.limit]
    log(f"places={len(places)} min_exp={args.min_exposures} targets={len(targets)}")

    model = build_model("cuda")
    log("vae ready")

    done, skipped = 0, 0
    start = time.time()
    for log_name, token in targets:
        out_path = os.path.join(args.out, f"{log_name}_{token}_s{args.stride}.npz")
        if os.path.exists(out_path):
            done += 1
            continue
        k = positions.get((log_name, token))
        if k is None:
            skipped += 1
            continue
        frames = index[log_name]
        clip = [frames[k + j * args.stride] for j in range(9) if k + j * args.stride < len(frames)]
        if len(clip) < 9:
            skipped += 1
            continue
        latents, scene_token = encode_clip(model, clip, size)
        if not args.keep_current and latents.shape[1] > 1:
            latents = latents[:, 1:]
        save_npz(out_path, latents.astype(np.float16), scene_token)
        done += 1
        if done % 20 == 0:
            log(f"{done}/{len(targets)} {time.time() - start:.1f}s")

    log(f"encoded={done} skipped={skipped} -> {args.out}")


if __name__ == "__main__":
    main()
