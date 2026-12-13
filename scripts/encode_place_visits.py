"""Encode the real clips of place visits with the frozen VAE.

Every visit of a place with at least ``--min-exposures`` visits contributes one
``{log}_{token}_s1.npz`` holding the latent clip ``[C, T, h, w]`` and a pooled
scene signature. The bank is the memory source of the schema gate: the pair
builder reads the signatures, the training and evaluation read the latents.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time

from dcrm.experiments.config import apply_defaults
from dcrm.experiments.video_memory import build_vae, encode_clips, save_npz
from dcrm.paths import RFWM_CACHE_ROOT, clip_index_path, place_index_path

INDEX = clip_index_path("mini")
PLACE = place_index_path("mini")
OUT = os.path.join(RFWM_CACHE_ROOT, "schema_bank")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def release_memory() -> None:
    """Return freed heap pages to the OS.

    Encoding hundreds of clips fragments the Python/torch allocator badly enough
    to hit the container memory cgroup, so the allocator is trimmed after every
    batch instead of waiting for process exit.
    """
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def bank_name(log_name: str, token: str, stride: int) -> str:
    return f"{log_name}_{token}_s{stride}.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mini")
    ap.add_argument("--version", choices=("v1", "v2"), default=None)
    ap.add_argument("--index", default="")
    ap.add_argument("--place-index", default="")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-exposures", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1, choices=(1, 5))
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=672)
    ap.add_argument(
        "--drop-current",
        action="store_true",
        help="store only the future latent frames; the rollout needs the full clip",
    )
    ap.add_argument("--limit", type=int, default=0, help="cap the number of encoded visits")
    ap.add_argument("--max-visits", type=int, default=0, help="cap visits per place (0 = no cap)")
    ap.add_argument("--batch-clips", type=int, default=8)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--config", default="")
    args = ap.parse_args()
    if args.config:
        apply_defaults(ap, args.config)
        args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    size = (args.height, args.width)

    index_path = args.index or clip_index_path(args.split, args.version)
    place_path = args.place_index or place_index_path(args.split, args.version)
    raw = json.load(open(index_path, "r", encoding="utf-8"))
    # Keep only the image paths: the full frame records cost several GB on the
    # trainval index and the container has a hard memory cgroup limit.
    paths_by_log = {
        log_name: [frame["path"] for frame in frames] for log_name, frames in raw.items()
    }
    positions = {
        (log_name, str(frame["token"])): k
        for log_name, frames in raw.items()
        for k, frame in enumerate(frames)
    }
    del raw
    gc.collect()
    places = json.load(open(place_path, "r", encoding="utf-8"))["places"]

    targets = []
    seen = set()
    for key, info in sorted(places.items()):
        if info["exposures"] < args.min_exposures:
            continue
        visits = info["visits"][: args.max_visits] if args.max_visits else info["visits"]
        for visit in visits:
            pair = (visit["log"], str(visit["token"]))
            if pair in seen:
                continue
            seen.add(pair)
            targets.append(pair)
    if args.limit:
        targets = targets[: args.limit]
    log(f"places={len(places)} min_exp={args.min_exposures} targets={len(targets)}")

    model = build_vae("cuda")
    log("vae ready")

    done, skipped = 0, 0
    start = time.time()
    batch_paths, batch_clips = [], []

    def flush() -> None:
        nonlocal done
        if not batch_clips:
            return
        encoded = encode_clips(model, batch_clips, size, workers=args.workers)
        for path, (latents, scene_token) in zip(batch_paths, encoded):
            if args.drop_current and latents.shape[1] > 1:
                latents = latents[:, 1:]
            save_npz(path, latents, scene_token)
        done += len(encoded)
        batch_paths.clear()
        batch_clips.clear()
        release_memory()
        log(f"{done}/{len(targets)} {time.time() - start:.1f}s")

    for log_name, token in targets:
        out_path = os.path.join(args.out, bank_name(log_name, token, args.stride))
        if os.path.exists(out_path):
            done += 1
            continue
        k = positions.get((log_name, token))
        if k is None:
            skipped += 1
            continue
        frames = paths_by_log[log_name]
        clip = [
            {"path": frames[k + j * args.stride]}
            for j in range(args.frames)
            if k + j * args.stride < len(frames)
        ]
        if len(clip) < args.frames:
            skipped += 1
            continue
        batch_paths.append(out_path)
        batch_clips.append(clip)
        if len(batch_clips) >= args.batch_clips:
            flush()
    flush()

    log(f"encoded={done} skipped={skipped} -> {args.out}")


if __name__ == "__main__":
    main()
