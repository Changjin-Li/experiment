"""Encode the remembered clips needed by the full navtest video evaluation.

The video-side memory gate consumes the 9-frame future clip of the remembered
visit.  ``action_pairs_eval_navtest.json`` resolves that visit for every navtest
scene that has one (3,962 unique trainval visits); this script encodes those
clips once with the frozen VAE into the same ``*_s1.npz`` format as
``scripts/encode_place_visits.py`` (``latents`` [C, T, h, w] float16 and the
pooled ``scene_token`` signature).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time

import numpy as np
import torch

from dcrm.experiments.video_memory import build_vae, encode_clips, save_npz
from dcrm.paths import RFWM_CACHE_ROOT, RFWM_DATA, clip_index_path


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pairs", default=os.path.join(RFWM_DATA, "action_pairs_eval_navtest.json")
    )
    parser.add_argument("--index", default=clip_index_path("trainval"))
    parser.add_argument(
        "--out", default=os.path.join(RFWM_CACHE_ROOT, "schema_bank_navtest_mem")
    )
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--batch-clips", type=int, default=16)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    # PyTorch parallelises CPU ops over every visible core; inside a cgroup that
    # makes a small stack of 9 frame tensors take seconds instead of milliseconds.
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)

    with open(args.pairs, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    keys = sorted(
        {
            (record["memory"]["log"], str(record["memory"]["token"]))
            for record in payload["records"]
        }
    )
    log(f"records={len(payload['records'])} unique memory visits={len(keys)}")

    with open(args.index, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    wanted = collections.defaultdict(set)
    for log_name, token in keys:
        wanted[log_name].add(token)
    positions = {}
    for log_name, tokens in wanted.items():
        for k, frame in enumerate(raw.get(log_name, [])):
            token = str(frame["token"])
            if token in tokens:
                positions[(log_name, token)] = k
    log(f"index logs={len(raw)} resolved={len(positions)}/{len(keys)}")

    todo = []
    skipped = {"missing": 0, "short": 0, "done": 0}
    for key in keys:
        log_name, token = key
        if key not in positions:
            skipped["missing"] += 1
            continue
        frames = raw[log_name]
        k = positions[key]
        if k + args.frames > len(frames):
            skipped["short"] += 1
            continue
        out_path = os.path.join(args.out, f"{log_name}_{token}_s1.npz")
        if os.path.exists(out_path):
            skipped["done"] += 1
            continue
        paths = [frames[k + j]["path"] for j in range(args.frames)]
        todo.append((out_path, paths))
    if args.limit:
        todo = todo[: args.limit]
    log(f"todo={len(todo)} skipped={skipped}")

    if todo:
        vae = build_vae("cuda")
        started = time.time()
        size = (args.height, args.width)
        done = 0
        for offset in range(0, len(todo), args.batch_clips):
            batch = todo[offset : offset + args.batch_clips]
            clips = [[{"path": path} for path in paths] for _, paths in batch]
            encoded = encode_clips(vae, clips, size, workers=args.workers)
            for (out_path, _), (latents, scene_token) in zip(batch, encoded):
                save_npz(
                    out_path,
                    np.asarray(latents, dtype=np.float16),
                    np.asarray(scene_token, dtype=np.float32),
                )
            done += len(batch)
            if done % (args.batch_clips * 5) == 0 or done == len(todo):
                elapsed = time.time() - started
                log(
                    f"{done}/{len(todo)} {elapsed:.0f}s "
                    f"{done / max(elapsed, 1e-9):.2f} clips/s"
                )


if __name__ == "__main__":
    main()
