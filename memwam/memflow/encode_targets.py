"""Parallel pre-encoding of MAC-Flow target video latents."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memory.encoding import build_vae, encode_clips_batch


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def prepare_jobs(args) -> dict:
    action_path = os.path.abspath(args.action_features)
    index_path = os.path.abspath(args.index)
    targets_dir = os.path.abspath(args.targets_dir)
    jobs_out = os.path.abspath(args.jobs_out)
    os.makedirs(targets_dir, exist_ok=True)
    with np.load(action_path, allow_pickle=True) as data:
        tokens = [str(item) for item in data["tokens"].tolist()]
    if int(args.max_records) > 0:
        tokens = tokens[: int(args.max_records)]
    token_set = set(tokens)
    with open(index_path, "r", encoding="utf-8") as handle:
        clip_index = json.load(handle)
    frames = int(args.frames)
    matched = {}
    for log_name, entries in clip_index.items():
        positions = {}
        for position, entry in enumerate(entries):
            token = str(entry.get("token", ""))
            if token in token_set and token not in matched:
                positions[token] = position
        for token, position in positions.items():
            if position + frames > len(entries):
                continue
            window = entries[position : position + frames]
            paths = [str(item["path"]) for item in window]
            if not all(os.path.isfile(path) for path in paths):
                continue
            matched[token] = (log_name, paths)
    jobs = []
    existing = 0
    for token in tokens:
        found = matched.get(token)
        if found is None:
            continue
        log_name, paths = found
        target_path = os.path.join(targets_dir, f"{log_name}_{token}.npz")
        if os.path.isfile(target_path):
            existing += 1
            continue
        jobs.append(
            {
                "token": token,
                "log": log_name,
                "target_path": target_path,
                "frames": paths,
            }
        )
    os.makedirs(os.path.dirname(jobs_out), exist_ok=True)
    with open(jobs_out, "w", encoding="utf-8") as handle:
        json.dump(jobs, handle)
    summary = {
        "action_tokens": len(tokens),
        "matched": len(matched),
        "existing_targets": existing,
        "pending_jobs": len(jobs),
        "jobs_out": jobs_out,
    }
    log(f"prepared {summary}")
    return summary


def encode_shard(args) -> None:
    jobs_path = os.path.abspath(args.jobs)
    with open(jobs_path, "r", encoding="utf-8") as handle:
        jobs = json.load(handle)
    shard = int(args.shard_index)
    count = max(int(args.num_shards), 1)
    selected = []
    for index, job in enumerate(jobs):
        if index % count != shard:
            continue
        if os.path.isfile(job["target_path"]):
            continue
        selected.append(job)
    log(f"shard {shard}/{count} pending={len(selected)}")
    if not selected:
        return
    vae = build_vae(args.device)
    batch_size = max(int(args.encode_batch_size), 1)
    started = time.time()
    total = len(selected)
    for offset in range(0, total, batch_size):
        chunk = selected[offset : offset + batch_size]
        encoded = encode_clips_batch(
            vae,
            [item["frames"] for item in chunk],
            size=(int(args.encode_height), int(args.encode_width)),
            device=args.device,
            workers=int(args.encode_workers),
            batch_size=batch_size,
        )
        for job, item in zip(chunk, encoded):
            latent = np.asarray(item[0], dtype=np.float16)
            if latent.ndim == 5:
                latent = latent[0]
            target_abs = os.path.abspath(job["target_path"])
            os.makedirs(os.path.dirname(target_abs), exist_ok=True)
            temp_path = os.path.splitext(target_abs)[0] + f".tmp{os.getpid()}.npz"
            np.savez(temp_path, latents=latent)
            os.replace(temp_path, target_abs)
        done = offset + len(chunk)
        if done % 200 == 0 or done == total:
            log(
                f"shard {shard} encoded={done}/{total} "
                f"elapsed={time.time() - started:.0f}s"
            )
    save_json(
        os.path.join(os.path.dirname(os.path.abspath(args.jobs)), f"encode_shard_{shard}.json"),
        {"shard": shard, "encoded": total, "seconds": round(time.time() - started, 1)},
        config=vars(args),
    )
    log(f"shard {shard} done encoded={total} elapsed={time.time() - started:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--config", default="")
    prepare.add_argument(
        "--action-features",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    prepare.add_argument("--index", default="outputs/clip_index_trainval.json")
    prepare.add_argument("--targets-dir", default="outputs/injection/targets_trainval")
    prepare.add_argument("--jobs-out", default="outputs/memflow/target_jobs.json")
    prepare.add_argument("--max-records", type=int, default=0)
    prepare.add_argument("--frames", type=int, default=9)
    encode = sub.add_parser("encode")
    encode.add_argument("--config", default="")
    encode.add_argument("--jobs", default="outputs/memflow/target_jobs.json")
    encode.add_argument("--shard-index", type=int, default=0)
    encode.add_argument("--num-shards", type=int, default=1)
    encode.add_argument("--device", default="cuda")
    encode.add_argument("--encode-height", type=int, default=384)
    encode.add_argument("--encode-width", type=int, default=672)
    encode.add_argument("--encode-workers", type=int, default=16)
    encode.add_argument("--encode-batch-size", type=int, default=8)
    args = parser.parse_args()
    if getattr(args, "config", ""):
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "action_features",
        "index",
        "targets_dir",
        "jobs_out",
        "jobs",
    ):
        if hasattr(args, name):
            value = getattr(args, name)
            if value and not os.path.isabs(value):
                setattr(args, name, os.path.join(REPO_ROOT, value))
    if args.command == "prepare":
        prepare_jobs(args)
    else:
        encode_shard(args)


if __name__ == "__main__":
    main()
