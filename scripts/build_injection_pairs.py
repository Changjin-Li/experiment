"""Build retrieval-conditioned training pairs for the memory injection adapter."""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from dcrm.experiments.config import apply_defaults
from dcrm.memory import MemoryConfig, load_memory, retrieve_memory
from dcrm.paths import OUTPUTS_ROOT, clip_index_path
from dcrm.injection.config import CONTEXT_FEATURES, context_vector


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _relative(path: str) -> str:
    return os.path.relpath(path, start=os.getcwd()).replace("\\", "/")


def _latent_confidence(values: list, frames: int, latent_frames: int) -> list[float]:
    if not values:
        return [1.0] * int(latent_frames)
    array = np.asarray(
        [np.nan if value is None else float(value) for value in values], dtype=np.float64
    )
    valid = np.isfinite(array)
    if not np.any(valid):
        return [0.0] * int(latent_frames)
    positions = np.linspace(0.0, max(frames - 1, 0), latent_frames)
    sampled = np.interp(positions, np.flatnonzero(valid), array[valid])
    return [float(np.clip(value, 0.0, 1.0)) for value in sampled]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--memory", default="")
    parser.add_argument("--index", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--targets-dir", default="")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encode-height", type=int, default=384)
    parser.add_argument("--encode-width", type=int, default=672)
    parser.add_argument("--encode-workers", type=int, default=32)
    parser.add_argument("--sigma-pos", type=float, default=2.0)
    parser.add_argument("--sigma-yaw", type=float, default=0.15)
    parser.add_argument("--sigma-speed", type=float, default=0.5)
    parser.add_argument("--min-retrieval-score", type=float, default=0.35)
    parser.add_argument("--top-k-prototypes", type=int, default=2)
    parser.add_argument("--exclude-same-log", type=int, default=0)
    parser.add_argument("--structure-bands", type=int, default=4)
    parser.add_argument("--structure-weight", type=float, default=0.9)
    parser.add_argument("--structure-band-decay", type=float, default=1.0)
    parser.add_argument("--structure-variance-tau", type=float, default=4.0)
    parser.add_argument("--structure-consistency-tau", type=float, default=4.0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        OUTPUTS_ROOT, "memory", "trainval", "memory_index.json"
    )
    index_path = args.index or clip_index_path("trainval")
    out_path = args.out or os.path.join(OUTPUTS_ROOT, "injection", "pairs_trainval.json")
    targets_dir = args.targets_dir or os.path.join(
        os.path.dirname(out_path), "targets"
    )
    os.makedirs(targets_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    memory = load_memory(memory_path)
    memory_root = os.path.dirname(os.path.abspath(memory_path))
    memory_config = dict(memory.get("config", {}))
    memory_config.update(vars(args))
    config = MemoryConfig.from_mapping(memory_config)
    frames = int(config.frames)
    with open(index_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    import torch

    from dcrm.memory.appearance import image_descriptor
    from dcrm.memory.encoding import (
        appearance_vector,
        build_vae,
        encode_clip,
        fuse_prototype_record_clip,
    )

    torch.set_num_threads(1)
    vae = build_vae(args.device)
    size = (args.encode_height, args.encode_width)
    visual_storage = str(memory.get("config", {}).get("visual_storage", "latent"))

    records = []
    fused_cache: dict[str, str] = {}
    skipped = {"short": 0, "abstain": 0, "no_prototype": 0, "same_log": 0, "missing": 0}
    visited = 0
    for log_name in sorted(raw):
        entries = raw[log_name]
        for start in range(len(entries)):
            visited += 1
            if (visited - 1) % max(args.stride, 1) != 0:
                continue
            if args.limit and len(records) >= args.limit:
                break
            if start + frames > len(entries):
                skipped["short"] += 1
                continue
            window = entries[start : start + frames]
            paths = [entry["path"] for entry in window]
            if not all(os.path.exists(path) for path in paths):
                skipped["missing"] += 1
                continue
            entry = entries[start]
            query = {
                "pose": entry["pose"][:3],
                "ego": entry["ego"],
                "cmd": entry["cmd"],
                "log": log_name,
            }
            target_latent = None
            target_signature = None
            if visual_storage == "paths":
                query_signature = image_descriptor(
                    entry["path"], size=int(config.appearance_pool)
                )
            else:
                target_latent, target_signature = encode_clip(
                    vae,
                    paths,
                    size=size,
                    device=args.device,
                    workers=args.encode_workers,
                )
                query_signature = target_signature
            result = retrieve_memory(
                memory, query, config, query_signature=query_signature
            )
            if result["abstain"]:
                skipped["abstain"] += 1
                continue
            prototypes = result.get("prototypes", [])
            if not prototypes:
                skipped["no_prototype"] += 1
                continue
            chosen = None
            for prototype in prototypes:
                source_log = (prototype.get("source") or {}).get("log")
                if args.exclude_same_log and source_log == log_name:
                    continue
                chosen = prototype
                break
            if chosen is None:
                skipped["same_log"] += 1
                continue
            prototype_record = None
            for candidate in memory.get("segments", {}).get(result["segment_key"], {}).get("prototypes", []):
                if candidate.get("clip_path") == chosen.get("clip_path"):
                    prototype_record = candidate
                    break
            segment_record = memory.get("segments", {}).get(result["segment_key"], {})
            if prototype_record is not None and prototype_record.get("frame_paths"):
                memory_clip = fuse_prototype_record_clip(
                    prototype_record,
                    segment_record,
                    memory_root,
                    config,
                    vae,
                    size=size,
                    device=args.device,
                    workers=args.encode_workers,
                    cache=fused_cache,
                )
            else:
                memory_clip = os.path.normpath(
                    os.path.join(memory_root, chosen["clip_path"])
                )
            if not os.path.exists(memory_clip):
                skipped["missing"] += 1
                continue
            if target_latent is None:
                target_latent, target_signature = encode_clip(
                    vae,
                    paths,
                    size=size,
                    device=args.device,
                    workers=args.encode_workers,
                )
            token = str(entry["token"])
            target_path = os.path.join(targets_dir, f"{log_name}_{token}.npz")
            np.savez_compressed(
                target_path,
                latents=target_latent,
                appearance=appearance_vector(target_latent),
            )
            geometry = result.get("geometry", {})
            proprio = [
                float(value) for value in entry["ego"][:4]
            ] + [int(round(float(value))) for value in entry["cmd"]]
            records.append(
                {
                    "token": token,
                    "log": log_name,
                    "segment_key": result["segment_key"],
                    "memory_latent": _relative(memory_clip),
                    "target_latent": _relative(target_path),
                    "context": context_vector(result["confidence"]),
                    "frame_confidence": _latent_confidence(
                        geometry.get("confidence", []),
                        frames,
                        int(target_latent.shape[1]),
                    ),
                    "retime": result.get("retime", []),
                    "proprio": proprio,
                    "confidence": result["confidence"],
                    "memory_clip_path": _relative(memory_clip),
                }
            )
            if len(records) % 10 == 0:
                log(f"pairs={len(records)} visited={visited}")
        if args.limit and len(records) >= args.limit:
            break

    payload = {
        "feature_names": CONTEXT_FEATURES,
        "memory": _relative(memory_path),
        "index": _relative(index_path),
        "config": {key: value for key, value in vars(args).items()},
        "stats": {
            "n_records": len(records),
            "visited": visited,
            "skipped": skipped,
        },
        "records": records,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    log(f"pairs={len(records)} skipped={skipped} -> {out_path}")


if __name__ == "__main__":
    main()
