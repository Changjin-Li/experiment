"""Build retrieval-conditioned training pairs for the memory injection adapter."""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from memwam.experiments.config import apply_defaults
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.injection.config import CONTEXT_FEATURES, context_vector
from memwam.paths import OUTPUTS_ROOT, clip_index_path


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
    parser.add_argument("--max-segment-candidates", type=int, default=1)
    parser.add_argument("--trajectory-modes", type=int, default=0)
    parser.add_argument("--exclude-same-log", type=int, default=0)
    parser.add_argument("--structure-bands", type=int, default=4)
    parser.add_argument("--structure-weight", type=float, default=0.9)
    parser.add_argument("--structure-band-decay", type=float, default=1.0)
    parser.add_argument("--structure-variance-tau", type=float, default=4.0)
    parser.add_argument("--structure-consistency-tau", type=float, default=4.0)
    parser.add_argument("--trajectory-mode-distance", type=float, default=1.0)
    parser.add_argument("--trajectory-mode-speed-weight", type=float, default=0.5)
    parser.add_argument("--require-fused-clips", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        OUTPUTS_ROOT, "memory", "trainval_3d_ssm_unified", "memory_index.json"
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
    if int(args.trajectory_modes) <= 0:
        memory_config.pop("trajectory_modes", None)
    config = MemoryConfig.from_mapping(memory_config)
    frames = int(config.frames)
    with open(index_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    import torch

    from memwam.memory.appearance import image_descriptor
    from memwam.memory.encoding import (
        appearance_vector,
        build_vae,
        encode_clips_batch,
        encode_clip,
        fusion_cache_name,
    )
    from memwam.memory.structure import fuse_prototype_from_visits

    torch.set_num_threads(1)
    size = (args.encode_height, args.encode_width)
    visual_storage = str(memory.get("config", {}).get("visual_storage", "latent"))
    vae = None

    skipped = {
        "short": 0,
        "abstain": 0,
        "no_prototype": 0,
        "same_log": 0,
        "missing": 0,
        "missing_fused": 0,
    }
    visited = 0
    tasks = []
    for log_name in sorted(raw):
        entries = raw[log_name]
        for start in range(len(entries)):
            visited += 1
            if (visited - 1) % max(args.stride, 1) != 0:
                continue
            if args.limit and len(tasks) >= args.limit:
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
            if visual_storage == "paths":
                query_signature = image_descriptor(
                    entry["path"], size=int(config.appearance_pool)
                )
            else:
                if vae is None:
                    vae = build_vae(args.device)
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
            if bool(args.require_fused_clips):
                fused_path = os.path.normpath(
                    os.path.join(
                        memory_root,
                        "fused_clips",
                        fusion_cache_name(chosen.get("clip_path", ""), config),
                    )
                )
                if not os.path.exists(fused_path):
                    skipped["missing_fused"] += 1
                    continue
            segment = memory.get("segments", {}).get(result["segment_key"], {})
            prototype_record = None
            for candidate in segment.get("prototypes", []):
                if candidate.get("clip_path") == chosen.get("clip_path"):
                    prototype_record = candidate
                    break
            tasks.append(
                {
                    "log": log_name,
                    "entry": entry,
                    "paths": paths,
                    "result": result,
                    "chosen": chosen,
                    "prototype_record": prototype_record,
                    "segment": segment,
                    "target_latent": target_latent,
                }
            )
            if len(tasks) % 10 == 0:
                log(f"matched={len(tasks)} visited={visited}")
        if args.limit and len(tasks) >= args.limit:
            break
    log(f"matched={len(tasks)} visited={visited} skipped={skipped}")

    prototype_specs: dict[str, dict] = {}
    for task in tasks:
        clip_path = task["chosen"].get("clip_path", "")
        if clip_path and clip_path not in prototype_specs:
            prototype_specs[clip_path] = {
                "record": task["prototype_record"],
                "segment": task["segment"],
            }

    encode_keys: dict[tuple[str, ...], list[str]] = {}
    pending_targets = []
    prototype_plan = {}
    for clip_path, spec in prototype_specs.items():
        record = spec["record"]
        segment = spec["segment"]
        visits = [
            visit
            for visit in segment.get("structure_visits", [])
            if visit.get("frame_paths")
        ]
        if record is not None and record.get("frame_paths") and visits:
            fused_path = os.path.join(
                memory_root, "fused_clips", fusion_cache_name(clip_path, config)
            )
            if not os.path.exists(fused_path):
                prototype_key = tuple(record["frame_paths"])
                encode_keys.setdefault(prototype_key, list(record["frame_paths"]))
                for visit in visits:
                    key = tuple(visit["frame_paths"])
                    encode_keys.setdefault(key, list(visit["frame_paths"]))
            prototype_plan[clip_path] = {"fused": fused_path, "needs_fusion": not os.path.exists(fused_path)}
        else:
            prototype_plan[clip_path] = {
                "fused": os.path.normpath(os.path.join(memory_root, clip_path)),
                "needs_fusion": False,
            }

    for task in tasks:
        token = str(task["entry"]["token"])
        target_path = os.path.join(targets_dir, f"{task['log']}_{token}.npz")
        task["target_path"] = target_path
        if task["target_latent"] is not None:
            continue
        if os.path.exists(target_path):
            continue
        key = tuple(task["paths"])
        encode_keys.setdefault(key, list(task["paths"]))
        pending_targets.append(task)

    log(
        f"prototypes={len(prototype_specs)} encode_clips={len(encode_keys)} "
        f"pending_targets={len(pending_targets)}"
    )
    encoded_map: dict[tuple[str, ...], np.ndarray] = {}
    if encode_keys:
        if vae is None:
            vae = build_vae(args.device)
        encoded = encode_clips_batch(
            vae,
            list(encode_keys.values()),
            size=size,
            device=args.device,
            workers=args.encode_workers,
            batch_size=16,
        )
        for key, (latents, _) in zip(encode_keys.keys(), encoded):
            encoded_map[key] = latents.astype(np.float16)
        log(f"encoded={len(encoded_map)}")

    default_latent_frames = max(1, (frames - 1) // 4 + 1)
    for task in tasks:
        if task["target_latent"] is not None:
            task["latent_frames"] = int(task["target_latent"].shape[1])
            if not os.path.exists(task["target_path"]):
                np.savez(
                    task["target_path"],
                    latents=task["target_latent"].astype(np.float16),
                    appearance=appearance_vector(task["target_latent"]),
                )
        elif not os.path.exists(task["target_path"]):
            latent = encoded_map[tuple(task["paths"])]
            task["latent_frames"] = int(latent.shape[1])
            np.savez(
                task["target_path"],
                latents=latent.astype(np.float16),
                appearance=appearance_vector(latent),
            )
        elif tuple(task["paths"]) in encoded_map:
            task["latent_frames"] = int(encoded_map[tuple(task["paths"])].shape[1])
        else:
            task["latent_frames"] = default_latent_frames

    fused_cache: dict[str, str] = {}
    for clip_path, plan in prototype_plan.items():
        fused_path = plan["fused"]
        if plan["needs_fusion"] and not os.path.exists(fused_path):
            spec = prototype_specs[clip_path]
            record = spec["record"]
            segment = spec["segment"]
            prototype_latent = encoded_map[tuple(record["frame_paths"])].astype(np.float32)
            visit_latents = []
            qualities = []
            for visit in segment.get("structure_visits", []):
                paths = visit.get("frame_paths") or []
                key = tuple(paths)
                if paths and key in encoded_map:
                    visit_latents.append(encoded_map[key].astype(np.float32))
                    qualities.append(float(visit.get("quality", 1.0)))
            if visit_latents:
                fused = fuse_prototype_from_visits(
                    prototype_latent,
                    visit_latents,
                    qualities,
                    bands=4,
                    structure_bands=int(config.structure_bands),
                    structure_weight=float(config.structure_weight),
                    band_decay=float(config.structure_band_decay),
                    variance_tau=float(config.structure_variance_tau),
                    consistency_tau=float(config.structure_consistency_tau),
                )
            else:
                fused = prototype_latent
            os.makedirs(os.path.dirname(fused_path), exist_ok=True)
            np.savez(fused_path, latents=fused.astype(np.float16))
            fused_cache[clip_path] = fused_path
        else:
            fused_cache[clip_path] = fused_path
    log(f"fused_ready={len(fused_cache)}")

    records = []
    for task in tasks:
        entry = task["entry"]
        result = task["result"]
        token = str(entry["token"])
        chosen = task["chosen"]
        clip_path = chosen.get("clip_path", "")
        memory_clip = fused_cache.get(clip_path)
        if memory_clip is None and clip_path:
            original = os.path.normpath(os.path.join(memory_root, clip_path))
            if os.path.exists(original):
                memory_clip = original
        if not memory_clip or not os.path.exists(memory_clip):
            skipped["missing"] += 1
            continue
        target_path = task["target_path"]
        if not os.path.exists(target_path):
            skipped["missing"] += 1
            continue
        geometry = result.get("geometry", {})
        proprio = [float(value) for value in entry["ego"][:4]] + [
            int(round(float(value))) for value in entry["cmd"]
        ]
        latent_frames = int(task["latent_frames"])
        records.append(
            {
                "token": token,
                "log": task["log"],
                "segment_key": result["segment_key"],
                "memory_latent": _relative(memory_clip),
                "target_latent": _relative(target_path),
                "context": context_vector(result["confidence"]),
                "frame_confidence": _latent_confidence(
                    geometry.get("confidence", []),
                    frames,
                    latent_frames,
                ),
                "retime": result.get("retime", []),
                "proprio": proprio,
                "confidence": result["confidence"],
                "memory_clip_path": _relative(memory_clip),
            }
        )
        if len(records) % 50 == 0:
            log(f"pairs={len(records)}")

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
