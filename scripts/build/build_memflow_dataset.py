"""Build the full-trainval joint video-action dataset for MAC-Flow."""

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
from memwam.memflow.action_utils import context_vector
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.memory.encoding import build_vae, encode_clips_batch, fusion_cache_name


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def relpath(path: str) -> str:
    absolute = os.path.abspath(path)
    try:
        relative = os.path.relpath(absolute, REPO_ROOT)
    except ValueError:
        return absolute
    if relative.startswith(".."):
        return absolute
    return relative


def sample_confidence(values, source_frames: int, target_frames: int) -> list[float]:
    raw = np.asarray(
        [np.nan if value is None else float(value) for value in (values or [])],
        dtype=np.float64,
    )
    if raw.size == 0 or not np.any(np.isfinite(raw)):
        return [1.0] * int(target_frames)
    valid = np.isfinite(raw)
    grid = np.linspace(0.0, float(max(source_frames - 1, 0)), int(target_frames))
    sampled = np.interp(grid, np.flatnonzero(valid), raw[valid])
    return np.clip(sampled, 0.0, 1.0).astype(float).tolist()


def build_dataset(args) -> dict:
    action_path = os.path.abspath(args.action_features)
    memory_path = os.path.abspath(args.memory)
    index_path = os.path.abspath(args.index)
    targets_dir = os.path.abspath(args.targets_dir)
    out_path = os.path.abspath(args.out)
    os.makedirs(targets_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with np.load(action_path, allow_pickle=True) as data:
        tokens = [str(item) for item in data["tokens"].tolist()]
        action_logs = [str(item) for item in data["logs"].tolist()]
        segment_keys = [str(item) for item in data["segment_keys"].tolist()]
        prior_norm = np.asarray(data["prior_norm"], dtype=np.float32)
        prior_weights = np.asarray(data["prior_weights"], dtype=np.float32)
        target_norm = np.asarray(data["target_norm"], dtype=np.float32)
        quality = np.asarray(data["quality"], dtype=np.float32)
    if int(args.max_records) > 0:
        tokens = tokens[: int(args.max_records)]
    token_set = set(tokens)
    log(f"action tokens={len(tokens)}")

    with open(index_path, "r", encoding="utf-8") as handle:
        clip_index = json.load(handle)
    matched = {}
    frames = int(args.frames)
    for log_name, entries in clip_index.items():
        local_positions = {}
        for position, entry in enumerate(entries):
            token = str(entry.get("token", ""))
            if token in token_set and token not in matched:
                local_positions[token] = position
        for token, position in local_positions.items():
            if position + frames > len(entries):
                continue
            window = entries[position : position + frames]
            paths = [str(item["path"]) for item in window]
            if not all(os.path.isfile(path) for path in paths):
                continue
            entry = entries[position]
            matched[token] = (
                log_name,
                paths,
                {
                    "pose": entry["pose"][:3],
                    "ego": entry["ego"],
                    "cmd": entry["cmd"],
                    "log": log_name,
                },
            )
    del clip_index
    log(f"matched clip-index windows={len(matched)}")

    memory = load_memory(memory_path)
    memory_root = os.path.dirname(os.path.abspath(memory_path))
    config_values = dict(memory.get("config", {}))
    config_values.update(
        {
            "min_retrieval_score": float(args.min_retrieval_score),
            "top_k_prototypes": int(args.top_k_prototypes),
            "max_segment_candidates": int(args.max_segment_candidates),
            "trajectory_modes": int(args.trajectory_modes),
            "trajectory_mode_distance": float(args.trajectory_mode_distance),
            "trajectory_mode_speed_weight": float(args.trajectory_mode_speed_weight),
            "structure_bands": int(args.structure_bands),
            "structure_weight": float(args.structure_weight),
            "structure_band_decay": float(args.structure_band_decay),
            "structure_variance_tau": float(args.structure_variance_tau),
            "structure_consistency_tau": float(args.structure_consistency_tau),
        }
    )
    memory_config = MemoryConfig.from_mapping(config_values)
    segments = memory.get("segments", {})

    candidates = []
    pending_targets = []
    skipped = {
        "no_window": 0,
        "abstain": 0,
        "no_fused": 0,
        "no_target": 0,
    }
    for index, token in enumerate(tokens):
        matched_entry = matched.get(token)
        if matched_entry is None:
            skipped["no_window"] += 1
            continue
        log_name, paths, query = matched_entry
        context = [0.0] * 9
        retime = list(np.linspace(0.0, float(frames - 1), frames))
        frame_confidence = [1.0] * 3
        clip_path = ""
        if bool(args.retrieve_context):
            result = retrieve_memory(
                memory, query, memory_config, query_signature=None
            )
            if result.get("abstain"):
                skipped["abstain"] += 1
                continue
            context = list(context_vector(result.get("confidence", {})))
            retime = list(result.get("retime") or retime)
            geometry_confidence = result.get("geometry", {}).get("confidence", [])
            frame_confidence = sample_confidence(
                geometry_confidence, frames, 3
            )
            prototypes = result.get("prototypes", [])
            if prototypes:
                clip_path = str(prototypes[0].get("clip_path", ""))
        else:
            segment = segments.get(segment_keys[index], {})
            prototypes = segment.get("prototypes", [])
            if prototypes:
                clip_path = str(prototypes[0].get("clip_path", ""))
        fused_path = ""
        if clip_path:
            fused_name = fusion_cache_name(clip_path, memory_config)
            candidate = os.path.join(memory_root, "fused_clips", fused_name)
            if os.path.isfile(candidate):
                fused_path = candidate
        if not fused_path:
            skipped["no_fused"] += 1
            continue
        target_path = os.path.join(targets_dir, f"{log_name}_{token}.npz")
        has_target = os.path.isfile(target_path)
        if not has_target and not bool(args.encode_targets):
            skipped["no_target"] += 1
            continue
        entry = query
        proprio = [float(value) for value in entry["ego"][:4]] + [
            float(value) for value in entry["cmd"][:4]
        ]
        record = {
            "token": token,
            "log": log_name,
            "segment_key": segment_keys[index],
            "memory_latent": relpath(fused_path),
            "target_latent": relpath(target_path),
            "action_target_norm": target_norm[index].astype(float).tolist(),
            "action_prior_norm": prior_norm[index].astype(float).tolist(),
            "action_prior_weights": prior_weights[index].astype(float).tolist(),
            "action_quality": float(quality[index]),
            "context": [float(value) for value in context],
            "proprio": proprio,
            "retime": [float(value) for value in retime],
            "frame_confidence": [float(value) for value in frame_confidence],
        }
        candidates.append(record)
        if not has_target:
            pending_targets.append((record["target_latent"], paths))
        if (index + 1) % 2000 == 0:
            log(
                f"scanned={index + 1}/{len(tokens)} candidates={len(candidates)} "
                f"pending_targets={len(pending_targets)}"
            )
    log(
        f"candidates={len(candidates)} pending_targets={len(pending_targets)} "
        f"skipped={skipped}"
    )

    if pending_targets and bool(args.encode_targets):
        vae = build_vae(args.device)
        batch_size = max(int(args.encode_batch_size), 1)
        started = time.time()
        for offset in range(0, len(pending_targets), batch_size):
            chunk = pending_targets[offset : offset + batch_size]
            encoded = encode_clips_batch(
                vae,
                [item[1] for item in chunk],
                size=(int(args.encode_height), int(args.encode_width)),
                device=args.device,
                workers=int(args.encode_workers),
                batch_size=batch_size,
            )
            for (target_rel, _), item in zip(chunk, encoded):
                latent = np.asarray(item[0], dtype=np.float16)
                if latent.ndim == 5:
                    latent = latent[0]
                target_abs = os.path.join(REPO_ROOT, target_rel)
                os.makedirs(os.path.dirname(target_abs), exist_ok=True)
                temp_path = (
                    os.path.splitext(target_abs)[0] + f".tmp{os.getpid()}.npz"
                )
                np.savez(temp_path, latents=latent)
                os.replace(temp_path, target_abs)
            if (offset + len(chunk)) % 200 == 0 or offset + len(chunk) == len(pending_targets):
                log(
                    f"encoded targets={offset + len(chunk)}/{len(pending_targets)} "
                    f"elapsed={time.time() - started:.0f}s"
                )
        del vae

    final_records = [
        record
        for record in candidates
        if os.path.isfile(os.path.join(REPO_ROOT, record["target_latent"]))
    ]
    log(f"final records={len(final_records)}")
    payload = {
        "records": final_records,
        "stats": {
            "candidates": len(candidates),
            "final_records": len(final_records),
            "pending_targets": len(pending_targets),
            "skipped": skipped,
        },
        "config": vars(args),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    log(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--action-features",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_posterior/memory_index.json",
    )
    parser.add_argument("--index", default="outputs/clip_index_trainval.json")
    parser.add_argument("--targets-dir", default="outputs/injection/targets_trainval")
    parser.add_argument("--out", default="outputs/memflow/joint_trainval.json")
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--retrieve-context", type=int, default=1)
    parser.add_argument("--encode-targets", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encode-height", type=int, default=384)
    parser.add_argument("--encode-width", type=int, default=672)
    parser.add_argument("--encode-workers", type=int, default=32)
    parser.add_argument("--encode-batch-size", type=int, default=4)
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    parser.add_argument("--top-k-prototypes", type=int, default=1)
    parser.add_argument("--max-segment-candidates", type=int, default=1)
    parser.add_argument("--trajectory-modes", type=int, default=4)
    parser.add_argument("--trajectory-mode-distance", type=float, default=1.0)
    parser.add_argument("--trajectory-mode-speed-weight", type=float, default=0.5)
    parser.add_argument("--structure-bands", type=int, default=4)
    parser.add_argument("--structure-weight", type=float, default=0.9)
    parser.add_argument("--structure-band-decay", type=float, default=1.0)
    parser.add_argument("--structure-variance-tau", type=float, default=4.0)
    parser.add_argument("--structure-consistency-tau", type=float, default=4.0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("action_features", "memory", "index", "targets_dir", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    build_dataset(args)


if __name__ == "__main__":
    main()
