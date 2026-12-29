"""Build active MAC-Flow navtest records from the posterior memory bank."""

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
from memwam.memflow.action_utils import context_vector
from scripts.build.build_memflow_dataset import relpath, sample_confidence
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.memory.encoding import fusion_cache_name


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def build_records(args) -> dict:
    features_path = os.path.abspath(args.features)
    memory_path = os.path.abspath(args.memory)
    index_path = os.path.abspath(args.index)
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with np.load(features_path, allow_pickle=True) as data:
        tokens = [str(item) for item in data["tokens"].tolist()]
        prior_norm = np.asarray(data["prior_norm"], dtype=np.float32)
        prior_weights = np.asarray(data["prior_weights"], dtype=np.float32)
        quality = np.asarray(data["quality"], dtype=np.float32)
    if int(args.max_records) > 0:
        tokens = tokens[: int(args.max_records)]
        prior_norm = prior_norm[: int(args.max_records)]
        prior_weights = prior_weights[: int(args.max_records)]
        quality = quality[: int(args.max_records)]
    token_set = set(tokens)
    log(f"active action tokens={len(tokens)}")

    with open(index_path, "r", encoding="utf-8") as handle:
        clip_index = json.load(handle)
    matched = {}
    frames = int(args.frames)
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

    records = []
    skipped = {"no_window": 0, "abstain": 0, "no_fused": 0}
    for index, token in enumerate(tokens):
        matched_entry = matched.get(token)
        if matched_entry is None:
            skipped["no_window"] += 1
            continue
        log_name, paths, query = matched_entry
        result = retrieve_memory(
            memory, query, memory_config, query_signature=None
        )
        if result.get("abstain"):
            skipped["abstain"] += 1
            continue
        prototypes = result.get("prototypes", [])
        if not prototypes:
            skipped["no_fused"] += 1
            continue
        clip_path = str(prototypes[0].get("clip_path", ""))
        fused_name = fusion_cache_name(clip_path, memory_config)
        fused_path = os.path.join(memory_root, "fused_clips", fused_name)
        if not clip_path or not os.path.isfile(fused_path):
            skipped["no_fused"] += 1
            continue
        context = list(context_vector(result.get("confidence", {})))
        retime = list(
            result.get("retime")
            or np.linspace(0.0, float(frames - 1), frames).tolist()
        )
        frame_confidence = sample_confidence(
            result.get("geometry", {}).get("confidence", []), frames, 3
        )
        ego = query["ego"]
        cmd = query["cmd"]
        proprio = [float(value) for value in ego[:4]] + [
            float(value) for value in cmd[:4]
        ]
        records.append(
            {
                "token": token,
                "log": log_name,
                "memory_latent": relpath(fused_path),
                "paths": paths,
                "action_prior_norm": prior_norm[index].astype(float).tolist(),
                "action_prior_weights": prior_weights[index].astype(float).tolist(),
                "action_quality": float(quality[index]),
                "context": [float(value) for value in context],
                "proprio": proprio,
                "retime": [float(value) for value in retime],
                "frame_confidence": [float(value) for value in frame_confidence],
            }
        )
        if (index + 1) % 1000 == 0:
            log(
                f"scanned={index + 1}/{len(tokens)} records={len(records)} "
                f"skipped={skipped}"
            )
    payload = {
        "records": records,
        "stats": {
            "tokens": len(tokens),
            "records": len(records),
            "skipped": skipped,
        },
        "config": vars(args),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    log(f"wrote {out_path} records={len(records)} skipped={skipped}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--features", default="outputs/evaluation/navtest_action_features.npz"
    )
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_posterior/memory_index.json",
    )
    parser.add_argument("--index", default="outputs/clip_index_test.json")
    parser.add_argument("--out", default="outputs/memflow/navtest_records.json")
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--frames", type=int, default=9)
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
    for name in ("features", "memory", "index", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    build_records(args)


if __name__ == "__main__":
    main()
