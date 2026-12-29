"""Build dense route-geometry BEV sidecars from retrieved memory geometry."""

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
from memwam.memflow.action.route_bev import (
    ROUTE_BEV_CHANNELS,
    ROUTE_BEV_HEIGHT,
    ROUTE_BEV_WIDTH,
    route_bev_grid,
)
from memwam.memory import MemoryConfig, load_memory, retrieve_memory


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def load_query_map(index_path: str, token_set: set[str], frames: int = 9) -> dict:
    with open(index_path, "r", encoding="utf-8") as handle:
        clip_index = json.load(handle)
    matched = {}
    for log_name, entries in clip_index.items():
        for position, entry in enumerate(entries):
            token = str(entry.get("token", ""))
            if token not in token_set or token in matched:
                continue
            if position + int(frames) > len(entries):
                continue
            matched[token] = {
                "pose": entry["pose"][:3],
                "ego": entry["ego"],
                "cmd": entry["cmd"],
                "log": log_name,
            }
    return matched


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--records", default="")
    parser.add_argument("--index", default="")
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_posterior/memory_index.json",
    )
    parser.add_argument("--out", default="")
    parser.add_argument("--max_records", type=int, default=0)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--top_k_prototypes", type=int, default=4)
    parser.add_argument("--max_segment_candidates", type=int, default=4)
    parser.add_argument("--trajectory_modes", type=int, default=4)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for required_name in ("records", "index", "out"):
        if not getattr(args, required_name):
            raise ValueError(f"--{required_name} or config value is required")
    for name in ("records", "index", "memory", "out"):
        setattr(args, name, resolve(getattr(args, name)))
    with open(args.records, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = (
        payload.get("records", payload)
        if isinstance(payload, dict)
        else payload
    )
    if int(args.max_records) > 0:
        records = records[: int(args.max_records)]
    tokens = [str(record["token"]) for record in records]
    query_map = load_query_map(args.index, set(tokens), frames=int(args.frames))
    log(f"records={len(tokens)} matched_queries={len(query_map)}")
    memory = load_memory(args.memory)
    config_values = dict(memory.get("config", {}))
    config_values.update(
        {
            "top_k_prototypes": int(args.top_k_prototypes),
            "max_segment_candidates": int(args.max_segment_candidates),
            "trajectory_modes": int(args.trajectory_modes),
        }
    )
    config = MemoryConfig.from_mapping(config_values)
    count = len(tokens)
    bev = np.zeros(
        (count, ROUTE_BEV_CHANNELS, ROUTE_BEV_HEIGHT, ROUTE_BEV_WIDTH),
        dtype=np.float16,
    )
    started = time.time()
    for index, token in enumerate(tokens):
        query = query_map.get(token)
        if query is None:
            continue
        result = retrieve_memory(memory, query, config, query_signature=None)
        bev[index] = route_bev_grid(query, result).astype(np.float16)
        if (index + 1) % 500 == 0 or index + 1 == count:
            log(f"built {index + 1}/{count} elapsed={time.time() - started:.0f}s")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, tokens=np.asarray(tokens), route_bev=bev)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
