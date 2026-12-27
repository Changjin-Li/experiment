"""Build dense route-geometry BEV sidecar from retrieved memory geometry."""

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

from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.memflow.retrieval_posterior import load_query_map
from memwam.memflow.route_geometry import (
    ROUTE_BEV_CHANNELS,
    ROUTE_BEV_HEIGHT,
    ROUTE_BEV_WIDTH,
    route_bev_grid,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_posterior/memory_index.json",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--top-k-prototypes", type=int, default=4)
    parser.add_argument("--max-segment-candidates", type=int, default=4)
    args = parser.parse_args()
    with open(args.records, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", payload) if isinstance(payload, dict) else payload
    if int(args.max_records) > 0:
        records = records[: int(args.max_records)]
    tokens = [str(record["token"]) for record in records]
    query_map = load_query_map(args.index, set(tokens), frames=args.frames)
    log(f"records={len(tokens)} matched_queries={len(query_map)}")
    memory = load_memory(os.path.abspath(args.memory))
    config_values = dict(memory.get("config", {}))
    config_values.update(
        {
            "top_k_prototypes": int(args.top_k_prototypes),
            "max_segment_candidates": int(args.max_segment_candidates),
            "trajectory_modes": 4,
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
