"""Warm the official PDM metric cache for dense trainval cached scenes."""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import time

import numpy as np

from memwam.eval.pdm_pool import PdmPool

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=True) as data:
        tokens = [str(value) for value in data["tokens"].tolist()]
        logs = [str(value) for value in data["logs"].tolist()]
    items = sorted(zip(logs, tokens), key=lambda item: (item[0], item[1]))
    if args.stride > 1:
        items = items[:: args.stride]
    if args.limit:
        items = items[: args.limit]
    log(f"warming scenes={len(items)} workers={args.workers} split={args.split}")
    zero_poses = np.zeros((8, 3), dtype=np.float32)
    started = time.time()
    scored = 0
    with PdmPool(args.split, workers=args.workers) as pool:
        for offset in range(0, len(items), args.batch):
            batch = items[offset : offset + args.batch]
            pool.score(
                [(log_name, token, None, zero_poses) for log_name, token in batch]
            )
            scored += len(batch)
            elapsed = time.time() - started
            log(
                f"warm={scored}/{len(items)} elapsed={elapsed:.0f}s "
                f"rate={scored / max(elapsed, 1e-9) * 60:.1f}/min"
            )

if __name__ == "__main__":
    main()
