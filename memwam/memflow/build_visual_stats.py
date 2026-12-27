"""Pool frozen visual tokens into compact per-scene context statistics."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.memflow.data import load_packed_records
from memwam.memflow.route_planner_data import load_planner_records


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("trainval", "navtest"), required=True)
    parser.add_argument("--visual_tokens", required=True)
    parser.add_argument("--records", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--chunk", type=int, default=512)
    args = parser.parse_args()
    for name in ("visual_tokens", "records", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    if args.split == "trainval":
        records = load_packed_records("/tmp/memflow_packed")
    else:
        records = load_planner_records(
            args.records or os.path.join(REPO_ROOT, "outputs/memflow/navtest_records.json")
        )
    tokens = [str(r["token"]) for r in records]
    visual = np.load(args.visual_tokens, mmap_mode="r")
    count = int(visual.shape[0])
    if count != len(tokens):
        raise ValueError(f"visual rows {count} != tokens {len(tokens)}")
    dim = int(visual.shape[-1])
    mean = np.zeros((count, dim), dtype=np.float16)
    std = np.zeros((count, dim), dtype=np.float16)
    started = time.time()
    chunk = max(int(args.chunk), 1)
    for offset in range(0, count, chunk):
        end = min(offset + chunk, count)
        values = np.asarray(visual[offset:end], dtype=np.float32)
        mean[offset:end] = values.mean(axis=1).astype(np.float16)
        std[offset:end] = values.std(axis=1).astype(np.float16)
        if ((offset // chunk) + 1) % 8 == 0:
            log(f"pooled {end}/{count} elapsed={time.time() - started:.0f}s")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        visual_mean=mean,
        visual_std=std,
    )
    log(f"wrote {args.out} count={count} dim={dim} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
