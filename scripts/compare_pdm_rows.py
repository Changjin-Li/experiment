"""Paired PDMS comparison between two scored runs (same scenes only).

Both runs must have been scored with ``scripts/score_official_pdm.py``, which
writes per-scene ``rows.jsonl``.  The comparison is paired by scene token, so it
reports the mean per-scene delta, its standard error and the win/loss split for
PDMS and every sub-score.  Use it for gate vs base, gate vs a fixed strength, or
any two evaluation directories.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def load_rows(path: str) -> dict[str, dict]:
    return {row["token"]: row for row in (json.loads(line) for line in open(path, encoding="utf-8"))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True, help="result dir (or rows.jsonl) to compare")
    parser.add_argument("--right", required=True, help="reference result dir (or rows.jsonl)")
    parser.add_argument("--label-left", default="left")
    parser.add_argument("--label-right", default="right")
    args = parser.parse_args()

    def resolve(path: str) -> str:
        return path if path.endswith(".jsonl") else os.path.join(path, "rows.jsonl")

    left = load_rows(resolve(args.left))
    right = load_rows(resolve(args.right))
    tokens = sorted(set(left) & set(right))
    print(f"paired scenes: {len(tokens)} ({args.label_left} n={len(left)}, {args.label_right} n={len(right)})")
    for key in KEYS:
        a = np.array([left[t][key] for t in tokens], dtype=np.float64)
        b = np.array([right[t][key] for t in tokens], dtype=np.float64)
        delta = a - b
        se = float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else float("nan")
        print(
            f"{key:8s} {args.label_left}={a.mean():.4f} {args.label_right}={b.mean():.4f} "
            f"delta={delta.mean():+.4f} se={se:.4f} "
            f"wins={int((delta > 0).sum())} losses={int((delta < 0).sum())} "
            f"ties={int((delta == 0).sum())}"
        )


if __name__ == "__main__":
    main()
