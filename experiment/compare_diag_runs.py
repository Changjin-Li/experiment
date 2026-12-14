"""Compare diagnostic runs (rows.jsonl) that share records, seeds and conditions.

The P0 diagnostic writes one row per pair; two runs over two memory banks (raw vs
retimed) are therefore paired record-by-record, and the noise sample is seeded by
the record index, so a difference is the bank, not the sampler.  Prints each
condition's mean plus the paired delta against the first run.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np


def load(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="name=rows.jsonl")
    args = parser.parse_args()
    runs = []
    for item in args.runs:
        name, path = item.split("=", 1)
        runs.append((name, load(path)))
    length = min(len(rows) for _, rows in runs)
    log_tokens = [[row["token"] for row in rows[:length]] for _, rows in runs]
    if any(tokens != log_tokens[0] for tokens in log_tokens[1:]):
        raise SystemExit("runs are not aligned by record order")

    conditions = [
        name
        for name in runs[0][1][0]["errors"]
        if all(name in rows[0]["errors"] for _, rows in runs)
    ]
    header = "condition".ljust(14) + "".join(f"{name:>12}" for name, _ in runs)
    if len(runs) > 1:
        header += f"{'delta vs ' + runs[0][0]:>16}{'se':>9}{'wins':>8}"
    print(f"n={length}")
    print(header)
    for condition in conditions:
        values = [
            np.asarray([row["errors"][condition] for row in rows[:length]], dtype=np.float64)
            for _, rows in runs
        ]
        line = condition.ljust(14) + "".join(f"{v.mean():12.4f}" for v in values)
        if len(runs) > 1:
            delta = (values[1] - values[0]).mean(axis=1)
            se = delta.std(ddof=1) / math.sqrt(len(delta))
            line += f"{delta.mean():+16.4f}{se:9.4f}{int((delta < 0).sum()):5d}/{length}"
        print(line)


if __name__ == "__main__":
    main()
