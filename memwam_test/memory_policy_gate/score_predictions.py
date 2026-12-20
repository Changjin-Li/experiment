"""Score a directory of navtest action predictions with the official PDM scorer."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool

METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                rows[str(item["token"])] = item
    return rows


def _mean_metrics(rows: list[dict]) -> dict:
    return {
        key: round(float(np.mean([float(row[key]) for row in rows])), 5)
        for key in METRIC_KEYS
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        from memwam.experiments.config import apply_defaults

        apply_defaults(parser, args.config)
        args = parser.parse_args()
    started = time.time()
    rows = _load_rows(args.rows)
    tokens = list(rows)
    if int(args.limit) > 0:
        tokens = tokens[: int(args.limit)]

    def load_prediction(token: str):
        path = os.path.join(args.pred_dir, f"{token}.npy")
        if not os.path.isfile(path):
            return None
        return (
            str(rows[token]["log"]),
            token,
            None,
            np.load(path).astype(np.float32),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        loaded = list(pool.map(load_prediction, tokens))
    pending = [item for item in loaded if item is not None]
    log(f"tokens={len(tokens)} pending={len(pending)}")
    scored = {}
    with PdmPool("test", workers=int(args.workers)) as pool:
        for offset in range(0, len(pending), int(args.batch_size)):
            batch = pending[offset : offset + int(args.batch_size)]
            for (_, token, _, _), result in zip(batch, pool.score(batch)):
                scored[token] = result
            if (offset + len(batch)) % 1024 == 0 or offset + len(batch) == len(pending):
                log(f"scored {offset + len(batch)}/{len(pending)}")
    os.makedirs(args.out_dir, exist_ok=True)
    rows_path = os.path.join(args.out_dir, "rows.jsonl")
    with open(rows_path, "w", encoding="utf-8") as handle:
        for token in tokens:
            if token in scored:
                row = {"token": token, "log": str(rows[token]["log"]), **scored[token]}
                handle.write(json.dumps(row) + "\n")
    new_rows = [scored[token] for token in tokens if token in scored]
    base_rows = [rows[token] for token in tokens if token in scored]
    summary = {
        "tokens": len(tokens),
        "scored": len(scored),
        "metrics": _mean_metrics(new_rows),
        "baseline_metrics": _mean_metrics(base_rows),
        "elapsed": round(time.time() - started, 1),
    }
    with open(
        os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
