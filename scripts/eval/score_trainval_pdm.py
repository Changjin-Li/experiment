"""Paired PDM scoring of baseline and memory-refined trajectories on trainval.

The scene tokens and log names come from the dense trainval feature cache
written by ``train_action_refiner.py``.  Baseline predictions are the frozen
SimWAM outputs and memory predictions are out-of-fold refiner predictions, so
both are scored with the official PDM scorer on the exact same scene set.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import json
import time

import numpy as np

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.provenance import save_json
from memwam.paths import NAVSIM_DATA_ROOT

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

def _mean_scores(rows: list[dict], prefix: str) -> dict:
    result = {}
    for key in KEYS:
        values = [
            float(row[f"{prefix}_{key}"])
            for row in rows
            if np.isfinite(float(row.get(f"{prefix}_{key}", float("nan"))))
        ]
        result[key] = round(float(np.mean(values)), 5) if values else None
    return result

def _paired(rows: list[dict], key: str) -> dict:
    pairs = [
        (float(row[f"memory_{key}"]), float(row[f"base_{key}"]))
        for row in rows
        if np.isfinite(float(row.get(f"memory_{key}", float("nan"))))
        and np.isfinite(float(row.get(f"base_{key}", float("nan"))))
    ]
    if not pairs:
        return {}
    array = np.asarray([left - right for left, right in pairs], dtype=np.float64)
    return {
        "delta": round(float(array.mean()), 6),
        "se": round(
            float(array.std(ddof=1) / np.sqrt(len(array))), 6
        )
        if len(array) > 1
        else 0.0,
        "wins": int((array > 1e-9).sum()),
        "losses": int((array < -1e-9).sum()),
        "ties": int((np.abs(array) <= 1e-9).sum()),
    }

def _score_dir(
    pool: PdmPool,
    items: list[tuple[str, str]],
    pred_dir: str,
    batch_size: int,
    label: str,
    resume: dict[str, dict],
) -> dict[str, dict]:
    scored = {}
    pending = []
    for log_name, token in items:
        key = f"{label}:{token}"
        if token in resume and f"{label}_pdms" in resume[token]:
            scored[token] = {
                key_name: float(resume[token][f"{label}_{key_name}"])
                for key_name in KEYS
            }
            continue
        if token in scored:
            continue
        path = os.path.join(pred_dir, f"{token}.npy")
        if not os.path.isfile(path):
            continue
        poses = np.load(path).astype(np.float32).reshape(-1, 3)
        pending.append((log_name, token, None, poses))
        if len(pending) >= batch_size:
            results = pool.score(pending)
            for (_, item_token, _, _), result in zip(pending, results):
                scored[item_token] = result
            pending = []
            log(f"{label} scored={len(scored)}/{len(items)}")
        del key
    if pending:
        results = pool.score(pending)
        for (_, item_token, _, _), result in zip(pending, results):
            scored[item_token] = result
    return scored

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--memory-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with np.load(args.cache, allow_pickle=True) as data:
        tokens = [str(value) for value in data["tokens"].tolist()]
        logs = [str(value) for value in data["logs"].tolist()]
    items = sorted(zip(logs, tokens), key=lambda item: (item[0], item[1]))
    if args.stride > 1:
        items = items[:: args.stride]
    if args.limit:
        items = items[: args.limit]
    log(f"scenes={len(items)} out={args.out} workers={args.workers}")

    rows_path = os.path.join(args.out, "rows.jsonl")
    resume = {}
    if os.path.isfile(rows_path):
        for line in open(rows_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                resume[str(row["token"])] = row
        log(f"resume rows={len(resume)}")

    started = time.time()
    with PdmPool(args.split, workers=args.workers) as pool:
        base_scores = _score_dir(
            pool, items, os.path.join(args.baseline_dir, "pred_actions"), args.batch, "base", resume
        )
        log(f"baseline done={len(base_scores)} elapsed={time.time() - started:.0f}s")
        memory_scores = _score_dir(
            pool, items, os.path.join(args.memory_dir, "pred_actions"), args.batch, "memory", resume
        )
        log(f"memory done={len(memory_scores)} elapsed={time.time() - started:.0f}s")

    rows = []
    for _, token in items:
        if token not in base_scores or token not in memory_scores:
            continue
        row = {"token": token}
        for key in KEYS:
            row[f"base_{key}"] = float(base_scores[token][key])
            row[f"memory_{key}"] = float(memory_scores[token][key])
        rows.append(row)
    with open(rows_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "scenes": len(rows),
        "baseline": _mean_scores(rows, "base"),
        "memory": _mean_scores(rows, "memory"),
        "paired": {key: _paired(rows, key) for key in KEYS},
        "config": vars(args),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
