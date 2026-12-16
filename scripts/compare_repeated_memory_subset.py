"""Compare video and planning metrics on navtest scenes with training-set route memory.

The subset is exactly the test scenes where causal retrieval finds a training-set
route-memory segment (``has_memory=True`` in the full video evaluation rows).
The memory bank was built from repeated trainval traversals
(``min_visits_per_segment=2``); the same subset is used for the action/PDMS
comparison so memory effects are isolated from abstain/fallback scenes.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

VIDEO_KEYS = ("psnr", "ssim", "lpips")
PLAN_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")
LOWER_BETTER = {"lpips"}


def _load_rows(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _means(rows: list[dict], key: str) -> dict:
    return {
        metric: round(float(np.mean([float(row[key][metric]) for row in rows])), 5)
        for metric in VIDEO_KEYS
    }


def _paired(rows: list[dict], metric: str) -> dict:
    deltas = np.asarray(
        [
            float(row["guide"][metric]) - float(row["base"][metric])
            for row in rows
        ],
        dtype=np.float64,
    )
    lower = metric in LOWER_BETTER
    wins = int((deltas < 0).sum()) if lower else int((deltas > 0).sum())
    losses = int((deltas > 0).sum()) if lower else int((deltas < 0).sum())
    return {
        "delta": round(float(deltas.mean()), 6),
        "se": round(float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6)
        if len(deltas) > 1
        else 0.0,
        "wins": wins,
        "losses": losses,
        "ties": int(len(deltas) - wins - losses),
    }


def _action_means(tokens: list[str], rows: dict[str, dict]) -> dict:
    return {
        key: round(float(np.mean([rows[token][key] for token in tokens])), 4)
        for key in PLAN_KEYS
    }


def _action_paired(tokens: list[str], base: dict[str, dict], memory: dict[str, dict]) -> dict:
    result = {}
    for key in PLAN_KEYS:
        deltas = np.asarray(
            [memory[token][key] - base[token][key] for token in tokens],
            dtype=np.float64,
        )
        wins = int((deltas > 1e-9).sum())
        losses = int((deltas < -1e-9).sum())
        result[key] = {
            "delta": round(float(deltas.mean()), 6),
            "se": round(float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6)
            if len(deltas) > 1
            else 0.0,
            "wins": wins,
            "losses": losses,
            "ties": int(len(deltas) - wins - losses),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video-rows", default="outputs/evaluation/navtest_full/rows.jsonl"
    )
    parser.add_argument(
        "--action-rows",
        default="outputs/evaluation/navtest_action_memory/rows.jsonl",
    )
    parser.add_argument(
        "--action-base-rows",
        default="outputs/rfwm/results/official_navtest/rows.jsonl",
    )
    parser.add_argument(
        "--out", default="outputs/evaluation/navtest_repeated_memory_subset"
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    video_rows = _load_rows(args.video_rows)
    active_rows = [row for row in video_rows if row.get("has_memory")]
    active_tokens = sorted(str(row["token"]) for row in active_rows)
    active_set = set(active_tokens)
    action_memory = {str(row["token"]): row for row in _load_rows(args.action_rows)}
    action_base = {str(row["token"]): row for row in _load_rows(args.action_base_rows)}

    summary = {
        "subset_definition": {
            "description": (
                "navtest scenes with a matched trainval repeated-traversal memory "
                "segment (video retrieval has_memory=True)"
            ),
            "memory_bank": "outputs/memory/trainval_full_v4/memory_index.json",
            "min_visits_per_segment": 2,
            "min_retrieval_score": 0.2,
            "n_test_total": len(video_rows),
            "n_memory_subset": len(active_rows),
            "coverage_fraction": round(len(active_rows) / max(len(video_rows), 1), 4),
        },
        "video": {
            "n": len(active_rows),
            "base": _means(active_rows, "base"),
            "guide": _means(active_rows, "guide"),
            "paired": {metric: _paired(active_rows, metric) for metric in VIDEO_KEYS},
        },
        "planning": {
            "n": len(active_tokens),
            "base": _action_means(active_tokens, action_base),
            "memory": _action_means(active_tokens, action_memory),
            "paired": _action_paired(active_tokens, action_base, action_memory),
        },
    }

    # Optional stratification by historical repetition count.
    visits = {
        str(row["token"]): int((row.get("confidence") or {}).get("n_valid_visits") or 0)
        for row in active_rows
    }
    bins = [
        ("2-5", lambda value: 2 <= value <= 5),
        ("6-11", lambda value: 6 <= value <= 11),
        ("12", lambda value: value >= 12),
    ]
    strata = {}
    for label, predicate in bins:
        rows = [row for row in active_rows if predicate(visits.get(str(row["token"]), 0))]
        tokens = sorted(str(row["token"]) for row in rows)
        if not rows:
            continue
        strata[label] = {
            "n": len(rows),
            "video_paired": {metric: _paired(rows, metric) for metric in VIDEO_KEYS},
            "planning_paired": _action_paired(tokens, action_base, action_memory),
        }
    summary["stratified_by_n_valid_visits"] = strata

    scenes_path = os.path.join(args.out, "scenes.jsonl")
    with open(scenes_path, "w", encoding="utf-8") as handle:
        for row in active_rows:
            token = str(row["token"])
            base_action = action_base.get(token, {})
            memory_action = action_memory.get(token, {})
            record = {
                "token": token,
                "log": row.get("log"),
                "segment_key": row.get("segment_key"),
                "confidence": row.get("confidence", {}),
                "video": {
                    "base": {key: row["base"][key] for key in VIDEO_KEYS},
                    "guide": {key: row["guide"][key] for key in VIDEO_KEYS},
                },
                "planning": {
                    "base": {key: base_action.get(key) for key in PLAN_KEYS},
                    "memory": {key: memory_action.get(key) for key in PLAN_KEYS},
                },
            }
            handle.write(json.dumps(record) + "\n")

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
