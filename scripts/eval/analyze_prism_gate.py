"""Calibrate PRISM-Flow evidence-gate ranking from scored validation rows."""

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

from memwam.experiments.provenance import save_json
from memwam.memflow.action.memory_dataset import load_pdm_base_labels

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["token"])] = row
    return rows


def evaluate_mask(
    mask: np.ndarray,
    deltas: dict[str, np.ndarray],
    base_metrics: dict[str, np.ndarray],
    base_ade: np.ndarray,
    candidate_ade: np.ndarray,
) -> dict:
    count = int(mask.sum())
    total = len(mask)
    pdms_delta = deltas["pdms"] * mask
    mean_delta = float(pdms_delta.mean())
    se = (
        float(pdms_delta.std(ddof=1) / np.sqrt(total))
        if total > 1
        else 0.0
    )
    applied_delta = (
        float(deltas["pdms"][mask].mean()) if count > 0 else 0.0
    )
    safety = {}
    for key in ("nc", "dac", "ttc"):
        degrade = mask & (deltas[key] < -1e-9)
        safety[key] = int(degrade.sum())
    return {
        "applied": count,
        "coverage": round(count / max(total, 1), 4),
        "full_pdms_delta": round(mean_delta, 6),
        "full_pdms_se": round(se, 6),
        "applied_pdms_delta": round(applied_delta, 6),
        "wins": int((mask & (deltas["pdms"] > 1e-9)).sum()),
        "losses": int((mask & (deltas["pdms"] < -1e-9)).sum()),
        "nc_losses": safety["nc"],
        "dac_losses": safety["dac"],
        "ttc_losses": safety["ttc"],
        "ade_gain": round(
            float((base_ade[mask] - candidate_ade[mask]).mean())
            if count > 0
            else 0.0,
            5,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument(
        "--pdm_labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--fractions",
        default="0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50",
    )
    parser.add_argument(
        "--features",
        default="score,critic_gain,z_weighted,margin,weighted,top1",
    )
    parser.add_argument("--min_applied", type=int, default=20)
    parser.add_argument("--max_safety_losses", type=int, default=0)
    args = parser.parse_args()
    args.evidence = resolve(args.evidence)
    args.rows = resolve(args.rows)
    args.pdm_labels = resolve(args.pdm_labels)
    args.out = resolve(args.out)
    os.makedirs(args.out, exist_ok=True)
    evidence = np.load(args.evidence, allow_pickle=True)
    tokens = [str(token) for token in evidence["tokens"].tolist()]
    rows = load_rows(args.rows)
    pdm_base = load_pdm_base_labels(args.pdm_labels)
    keep = [
        index
        for index, token in enumerate(tokens)
        if token in rows and token in pdm_base["index"]
    ]
    log(f"evidence={len(tokens)} scored={len(keep)}")
    kept_tokens = [tokens[index] for index in keep]
    base_metrics = {
        key: np.asarray(
            [
                float(pdm_base["metrics"][key][pdm_base["index"][token]])
                for token in kept_tokens
            ],
            dtype=np.float64,
        )
        for key in ACTION_KEYS
    }
    new_metrics = {
        key: np.asarray(
            [float(rows[token][key]) for token in kept_tokens],
            dtype=np.float64,
        )
        for key in ACTION_KEYS
    }
    deltas = {
        key: new_metrics[key] - base_metrics[key]
        for key in ACTION_KEYS
    }
    base_ade = np.linalg.norm(
        evidence["base_phys"][keep][..., :2]
        - evidence["target_phys"][keep][..., :2],
        axis=-1,
    ).mean(axis=-1)
    candidate_ade = np.linalg.norm(
        evidence["candidate_phys"][keep][..., :2]
        - evidence["target_phys"][keep][..., :2],
        axis=-1,
    ).mean(axis=-1)
    log(
        f"full candidate delta={float(deltas['pdms'].mean()):+.6f} "
        f"ade_gain={float((base_ade - candidate_ade).mean()):.5f}"
    )
    feature_arrays = {
        "score": np.asarray(
            evidence["score"][keep], dtype=np.float64
        ),
        "critic_gain": np.asarray(
            evidence["critic_gain"][keep], dtype=np.float64
        ),
        "critic_clearance": np.asarray(
            evidence["critic_clearance"][keep], dtype=np.float64
        ),
        "z_weighted": np.asarray(
            evidence["z_weighted"][keep], dtype=np.float64
        ),
        "margin": np.asarray(
            evidence["margin"][keep], dtype=np.float64
        ),
        "weighted": np.asarray(
            evidence["weighted"][keep], dtype=np.float64
        ),
        "top1": np.asarray(evidence["top1"][keep], dtype=np.float64),
    }
    fractions = [
        float(item)
        for item in str(args.fractions).split(",")
        if item.strip()
    ]
    grid = {}
    for name in [
        item.strip()
        for item in str(args.features).split(",")
        if item.strip()
    ]:
        score = feature_arrays[name]
        entries = []
        for fraction in fractions:
            threshold = float(np.quantile(score, 1.0 - fraction))
            mask = score >= threshold
            if int(mask.sum()) < int(args.min_applied):
                continue
            metrics = evaluate_mask(
                mask, deltas, base_metrics, base_ade, candidate_ade
            )
            metrics["feature"] = name
            metrics["fraction"] = fraction
            metrics["threshold"] = round(threshold, 6)
            entries.append(metrics)
        entries.sort(key=lambda item: item["full_pdms_delta"], reverse=True)
        grid[name] = entries
        log(
            f"feature={name} best fraction={entries[0]['fraction']} "
            f"applied={entries[0]['applied']} "
            f"delta={entries[0]['full_pdms_delta']:+.6f} "
            f"se={entries[0]['full_pdms_se']:.6f}"
        )
    feasible = []
    for name, entries in grid.items():
        for entry in entries:
            if (
                entry["nc_losses"] <= int(args.max_safety_losses)
                and entry["dac_losses"] <= int(args.max_safety_losses)
                and entry["ttc_losses"] <= int(args.max_safety_losses)
            ):
                feasible.append(entry)
    feasible.sort(key=lambda item: item["full_pdms_delta"], reverse=True)
    summary = {
        "scored": len(keep),
        "full_candidate_pdms_delta": round(
            float(deltas["pdms"].mean()), 6
        ),
        "full_candidate_ade_gain": round(
            float((base_ade - candidate_ade).mean()), 5
        ),
        "grid": grid,
        "best": feasible[0] if feasible else None,
        "top": feasible[:20],
    }
    save_json(
        os.path.join(args.out, "gate_calibration.json"),
        summary,
    )
    log(json.dumps(summary["best"], indent=1))


if __name__ == "__main__":
    main()
