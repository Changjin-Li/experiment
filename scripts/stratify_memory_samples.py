"""Reliability stratification of dense memory-injection training samples.

The dense trainval caches mix well-observed, aligned memories with noisy ones.
This script scores every action-refiner cache sample and every video adapter
pair with the reliability signals reported at retrieval time (gate quality,
geometry/retrieval confidence, static-memory reliability and coverage, frame
confidence and query-memory alignment), writes a high-reliability subset for
both modalities, and records tier statistics so the filtering is reproducible
from a YAML preset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import BEHAVIOR_FEATURE_DIM
from memwam.injection.action_refiner import BASE_METADATA_DIM, LATENT_FEATURE_DIM

SIDECAR_DIM = 5
CONFIDENCE_DIM = 9
BEHAVIOR_CONSISTENCY_INDEX = 9
ACTION_COMPONENTS = (
    "quality",
    "sidecar_mean_reliability",
    "sidecar_coverage",
    "sidecar_applied",
    "retrieval_score",
    "geometry_score",
    "segment_reliability",
    "progress_confidence",
    "appearance_score",
    "n_valid_visits",
    "dpos",
    "dyaw",
    "speed_ratio",
    "consistency",
)
PAIR_COMPONENTS = (
    "retrieval_score",
    "geometry_score",
    "segment_reliability",
    "progress_confidence",
    "appearance_score",
    "n_valid_visits",
    "dpos",
    "dyaw",
    "speed_ratio",
    "frame_confidence",
    "clip_mean_reliability",
    "clip_coverage",
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _summary_stats(values: np.ndarray) -> dict:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {}
    return {
        "mean": round(float(array.mean()), 5),
        "min": round(float(array.min()), 5),
        "p10": round(float(np.quantile(array, 0.10)), 5),
        "p50": round(float(np.quantile(array, 0.50)), 5),
        "p90": round(float(np.quantile(array, 0.90)), 5),
        "max": round(float(array.max()), 5),
    }


def _tier_report(components: dict[str, np.ndarray], mask: np.ndarray) -> dict:
    total = int(mask.size)
    kept = int(mask.sum())
    report = {
        "total": total,
        "kept": kept,
        "fraction": round(float(kept / max(total, 1)), 4),
        "all": {
            name: _summary_stats(values) for name, values in components.items()
        },
        "kept_stats": {
            name: _summary_stats(values[mask]) for name, values in components.items()
        },
    }
    return report


def action_reliability_components(data) -> dict[str, np.ndarray]:
    """Recover reliability signals from an action-refiner feature cache."""
    features = np.asarray(data["features"], dtype=np.float32)
    minimum_dim = LATENT_FEATURE_DIM + BASE_METADATA_DIM + BEHAVIOR_FEATURE_DIM
    if features.ndim != 2 or features.shape[1] < minimum_dim:
        raise ValueError(
            f"action cache feature shape {features.shape} does not contain "
            f"behaviour metadata (expected at least {minimum_dim} columns)"
        )
    metadata = features[:, LATENT_FEATURE_DIM:]
    sidecar = metadata[:, :SIDECAR_DIM]
    confidence = metadata[:, SIDECAR_DIM : SIDECAR_DIM + CONFIDENCE_DIM]
    behavior = metadata[
        :, BASE_METADATA_DIM : BASE_METADATA_DIM + BEHAVIOR_FEATURE_DIM
    ]
    return {
        "quality": np.asarray(data["quality"], dtype=np.float32),
        "sidecar_mean_reliability": sidecar[:, 0],
        "sidecar_coverage": sidecar[:, 1],
        "sidecar_applied": sidecar[:, 4],
        "retrieval_score": confidence[:, 0],
        "geometry_score": confidence[:, 1],
        "segment_reliability": confidence[:, 2],
        "progress_confidence": confidence[:, 3],
        "appearance_score": confidence[:, 5],
        "n_valid_visits": confidence[:, 4] * 24.0,
        "dpos": confidence[:, 6] * 2.0,
        "dyaw": confidence[:, 7] * 0.15,
        "speed_ratio": confidence[:, 8] * 2.0,
        "consistency": behavior[:, BEHAVIOR_CONSISTENCY_INDEX],
    }


def action_high_mask(components: dict[str, np.ndarray], args) -> np.ndarray:
    """Boolean mask of high-reliability action-refiner training samples."""
    mask = (
        (components["quality"] >= args.action_min_quality)
        & (
            components["retrieval_score"]
            >= args.action_min_retrieval_score
        )
        & (
            components["geometry_score"]
            >= args.action_min_geometry_score
        )
        & (
            components["segment_reliability"]
            >= args.action_min_segment_reliability
        )
        & (
            components["sidecar_mean_reliability"]
            >= args.action_min_sidecar_reliability
        )
        & (
            components["appearance_score"]
            >= args.action_min_appearance_score
        )
        & (components["dpos"] <= args.action_max_dpos)
        & (np.abs(components["dyaw"]) <= args.action_max_dyaw)
        & (components["speed_ratio"] >= args.action_speed_ratio_min)
        & (components["speed_ratio"] <= args.action_speed_ratio_max)
        & (components["n_valid_visits"] >= args.action_min_valid_visits)
        & (components["consistency"] >= args.action_min_consistency)
    )
    if bool(args.action_require_sidecar_applied):
        mask = mask & (components["sidecar_applied"] >= 0.5)
    return mask


def filter_action_cache(args) -> dict | None:
    if not args.action_cache:
        return None
    data = np.load(args.action_cache, allow_pickle=True)
    arrays = {key: data[key] for key in data.files}
    components = action_reliability_components(arrays)
    mask = action_high_mask(components, args)
    kept = np.flatnonzero(mask)
    if kept.size == 0:
        raise RuntimeError("no action samples passed the reliability thresholds")
    out_dir = os.path.dirname(os.path.abspath(args.action_out))
    os.makedirs(out_dir, exist_ok=True)
    np.savez(
        args.action_out,
        **{key: value[kept] for key, value in arrays.items()},
    )
    report = _tier_report(
        {name: components[name] for name in ACTION_COMPONENTS}, mask
    )
    report["source"] = args.action_cache
    report["output"] = args.action_out
    report["thresholds"] = {
        key[7:]: value
        for key, value in vars(args).items()
        if key.startswith("action_") and key not in ("action_cache", "action_out", "action_summary")
    }
    if args.action_summary:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.action_summary)), exist_ok=True
        )
        save_json(args.action_summary, report, config=vars(args))
    log(
        f"action kept={report['kept']}/{report['total']} "
        f"({report['fraction']:.3f}) -> {args.action_out}"
    )
    return report


def _load_clip_reliability(path: str, cache: dict[str, tuple[float, float]]) -> tuple[float, float]:
    if path in cache:
        return cache[path]
    with np.load(path) as data:
        if "reliability" in data.files:
            reliability = np.asarray(data["reliability"], dtype=np.float32)
            value = (
                float(reliability.mean()),
                float((reliability > 0.05).mean()),
            )
        else:
            value = (1.0, 1.0)
    cache[path] = value
    return value


def pairs_reliability_components(records: list[dict]) -> dict[str, np.ndarray]:
    """Collect retrieval, alignment and fused-clip reliability for pairs."""
    count = len(records)
    keys = (
        "retrieval_score",
        "geometry_score",
        "segment_reliability",
        "progress_confidence",
        "appearance_score",
        "n_valid_visits",
        "dpos",
        "dyaw",
        "speed_ratio",
    )
    defaults = {
        "retrieval_score": 0.0,
        "geometry_score": 0.0,
        "segment_reliability": 0.0,
        "progress_confidence": 0.0,
        "appearance_score": 0.0,
        "n_valid_visits": 0.0,
        "dpos": 0.0,
        "dyaw": 0.0,
        "speed_ratio": 1.0,
    }
    arrays = {name: np.zeros(count, dtype=np.float32) for name in keys}
    arrays["frame_confidence"] = np.zeros(count, dtype=np.float32)
    arrays["clip_mean_reliability"] = np.zeros(count, dtype=np.float32)
    arrays["clip_coverage"] = np.zeros(count, dtype=np.float32)
    clip_cache: dict[str, tuple[float, float]] = {}
    for index, record in enumerate(records):
        confidence = record.get("confidence", {})
        for name in keys:
            value = confidence.get(name)
            arrays[name][index] = float(
                defaults[name] if value is None else value
            )
        frame_confidence = record.get("frame_confidence") or []
        arrays["frame_confidence"][index] = (
            float(np.mean(frame_confidence)) if frame_confidence else 1.0
        )
        mean_rel, coverage = _load_clip_reliability(
            record["memory_latent"], clip_cache
        )
        arrays["clip_mean_reliability"][index] = mean_rel
        arrays["clip_coverage"][index] = coverage
    return arrays


def pairs_high_mask(components: dict[str, np.ndarray], args) -> np.ndarray:
    """Boolean mask of high-reliability video injection training pairs."""
    return (
        (
            components["retrieval_score"]
            >= args.pairs_min_retrieval_score
        )
        & (
            components["geometry_score"]
            >= args.pairs_min_geometry_score
        )
        & (
            components["segment_reliability"]
            >= args.pairs_min_segment_reliability
        )
        & (
            components["progress_confidence"]
            >= args.pairs_min_progress_confidence
        )
        & (
            components["appearance_score"]
            >= args.pairs_min_appearance_score
        )
        & (components["dpos"] <= args.pairs_max_dpos)
        & (np.abs(components["dyaw"]) <= args.pairs_max_dyaw)
        & (components["speed_ratio"] >= args.pairs_speed_ratio_min)
        & (components["speed_ratio"] <= args.pairs_speed_ratio_max)
        & (
            components["frame_confidence"]
            >= args.pairs_min_frame_confidence
        )
        & (
            components["clip_mean_reliability"]
            >= args.pairs_min_clip_reliability
        )
        & (components["clip_coverage"] >= args.pairs_min_clip_coverage)
    )


def filter_pairs(args) -> dict | None:
    if not args.pairs:
        return None
    with open(args.pairs, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", [])
    if not records:
        raise RuntimeError(f"no records in {args.pairs}")
    log(f"pairs={len(records)} scanning fused-clip reliability")
    components = pairs_reliability_components(records)
    mask = pairs_high_mask(components, args)
    kept_records = [
        record for record, keep in zip(records, mask.tolist()) if keep
    ]
    if not kept_records:
        raise RuntimeError("no video pairs passed the reliability thresholds")
    report = _tier_report(
        {name: components[name] for name in PAIR_COMPONENTS}, mask
    )
    report["source"] = args.pairs
    report["output"] = args.pairs_out
    report["thresholds"] = {
        key[6:]: value
        for key, value in vars(args).items()
        if key.startswith("pairs_") and key not in ("pairs", "pairs_out", "pairs_summary")
    }
    filtered = dict(payload)
    filtered["records"] = kept_records
    stats = dict(payload.get("stats", {}))
    stats["records_before_reliability"] = len(records)
    stats["records"] = len(kept_records)
    filtered["stats"] = stats
    filtered["reliability_filter"] = {
        "kept": len(kept_records),
        "total": len(records),
        "fraction": report["fraction"],
        "thresholds": report["thresholds"],
    }
    out_dir = os.path.dirname(os.path.abspath(args.pairs_out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.pairs_out, "w", encoding="utf-8") as handle:
        json.dump(filtered, handle)
    if args.pairs_summary:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.pairs_summary)), exist_ok=True
        )
        save_json(args.pairs_summary, report, config=vars(args))
    log(
        f"pairs kept={report['kept']}/{report['total']} "
        f"({report['fraction']:.3f}) -> {args.pairs_out}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--action-cache", default="")
    parser.add_argument("--action-out", default="")
    parser.add_argument("--action-summary", default="")
    parser.add_argument("--action-min-quality", type=float, default=0.6)
    parser.add_argument("--action-min-retrieval-score", type=float, default=0.35)
    parser.add_argument("--action-min-geometry-score", type=float, default=0.8)
    parser.add_argument("--action-min-segment-reliability", type=float, default=0.55)
    parser.add_argument("--action-min-sidecar-reliability", type=float, default=0.45)
    parser.add_argument("--action-min-appearance-score", type=float, default=0.9)
    parser.add_argument("--action-max-dpos", type=float, default=0.6)
    parser.add_argument("--action-max-dyaw", type=float, default=0.06)
    parser.add_argument("--action-speed-ratio-min", type=float, default=0.75)
    parser.add_argument("--action-speed-ratio-max", type=float, default=1.3)
    parser.add_argument("--action-min-valid-visits", type=float, default=1.0)
    parser.add_argument("--action-min-consistency", type=float, default=0.65)
    parser.add_argument("--action-require-sidecar-applied", type=int, default=1)
    parser.add_argument("--pairs", default="")
    parser.add_argument("--pairs-out", default="")
    parser.add_argument("--pairs-summary", default="")
    parser.add_argument("--pairs-min-retrieval-score", type=float, default=0.35)
    parser.add_argument("--pairs-min-geometry-score", type=float, default=0.8)
    parser.add_argument("--pairs-min-segment-reliability", type=float, default=0.55)
    parser.add_argument("--pairs-min-progress-confidence", type=float, default=0.6)
    parser.add_argument("--pairs-min-appearance-score", type=float, default=0.9)
    parser.add_argument("--pairs-max-dpos", type=float, default=0.35)
    parser.add_argument("--pairs-max-dyaw", type=float, default=0.05)
    parser.add_argument("--pairs-speed-ratio-min", type=float, default=0.8)
    parser.add_argument("--pairs-speed-ratio-max", type=float, default=1.25)
    parser.add_argument("--pairs-min-frame-confidence", type=float, default=0.5)
    parser.add_argument("--pairs-min-clip-reliability", type=float, default=0.25)
    parser.add_argument("--pairs-min-clip-coverage", type=float, default=0.5)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    if not args.action_cache and not args.pairs:
        raise SystemExit("--action-cache or --pairs is required (directly or via --config)")
    if args.action_cache and not (args.action_out and args.action_summary):
        raise SystemExit("--action-out and --action-summary are required with --action-cache")
    if args.pairs and not (args.pairs_out and args.pairs_summary):
        raise SystemExit("--pairs-out and --pairs-summary are required with --pairs")

    filter_action_cache(args)
    filter_pairs(args)
    log("done")


if __name__ == "__main__":
    main()
