"""Pure analysis helpers for conditional memory redundancy diagnostics."""

from __future__ import annotations

import math

import numpy as np


def paired_summary(
    reference,
    treatment,
    *,
    lower_is_better: bool = True,
) -> dict:
    """Paired delta statistics between reference and treatment metrics."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    treat = np.asarray(treatment, dtype=np.float64).reshape(-1)
    if ref.shape != treat.shape:
        raise ValueError(
            f"reference shape {ref.shape} != treatment shape {treat.shape}"
        )
    count = int(ref.size)
    if count == 0:
        return {
            "n": 0,
            "delta": 0.0,
            "se": 0.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "reference": 0.0,
            "treatment": 0.0,
        }
    diff = treat - ref
    if lower_is_better:
        wins = int(np.sum(diff < -1e-12))
        losses = int(np.sum(diff > 1e-12))
    else:
        wins = int(np.sum(diff > 1e-12))
        losses = int(np.sum(diff < -1e-12))
    ties = count - wins - losses
    se = (
        float(np.std(diff, ddof=1) / math.sqrt(count))
        if count > 1
        else 0.0
    )
    return {
        "n": count,
        "delta": float(diff.mean()),
        "se": se,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "reference": float(ref.mean()),
        "treatment": float(treat.mean()),
    }


def _rank_bins(scores: np.ndarray, bins: int) -> list[np.ndarray]:
    count = int(scores.shape[0])
    bins = max(min(int(bins), max(count, 1)), 1)
    order = np.argsort(scores, kind="stable")
    edges = np.linspace(0, count, bins + 1, dtype=int)
    groups = []
    for index in range(bins):
        start, stop = int(edges[index]), int(edges[index + 1])
        if stop > start:
            groups.append(order[start:stop])
    return groups


def stratified_paired_summary(
    scores,
    reference,
    treatment,
    *,
    bins: int = 4,
    lower_is_better: bool = True,
) -> list[dict]:
    """Summarize paired deltas across equal-count score quantile strata."""
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    treat = np.asarray(treatment, dtype=np.float64).reshape(-1)
    if score_array.shape != ref.shape or ref.shape != treat.shape:
        raise ValueError("scores, reference and treatment must align")
    rows = []
    for index, indices in enumerate(_rank_bins(score_array, bins)):
        summary = paired_summary(
            ref[indices],
            treat[indices],
            lower_is_better=lower_is_better,
        )
        summary.update(
            {
                "bin": index,
                "count": int(indices.size),
                "score_min": float(score_array[indices].min()),
                "score_max": float(score_array[indices].max()),
                "score_mean": float(score_array[indices].mean()),
            }
        )
        rows.append(summary)
    return rows


def coverage_frontier(
    scores,
    off_metrics,
    on_metrics,
    *,
    coverages: tuple[float, ...] | list[float] = (
        1.0,
        0.75,
        0.5,
        0.25,
        0.0,
    ),
    lower_is_better: bool = True,
) -> dict:
    """Evaluate memory-usage coverage by selecting top-scored scenes.

    This is an analysis of the learned gate ranking: scenes in the covered
    fraction use memory-conditioned predictions and the rest use the frozen
    baseline, without changing the trained gate or introducing a manual
    decision threshold.
    """
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    off = np.asarray(off_metrics, dtype=np.float64).reshape(-1)
    on = np.asarray(on_metrics, dtype=np.float64).reshape(-1)
    if score_array.shape != off.shape or off.shape != on.shape:
        raise ValueError("scores, off and on metrics must align")
    count = int(score_array.size)
    if count == 0:
        return {"coverages": [], "off_mean": 0.0, "on_mean": 0.0}
    order = np.argsort(-score_array, kind="stable")
    rows = []
    for coverage in coverages:
        fraction = min(max(float(coverage), 0.0), 1.0)
        selected_count = int(round(fraction * count))
        selected = np.zeros(count, dtype=bool)
        if selected_count > 0:
            selected[order[:selected_count]] = True
        metrics = np.where(selected, on, off)
        summary = paired_summary(
            off,
            metrics,
            lower_is_better=lower_is_better,
        )
        summary.update(
            {
                "coverage": float(fraction),
                "selected_count": int(selected_count),
                "score_mean_selected": (
                    float(score_array[selected].mean())
                    if selected.any()
                    else 0.0
                ),
                "metric_mean": float(metrics.mean()),
            }
        )
        rows.append(summary)
    return {
        "coverages": rows,
        "off_mean": float(off.mean()),
        "on_mean": float(on.mean()),
    }
