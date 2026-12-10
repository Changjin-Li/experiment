"""Risk-aware candidate ranking with place outcome statistics."""

from __future__ import annotations

import numpy as np


def cvar(scores, alpha: float = 0.1) -> float:
    """Mean of the worst ``alpha`` fraction (higher score is better)."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    if s.size == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * s.size)))
    return float(s[:k].mean())


def risk_adjusted_scores(
    mean_scores,
    outcome_var=None,
    hazard_risk=None,
    w_mean: float = 1.0,
    w_var: float = 0.5,
    w_hazard: float = 0.5,
) -> np.ndarray:
    score = np.asarray(mean_scores, dtype=np.float64)
    if outcome_var is not None:
        score = score - w_var * np.sqrt(np.clip(np.asarray(outcome_var, dtype=np.float64), 0.0, None))
    if hazard_risk is not None:
        score = score - w_hazard * np.asarray(hazard_risk, dtype=np.float64)
    return score


def rank_candidates(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    return np.argsort(-s)
