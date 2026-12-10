"""Split-conformal helpers for the familiarity gate.

The gate is only allowed to take the fast path when, with probability at least
``1 - delta``, the fast-path error does not exceed the slow-path error by more
than ``epsilon``.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def conformal_quantile(scores: Sequence[float], delta: float) -> float:
    """Finite-sample conformal quantile of ``scores`` at level ``1 - delta``."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - delta)))
    if k > n:
        return float("inf")
    return float(s[k - 1])


def split_conformal_threshold(
    fast_errors: Sequence[float],
    slow_errors: Sequence[float],
    delta: float = 0.1,
    epsilon: float = 0.05,
) -> float:
    """Threshold on ``E_fast - E_slow - epsilon`` for safe fast-path use."""
    deltas = np.asarray(fast_errors, dtype=np.float64) - np.asarray(slow_errors, dtype=np.float64) - epsilon
    return conformal_quantile(deltas, delta)


def empirical_coverage(scores: Sequence[float], threshold: float) -> float:
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return 0.0
    return float((s <= threshold).mean())


def risk_control_threshold(losses: Sequence[float], delta: float = 0.1) -> float:
    """Largest threshold with empirical risk <= delta (conservative quantile)."""
    return conformal_quantile(losses, delta)
