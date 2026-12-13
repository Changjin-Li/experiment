import numpy as np

from dcrm.rfwm.familiarity.conformal import (
    conformal_quantile,
    empirical_coverage,
    split_conformal_threshold,
)


def test_conformal_quantile_finite_sample():
    scores = np.arange(1, 11, dtype=float)
    assert conformal_quantile(scores, delta=0.1) == 10.0


def test_split_conformal_threshold_and_coverage():
    fast = np.array([1.0, 1.0, 1.1])
    slow = np.array([1.0, 1.0, 1.0])
    thr = split_conformal_threshold(fast, slow, delta=0.1, epsilon=0.05)
    deltas = fast - slow - 0.05
    assert empirical_coverage(deltas, thr) >= 2 / 3
