import numpy as np

from dcrm.rfwm.familiarity.conformal import (
    conformal_quantile,
    empirical_coverage,
    split_conformal_threshold,
)
from dcrm.rfwm.familiarity.gate import LogisticGate


def test_conformal_quantile_finite_sample():
    scores = np.arange(1, 11, dtype=float)
    assert conformal_quantile(scores, delta=0.1) == 10.0


def test_split_conformal_threshold_and_coverage():
    fast = np.array([1.0, 1.0, 1.1])
    slow = np.array([1.0, 1.0, 1.0])
    thr = split_conformal_threshold(fast, slow, delta=0.1, epsilon=0.05)
    deltas = fast - slow - 0.05
    assert empirical_coverage(deltas, thr) >= 2 / 3


def test_logistic_gate_separable():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    gate = LogisticGate(lr=0.5, epochs=1000).fit(X, y)
    proba = gate.predict_proba(X)
    assert proba[2] > 0.5 and proba[3] > 0.5
    assert proba[0] < 0.5 and proba[1] < 0.5


def test_logistic_gate_constant_feature_is_finite():
    X = np.array([[0.0, 3.0], [0.0, 4.0], [0.0, 5.0], [0.0, 6.0]])
    y = np.array([0, 0, 1, 1])
    gate = LogisticGate(lr=0.5, epochs=200).fit(X, y)
    proba = gate.predict_proba(X)
    assert np.all(np.isfinite(proba))
    assert np.all((proba >= 0.0) & (proba <= 1.0))
