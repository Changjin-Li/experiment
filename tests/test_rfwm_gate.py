import numpy as np
import pytest

from dcrm.rfwm.familiarity.conformal import (
    conformal_quantile,
    empirical_coverage,
    split_conformal_threshold,
)
from dcrm.rfwm.familiarity.gate import AlphaGate, BiasGate, LogisticGate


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


def test_alpha_gate_outputs_probabilities():
    gate = AlphaGate(
        w=np.array([2.0, -1.0]),
        b=0.0,
        mean=np.zeros(2),
        std=np.ones(2),
        steps=10,
    )
    alpha = gate.predict_alpha(np.array([[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0]]))
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0
    assert alpha[1] > alpha[0] > alpha[2]


def test_alpha_gate_handles_constant_features_and_roundtrip(tmp_path):
    gate = AlphaGate(
        w=np.array([1.0, 0.0]),
        b=-1.0,
        mean=np.zeros(2),
        std=np.ones(2),
        steps=10,
    )
    alpha = gate.predict_alpha(np.array([[3.0, 5.0], [3.0, 5.0]]))
    assert np.all(np.isfinite(alpha))
    path = tmp_path / "alpha.npz"
    gate.save(str(path))
    loaded = AlphaGate.load(str(path))
    assert np.allclose(loaded.predict_alpha(np.array([[1.0, 1.0]])), gate.predict_alpha(np.array([[1.0, 1.0]])))
    assert loaded.steps == 10


def test_logit_normal_reinforce_gradient_is_nonzero():
    torch = pytest.importorskip("torch")
    mu = torch.zeros(1, requires_grad=True)
    sigma = 0.8
    z = mu + sigma * torch.randn(1)
    logp = torch.distributions.Normal(mu, sigma).log_prob(z.detach())
    loss = -logp.sum()
    loss.backward()
    assert mu.grad is not None
    assert float(mu.grad.abs().sum()) > 0.0


def test_alpha_gate_rejects_other_gate_files(tmp_path):
    path = tmp_path / "video_gate.npz"
    np.savez(
        path,
        kind=np.array(["video_bias"]),
        w=np.zeros(2),
        b=np.array([0.0]),
        mean=np.zeros(2),
        std=np.ones(2),
    )
    with pytest.raises(ValueError):
        AlphaGate.load(str(path))


def test_bias_gate_roundtrip_and_scaling(tmp_path):
    gate = BiasGate(
        w=np.array([2.0, 0.0]),
        b=-3.0,
        mean=np.zeros(2),
        std=np.ones(2),
    )
    bias = gate.predict_bias(np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert bias[1] > bias[0]
    path = tmp_path / "video_gate.npz"
    gate.save(str(path))
    loaded = BiasGate.load(str(path))
    assert np.allclose(loaded.predict_bias(np.array([[1.0, 1.0]])), [-1.0])
    with pytest.raises(ValueError):
        AlphaGate.load(str(path))
