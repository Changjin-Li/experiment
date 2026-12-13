import numpy as np

from dcrm.rfwm.injection.features import (
    FEATURE_NAMES,
    cosine,
    feature_vector,
    normalize_features,
    place_consistency,
)


def test_feature_vector_matches_names():
    vector = feature_vector(
        exposures=4,
        n_logs=3,
        kappa=0.8,
        retrieval_sim=0.7,
        gap_seconds=2 * 86400.0,
        same_log=False,
        command_match=True,
        memory_speed=8.0,
        target_speed=6.0,
    )
    assert vector.shape == (len(FEATURE_NAMES),)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert vector[0] == np.float32(np.log1p(4))
    assert vector[5] == 0.0
    assert vector[6] == 1.0
    assert np.isclose(vector[7], 0.2)


def test_place_consistency_ignores_single_visit():
    assert place_consistency([np.ones(4)]) == 1.0


def test_place_consistency_is_monotone():
    base = np.array([1.0, 0.0, 0.0, 0.0])
    close = place_consistency([base, base * 0.9])
    far = place_consistency([base, np.array([0.0, 1.0, 0.0, 0.0])])
    assert close > far


def test_cosine_handles_zero_vector():
    assert cosine(np.zeros(3), np.ones(3)) == 0.0


def test_normalize_features_uses_training_statistics():
    features = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    normalized = normalize_features(features, mean, std)
    assert np.allclose(normalized.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(normalized.std(axis=0), 1.0, atol=1e-6)
