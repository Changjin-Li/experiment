import numpy as np

from dcrm.rfwm.injection.features import (
    ACTION_FEATURE_NAMES,
    FEATURE_NAMES,
    action_feature_vector,
    cosine,
    feature_vector,
    normalize_features,
    place_consistency,
    pose_residual,
    speed_ratio,
)


def test_action_feature_vector_matches_names():
    vector = action_feature_vector(
        dpos=0.15,
        dyaw=0.05,
        log_ratio=0.3,
        gap_seconds=2 * 86400.0,
        exposures=4,
        target_speed=6.0,
        command_match=True,
    )
    assert vector.shape == (len(ACTION_FEATURE_NAMES),)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert vector[0] == np.float32(0.15)
    assert vector[5] == np.float32(0.6)
    assert vector[6] == 1.0


def test_feature_vector_matches_names():
    vector = feature_vector(
        cos_mem_cur=0.7,
        dpos=0.15,
        dyaw=0.05,
        log_ratio=0.3,
        gap_seconds=2 * 86400.0,
        exposures=4,
        kappa=0.8,
        target_speed=6.0,
        command_match=True,
    )
    assert vector.shape == (len(FEATURE_NAMES),)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()
    assert vector[0] == np.float32(0.7)
    assert vector[7] == np.float32(0.6)
    assert vector[8] == 1.0


def test_pose_residual_is_zero_for_identical_pose():
    pose = np.array([10.0, 20.0, 0.3])
    dpos, dyaw = pose_residual(pose, pose)
    assert abs(dpos) < 1e-9
    assert abs(dyaw) < 1e-9


def test_pose_residual_measures_forward_offset():
    target = np.array([0.0, 0.0, 0.0])
    memory = np.array([10.0, 0.0, 0.0])
    dpos, dyaw = pose_residual(memory, target)
    assert np.isclose(dpos, 1.0)
    assert np.isclose(dyaw, 0.0)


def test_speed_ratio_is_logarithmic_and_clipped():
    assert np.isclose(speed_ratio(10.0, 5.0), np.log(2.0))
    assert np.isclose(speed_ratio(100.0, 1.0), np.log(5.0))
    assert np.isclose(speed_ratio(0.01, 10.0), np.log(0.2))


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
