import numpy as np

from dcrm.rfwm.decision.memory_policy import MemoryPolicy


def _sample(cv, target, exposure, mean_res=None):
    cv = np.asarray(cv, dtype=np.float32).ravel()
    residual = np.zeros(16, dtype=np.float32) if mean_res is None else np.asarray(mean_res, dtype=np.float32).ravel()
    return {
        "cv": cv,
        "target": np.asarray(target, dtype=np.float32).ravel(),
        "mean_res": residual,
        "std_res": np.zeros(16, dtype=np.float32),
        "mode": np.zeros(16, dtype=np.float32),
        "speed": 5.0,
        "accel": 0.0,
        "n_mem": 3.0,
        "log_dt": 1.0,
        "pose_dpos": 1.0,
        "pose_dyaw": 0.05,
        "mode_prob": 0.6,
        "mode_spread": 0.5,
        "exposure": exposure,
        "has_memory": True,
        "command": np.zeros(4, dtype=np.float32),
    }


def test_policy_beats_constant_velocity_on_helpful_memory():
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(200):
        cv = rng.normal(size=16).astype(np.float32)
        residual = 0.3 * cv
        target = cv + residual + rng.normal(scale=0.05, size=16).astype(np.float32)
        samples.append(_sample(cv, target, exposure=5, mean_res=residual))
    policy = MemoryPolicy().fit(samples)
    pred = policy.predict(samples)
    target = np.stack([s["target"] for s in samples])
    cv = np.stack([s["cv"] for s in samples])
    assert np.linalg.norm(pred - target, axis=1).mean() < np.linalg.norm(cv - target, axis=1).mean()


def test_low_exposure_falls_back_to_constant_velocity():
    rng = np.random.default_rng(1)
    train = []
    for _ in range(50):
        cv = rng.normal(size=16).astype(np.float32)
        train.append(_sample(cv, cv + rng.normal(scale=0.1, size=16), exposure=5))
    policy = MemoryPolicy().fit(train)
    cv = np.full(16, 2.0, dtype=np.float32)
    pred = policy.predict([_sample(cv, cv * 3, exposure=1)])
    assert np.allclose(pred[0], cv)


def test_predict_trajectories_shape():
    samples = [_sample(np.zeros(16), np.zeros(16), exposure=4) for _ in range(3)]
    policy = MemoryPolicy().fit(samples)
    trajs = policy.predict_trajectories(samples)
    assert len(trajs) == 3
    assert all(t.shape == (8, 2) for t in trajs)
