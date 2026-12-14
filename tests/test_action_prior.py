import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dcrm.rollout.action import denormalize_action, normalize_poses


def test_normalisation_matches_the_dataset_bounds():
    poses = np.array([[0.0, 0.0, 0.0], [10.0, -5.0, 0.2]], dtype=np.float64)
    action = normalize_poses(poses)
    # norm_odo: 2 * (value + bias) / range - 1
    assert np.isclose(action[0, 0], 2 * (0.0 + 1.57) / 66.74 - 1)
    assert np.isclose(action[1, 1], 2 * (-5.0 + 19.68) / 42.0 - 1)
    assert np.isclose(action[1, 2], 2 * (0.2 + 1.67) / 3.53 - 1)


def test_denormalise_inverts_normalise():
    rng = np.random.default_rng(0)
    poses = np.stack(
        [
            rng.uniform(-1.0, 40.0, size=8),
            rng.uniform(-15.0, 15.0, size=8),
            rng.uniform(-1.0, 1.0, size=8),
        ],
        axis=-1,
    )
    recovered = denormalize_action(normalize_poses(poses))
    assert np.allclose(recovered, poses, atol=1e-5)


def test_gate_without_correction_head():
    from dcrm.rfwm.injection.gate import SchemaGate

    gate = SchemaGate(n_features=7, hidden=32, rank=0)
    out = gate(torch.zeros(2, 7))
    assert set(out) == {"log_var_mem", "log_var_base", "strength"}
    assert out["strength"].shape == (2,)
    with pytest.raises(ValueError):
        gate.refinement(torch.zeros(2, 32), (1, 2, 2))
