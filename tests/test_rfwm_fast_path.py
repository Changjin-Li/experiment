import numpy as np

from dcrm.rfwm.rollout.fast_path import estimate_speedup, fast_rollout
from dcrm.rfwm.rollout.prototype_init import add_noise, warm_start


def test_add_noise_identity_at_zero():
    x = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    assert np.allclose(add_noise(x, 0.0), x)


def test_warm_start_pins_first_frame():
    proto = np.ones((2, 3, 2, 2), dtype=np.float32)
    first = np.zeros((2, 2, 2), dtype=np.float32)
    out = warm_start(proto, first, t0=0.0)
    assert out.shape == proto.shape
    assert np.allclose(out[:, 0], 0.0)
    assert np.allclose(out[:, 1:], 1.0)


def test_fast_rollout_calls_denoiser():
    calls = {}

    def denoise(z, t0, steps, **kwargs):
        calls.update(t0=t0, steps=steps, kwargs=kwargs)
        return z

    proto = np.ones((2, 3, 2, 2), dtype=np.float32)
    first = np.zeros((2, 2, 2), dtype=np.float32)
    out = fast_rollout(denoise, proto, first, t0=0.3, steps=4, seed=0)
    assert calls["t0"] == 0.3 and calls["steps"] == 4
    assert out.shape == proto.shape


def test_estimate_speedup():
    assert estimate_speedup(20, 4) == 5.0
