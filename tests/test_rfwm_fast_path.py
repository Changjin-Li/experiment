import numpy as np
import pytest

from dcrm.rfwm.rollout.fast_path import estimate_speedup, fast_rollout
from dcrm.rfwm.rollout.prototype_init import add_noise, warm_start


def test_add_noise_identity_at_zero():
    x = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    assert np.allclose(add_noise(x, 0.0), x)


def test_suffix_schedule_starts_at_the_requested_sigma():
    torch = pytest.importorskip("torch")
    from dcrm.rollout.kv import suffix_schedule

    class Scheduler:
        num_train_timesteps = 1000

        def build_inference_schedule(self, num_inference_steps, device, dtype, shift_override=None):
            levels = torch.linspace(1.0, 0.0, num_inference_steps + 1)[:-1] * 1000.0
            deltas = torch.full((num_inference_steps,), -1000.0 / num_inference_steps)
            return levels.to(dtype=dtype), deltas.to(dtype=dtype)

    steps, deltas = suffix_schedule(Scheduler(), 10, 0.4, torch.device("cpu"), torch.float32)
    assert len(steps) == 4
    assert float(steps[0]) == pytest.approx(400.0)
    assert float(steps[-1]) == pytest.approx(100.0)
    assert float(deltas.sum()) == pytest.approx(-0.4, abs=1e-6)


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
