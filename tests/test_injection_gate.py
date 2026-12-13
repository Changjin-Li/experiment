import pytest

torch = pytest.importorskip("torch")

from dcrm.rollout.video import sigma_schedule
from dcrm.rfwm.injection.gate import SchemaGate, memory_initial_state


class _Scheduler:
    shift = 5.0
    num_train_timesteps = 1000


class _Model:
    infer_video_scheduler = _Scheduler()


def test_gate_output_shapes_and_zero_init_delta():
    gate = SchemaGate(n_features=10, channels=4, rank=4, grid=(2, 3))
    out = gate(torch.zeros(2, 10), latent_shape=(4, 3, 8, 12))
    assert out["delta"].shape == (2, 4, 3, 8, 12)
    assert torch.allclose(out["delta"], torch.zeros_like(out["delta"]))
    assert out["strength"].shape == (2,)
    assert bool((out["strength"] > 0).all() and (out["strength"] < 1).all())


def test_strength_is_inverse_variance_of_log_s2():
    gate = SchemaGate(n_features=10)
    with torch.no_grad():
        gate.strength_head.weight.zero_()
        gate.strength_head.bias.zero_()
    out = gate(torch.zeros(3, 10))
    assert torch.allclose(out["log_s2"], torch.zeros(3))
    assert torch.allclose(out["strength"], torch.full((3,), 0.5))


def test_memory_initial_state_is_convex_and_pins_frame_zero():
    memory = torch.ones(1, 4, 3, 2, 2)
    delta = torch.zeros_like(memory)
    noise = torch.zeros_like(memory)
    first = torch.full((1, 4, 1, 2, 2), 7.0)
    state = memory_initial_state(
        memory, delta, torch.ones(1), first, noise
    )
    assert torch.allclose(state[:, :, 1:], memory[:, :, 1:])
    assert torch.allclose(state[:, :, 0:1], first)
    state = memory_initial_state(
        memory, delta, torch.zeros(1), first, noise
    )
    assert torch.allclose(state[:, :, 1:], noise[:, :, 1:])


def test_sigma_schedule_starts_at_requested_level():
    device, dtype = torch.device("cpu"), torch.float32
    sigmas, timesteps, deltas = sigma_schedule(_Model(), 0.5, 4, device, dtype)
    assert sigmas.shape == (4,)
    assert timesteps.shape == (4,)
    assert deltas.shape == (4,)
    assert sigmas[0].item() == pytest.approx(0.5, abs=1e-5)
    assert bool((deltas < 0).all())
    assert timesteps[0].item() == pytest.approx(500.0, abs=1e-2)


def test_full_noise_schedule_matches_the_base_model_grid():
    sigmas, _, _ = sigma_schedule(_Model(), 1.0, 3, torch.device("cpu"), torch.float32)
    assert sigmas[0].item() == pytest.approx(1.0, abs=1e-6)
    assert sigmas[-1].item() > 0.0
