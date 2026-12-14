import pytest

torch = pytest.importorskip("torch")

from dcrm.rollout.video import memory_guidance, sigma_schedule
from dcrm.rfwm.injection.gate import SchemaGate, memory_initial_state, preference_loss


class _Scheduler:
    shift = 5.0
    num_train_timesteps = 1000


class _Model:
    infer_video_scheduler = _Scheduler()


def test_gate_output_shapes_and_zero_init_delta():
    gate = SchemaGate(n_features=9, channels=4, rank=4, grid=(2, 3))
    out = gate(torch.zeros(2, 9), latent_shape=(4, 3, 8, 12))
    assert out["delta"].shape == (2, 4, 3, 8, 12)
    assert torch.allclose(out["delta"], torch.zeros_like(out["delta"]))
    assert out["strength"].shape == (2,)
    assert bool((out["strength"] > 0).all() and (out["strength"] < 1).all())


def test_strength_is_inverse_variance_weight_and_starts_at_init():
    gate = SchemaGate(n_features=9, init_strength=0.2)
    with torch.no_grad():
        gate.mem_head.weight.zero_()
        gate.base_head.weight.zero_()
    out = gate(torch.zeros(3, 9))
    assert torch.allclose(out["strength"], torch.full((3,), 0.2), atol=1e-6)
    # lambda = sigmoid(log var base - log var mem)
    with torch.no_grad():
        gate.mem_head.bias.fill_(-1.0)
        gate.base_head.bias.fill_(-1.0)
    out = gate(torch.zeros(1, 9))
    expected = torch.sigmoid(torch.tensor(-1.0) - torch.tensor(-1.0))
    assert torch.allclose(out["strength"], expected.reshape(1), atol=1e-6)


def test_strength_is_bounded():
    gate = SchemaGate(n_features=9)
    with torch.no_grad():
        gate.mem_head.weight.zero_()
        gate.base_head.weight.zero_()
        gate.mem_head.bias.fill_(-50.0)
        gate.base_head.bias.fill_(50.0)
    assert float(gate(torch.zeros(1, 9))["strength"]) <= gate.LAMBDA_MAX + 1e-6
    with torch.no_grad():
        gate.mem_head.bias.fill_(50.0)
        gate.base_head.bias.fill_(-50.0)
    assert float(gate(torch.zeros(1, 9))["strength"]) >= gate.LAMBDA_MIN - 1e-6


def test_memory_initial_state_is_convex_and_pins_frame_zero():
    memory = torch.ones(1, 4, 3, 2, 2)
    delta = torch.zeros_like(memory)
    noise = torch.zeros_like(memory)
    first = torch.full((1, 4, 1, 2, 2), 7.0)
    state = memory_initial_state(memory, delta, torch.ones(1), first, noise)
    assert torch.allclose(state[:, :, 1:], memory[:, :, 1:])
    assert torch.allclose(state[:, :, 0:1], first)
    state = memory_initial_state(memory, delta, torch.zeros(1), first, noise)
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


def test_memory_guidance_mixes_at_the_current_noise_level():
    memory = torch.ones(1, 4, 3, 2, 2)
    noise = torch.zeros_like(memory)
    state = torch.zeros_like(memory)
    # weight 0 leaves the integrator's state untouched
    assert torch.allclose(memory_guidance(memory, noise, 0.0)(state, 0.0, 0), state)
    # weight 1 replaces it by the target estimate
    assert torch.allclose(memory_guidance(memory, noise, 1.0)(state, 0.0, 0), memory)
    assert torch.allclose(
        memory_guidance(memory, noise, 1.0)(state, 0.5, 0), 0.5 * memory
    )
    # half weight moves half way towards the target
    mixed = memory_guidance(memory, noise, 0.5)(state, 0.0, 0)
    assert torch.allclose(mixed, 0.5 * memory)


def test_preference_loss_penalises_the_wrong_side_of_the_pair():
    # the high label won the pair, so a strength below the low label is penalised
    low_ok = preference_loss(
        torch.tensor([0.3]), torch.tensor([0.5]), torch.tensor([0.2]), 0.1, 0.4
    )
    too_low = preference_loss(
        torch.tensor([0.05]), torch.tensor([0.5]), torch.tensor([0.2]), 0.1, 0.4
    )
    assert float(low_ok) == 0.0
    assert float(too_low) > 0.0
    # and the other way round when the low label won
    high_ok = preference_loss(
        torch.tensor([0.1]), torch.tensor([0.2]), torch.tensor([0.5]), 0.1, 0.4
    )
    too_high = preference_loss(
        torch.tensor([0.6]), torch.tensor([0.2]), torch.tensor([0.5]), 0.1, 0.4
    )
    assert float(high_ok) == 0.0
    assert float(too_high) > 0.0


def test_preference_loss_has_a_gradient_in_the_strength():
    strength = torch.tensor([0.05], requires_grad=True)
    loss = preference_loss(strength, torch.tensor([0.5]), torch.tensor([0.2]), 0.1, 0.4)
    loss.backward()
    # pushing the strength up reduces the loss
    assert float(strength.grad) < 0.0
