import pytest

torch = pytest.importorskip("torch")

from dcrm.rollout.video import sigma_schedule
from dcrm.rfwm.injection.delivery import build_guidance, guidance_weights
from dcrm.rfwm.injection.gate import SchemaGate, preference_loss
from dcrm.rfwm.injection.policy import PolicyGate, policy_gate_from_checkpoint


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


def test_budget_weights_retain_the_total_strength_over_all_steps():
    weights = guidance_weights(
        0.36,
        [0.9375, 0.8333, 0.625, 0.0],
        batch=2,
        device=torch.device("cpu"),
    )
    assert len(weights) == 4
    assert weights[0].shape == (2,)
    assert all(float(w[0]) == float(w[1]) for w in weights)
    retained = 1.0
    for weight in weights:
        retained *= 1.0 - float(weight[0])
    assert 1.0 - retained == pytest.approx(0.36, abs=1e-6)


def test_sigma_stop_excludes_low_noise_steps():
    weights = guidance_weights(
        0.36,
        [0.9375, 0.8333, 0.625, 0.0],
        sigma_stop=0.0,
    )
    assert float(weights[3][0]) == 0.0
    retained = 1.0
    for weight in weights[:3]:
        retained *= 1.0 - float(weight[0])
    assert 1.0 - retained == pytest.approx(0.36, abs=1e-6)


def test_constant_schedule_reproduces_per_step_weight_when_requested():
    weights = guidance_weights(
        0.3,
        [0.9375, 0.8333, 0.625, 0.0],
        schedule="constant",
        sigma_stop=-1.0,
    )
    assert [float(w[0]) for w in weights] == pytest.approx([0.3] * 4)


def test_guidance_is_noop_for_zero_strength():
    memory = torch.ones(1, 4, 3, 2, 2)
    noise = torch.zeros_like(memory)
    state = torch.randn_like(memory)
    zero = build_guidance(memory, noise, 0.0, [0.5, 0.0])
    assert torch.equal(zero(state, 0.5, 0), state)
    assert torch.equal(zero(state, 0.0, 1), state)
    guided = build_guidance(memory, noise, 1.0, [0.5, 0.0], sigma_stop=0.0)
    assert torch.allclose(guided(state, 0.5, 0), 0.5 * memory)
    assert torch.equal(guided(state, 0.0, 1), state)


def test_guidance_weights_reject_out_of_range_strength():
    with pytest.raises(ValueError):
        guidance_weights(1.5, [0.5])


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


def _policy_gate() -> PolicyGate:
    return PolicyGate(
        n_features=9,
        hidden=16,
        strengths=(0.0, 0.1, 0.3),
        rank=4,
        grid=(2, 3),
        channels=4,
    )


def test_policy_gate_abstains_by_default_and_selects_best_candidate():
    gate = _policy_gate()
    with torch.no_grad():
        gate.improvement_head.weight.zero_()
        gate.improvement_head.bias.zero_()
    out = gate(torch.zeros(2, 9), latent_shape=(4, 3, 8, 12))
    assert torch.allclose(out["strength"], torch.zeros(2))
    assert out["delta"].shape == (2, 4, 3, 8, 12)
    assert torch.allclose(out["delta"], torch.zeros_like(out["delta"]))
    with torch.no_grad():
        gate.improvement_head.bias.copy_(torch.tensor([0.1, 0.5]))
    out = gate(torch.zeros(2, 9))
    assert torch.allclose(out["strength"], torch.full((2,), 0.3))
    with torch.no_grad():
        gate.abstain_margin.fill_(0.6)
    out = gate(torch.zeros(2, 9))
    assert torch.allclose(out["strength"], torch.zeros(2))


def test_policy_gate_requires_zero_candidate():
    with pytest.raises(ValueError):
        PolicyGate(n_features=9, strengths=(0.1, 0.2))


def test_policy_gate_checkpoint_roundtrip():
    gate = _policy_gate()
    payload = {
        "state_dict": gate.state_dict(),
        "feature_names": [f"f{i}" for i in range(9)],
        "strengths": list(gate.strengths),
        "arch": {"hidden": 16, "rank": 4, "grid": [2, 3], "channels": 4},
    }
    loaded = policy_gate_from_checkpoint(payload)
    features = torch.randn(3, 9)
    assert torch.allclose(gate(features)["strength"], loaded(features)["strength"])
    assert torch.allclose(
        gate(features, latent_shape=(4, 3, 8, 12))["delta"],
        loaded(features, latent_shape=(4, 3, 8, 12))["delta"],
    )
