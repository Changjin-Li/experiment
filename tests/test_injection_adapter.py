"""Tests for the uncertainty-aware spectral memory adapter."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dcrm.injection import (
    SpectralMemoryAdapter,
    apply_band_filter,
    band_relative_mse,
    memory_conditioned_rollout,
    radial_band_masks,
    retime_latent,
)


class _Scheduler:
    shift = 5.0
    num_train_timesteps = 1000

    @staticmethod
    def step(model_output, delta, sample):
        delta = delta.to(device=sample.device, dtype=sample.dtype)
        return sample + model_output * delta.view(-1, *([1] * (sample.ndim - 1)))


class _Model:
    infer_video_scheduler = _Scheduler()


def _adapter() -> SpectralMemoryAdapter:
    return SpectralMemoryAdapter(
        context_dim=9,
        latent_channels=4,
        latent_frames=3,
        bands=3,
        hidden=16,
        rank=2,
        grid=(2, 3),
        beta_min=0.05,
        beta_max=0.8,
    )


def test_band_masks_partition_and_identity_filter():
    latents = torch.randn(2, 4, 3, 8, 12)
    masks = radial_band_masks(8, 12, 4, latents.device)
    assert masks.shape == (4, 1, 1, 1, 8, 7)
    assert torch.allclose(masks.sum(dim=0), torch.ones_like(masks[0]))
    weights = torch.ones(2, 4, 3)
    restored = apply_band_filter(latents, weights, masks=masks)
    assert torch.allclose(restored, latents, atol=1e-4)
    ratios = band_relative_mse(latents, latents, masks=masks)
    assert torch.allclose(ratios, torch.zeros_like(ratios), atol=1e-6)


def test_retime_latent_identity_and_constant():
    memory = torch.arange(3, dtype=torch.float32).view(1, 1, 3, 1, 1).expand(1, 2, 3, 2, 3)
    identity = torch.arange(9, dtype=torch.float32).unsqueeze(0)
    retimed = retime_latent(memory, identity, retime_frames=9)
    assert torch.allclose(retimed, memory)
    stopped = torch.zeros(1, 9)
    retimed = retime_latent(memory, stopped, retime_frames=9)
    assert torch.allclose(retimed, memory[:, :, :1].expand_as(memory))


def test_adapter_shapes_gating_and_initial_state():
    torch.manual_seed(0)
    adapter = _adapter()
    memory = torch.randn(2, 4, 3, 8, 12)
    current = torch.randn(2, 4, 1, 8, 12)
    context = torch.randn(2, 9)
    noise = torch.randn_like(memory)
    retime = torch.linspace(0.0, 8.0, 9).unsqueeze(0).expand(2, -1)
    confidence = torch.ones(2, 3)
    out = adapter(
        memory,
        current,
        context,
        retime=retime,
        retime_frames=9,
        frame_confidence=confidence,
    )
    assert out["memory_prior"].shape == memory.shape
    assert out["delta"].shape == memory.shape
    assert out["band_gains"].shape == (2, 3, 3)
    assert torch.all(out["band_gains"] >= 0.0) and torch.all(out["band_gains"] <= 1.0)
    assert torch.all(out["beta"] >= 0.05) and torch.all(out["beta"] <= 0.8)
    assert torch.allclose(out["sigma0"], 1.0 - out["beta"])
    assert torch.allclose(out["memory_prior"][:, :, 0:1], current)
    state = adapter.make_initial_state(
        out["memory_prior"], noise, out["beta"], current
    )
    assert state.shape == memory.shape
    assert torch.allclose(state[:, :, 0:1], current)
    weight = out["beta"].view(-1, 1, 1, 1, 1)
    expected = weight * out["memory_prior"] + (1.0 - weight) * noise
    assert torch.allclose(state[:, :, 1:], expected[:, :, 1:])

    loss = (
        (out["memory_prior"][:, :, 1:] - memory[:, :, 1:]).pow(2).mean()
        + band_relative_mse(
            out["memory_prior"][:, :, 1:],
            memory[:, :, 1:],
            masks=radial_band_masks(8, 12, 3, memory.device),
        ).mean()
    )
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in adapter.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_memory_reliability_gates_initial_state_and_prior():
    torch.manual_seed(0)
    adapter = _adapter()
    memory = torch.randn(1, 4, 3, 8, 12)
    current = torch.randn(1, 4, 1, 8, 12)
    context = torch.randn(1, 9)
    noise = torch.randn_like(memory)
    reliability = torch.zeros(1, 3, 8, 12)
    reliability[:, 1:] = 0.5
    out = adapter(
        memory,
        current,
        context,
        memory_reliability=reliability,
    )
    assert out["memory_reliability"] is not None
    state = adapter.make_initial_state(
        out["memory_prior"],
        noise,
        out["beta"],
        current,
        reliability=out["memory_reliability"],
    )
    assert torch.allclose(state[:, :, 0:1], current)
    expected_weight = out["beta"].view(1, 1, 1, 1, 1) * reliability[:, None]
    expected = expected_weight * out["memory_prior"] + (
        1.0 - expected_weight
    ) * noise
    assert torch.allclose(state[:, :, 1:], expected[:, :, 1:])
    zero_reliability = torch.zeros(1, 3, 8, 12)
    zero_out = adapter(
        memory,
        current,
        context,
        memory_reliability=zero_reliability,
    )
    expanded_current = current.expand_as(memory)
    assert torch.allclose(zero_out["memory_prior"], expanded_current)
    zero_state = adapter.make_initial_state(
        zero_out["memory_prior"],
        noise,
        zero_out["beta"],
        current,
        reliability=zero_out["memory_reliability"],
    )
    assert torch.allclose(zero_state[:, :, 1:], noise[:, :, 1:])


def test_guidance_is_gated_by_beta():
    torch.manual_seed(0)
    adapter = SpectralMemoryAdapter(
        context_dim=9,
        latent_channels=4,
        latent_frames=3,
        bands=3,
        hidden=16,
        rank=2,
        grid=(2, 3),
        beta_min=0.0,
        beta_max=0.8,
    )
    with torch.no_grad():
        adapter.beta_head.weight.zero_()
        adapter.beta_head.bias.fill_(-100.0)
    memory = torch.randn(1, 4, 3, 8, 12)
    current = torch.randn(1, 4, 1, 8, 12)
    context = torch.randn(1, 9)
    noise = torch.randn_like(memory)
    out = memory_conditioned_rollout(
        _Model(),
        adapter,
        memory,
        current,
        context,
        noise,
        torch.zeros(1, 4),
        torch.ones(1, 4, dtype=torch.bool),
        steps=2,
        use_guidance=True,
        velocity_fn=lambda latents, sigma: torch.zeros_like(latents),
    )
    assert torch.allclose(out["latents"][:, :, 0:1], current)
    assert torch.allclose(out["latents"][:, :, 1:], noise[:, :, 1:], atol=1e-5)


def test_memory_conditioned_rollout_pins_frame_zero_and_trains_beta():
    torch.manual_seed(0)
    adapter = _adapter()
    memory = torch.randn(1, 4, 3, 8, 12)
    target = torch.randn(1, 4, 3, 8, 12)
    current = target[:, :, 0:1]
    context = torch.randn(1, 9)
    noise = torch.randn_like(memory)
    out = memory_conditioned_rollout(
        _Model(),
        adapter,
        memory,
        current,
        context,
        noise,
        torch.zeros(1, 4),
        torch.ones(1, 4, dtype=torch.bool),
        steps=2,
        use_guidance=False,
        velocity_fn=lambda latents, sigma: torch.zeros_like(latents),
    )
    assert out["latents"].shape == memory.shape
    assert torch.allclose(out["latents"][:, :, 0:1], current)
    loss = (out["latents"][:, :, 1:] - target[:, :, 1:]).pow(2).mean()
    loss.backward()
    assert adapter.beta_head.weight.grad is not None
    assert torch.isfinite(adapter.beta_head.weight.grad).all()
