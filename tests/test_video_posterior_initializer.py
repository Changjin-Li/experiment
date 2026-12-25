"""Tests for the posterior-aware video latent initializer."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from memwam.injection.latent_init.video_adapter import PosteriorVideoInitializer


def _initializer() -> PosteriorVideoInitializer:
    return PosteriorVideoInitializer(
        context_dim=9,
        latent_channels=4,
        latent_frames=3,
        bands=3,
        hidden=32,
        rank=2,
        grid=(2, 3),
        beta_min=0.0,
        beta_max=0.4,
        spatial_gains=1,
        token_layers=1,
        token_heads=4,
        token_ffn=64,
        beta_init_bias=-0.5,
    )


def _inputs(batch: int = 2):
    torch.manual_seed(0)
    return {
        "memory": torch.randn(batch, 4, 3, 4, 6),
        "current": torch.randn(batch, 4, 1, 4, 6),
        "context": torch.randn(batch, 9),
        "reliability": torch.rand(batch, 3, 4, 6),
        "variance": torch.rand(batch, 3, 4, 6) * 0.5 + 0.02,
        "band_precision": torch.rand(batch, 3, 3),
        "retime": torch.linspace(0.0, 8.0, 9).unsqueeze(0).repeat(batch, 1),
        "frame_confidence": torch.ones(batch, 3),
    }


def test_posterior_video_initializer_forward_and_state():
    model = _initializer().eval()
    inputs = _inputs()
    with torch.no_grad():
        out = model(
            inputs["memory"],
            inputs["current"],
            inputs["context"],
            retime=inputs["retime"],
            retime_frames=9,
            frame_confidence=inputs["frame_confidence"],
            memory_reliability=inputs["reliability"],
            memory_variance=inputs["variance"],
            memory_band_precision=inputs["band_precision"],
        )
    assert out["memory_prior"].shape == inputs["memory"].shape
    assert out["band_gains"].shape == (2, 3, 3)
    assert out["band_gain_map"].shape == (2, 3, 3, 4, 6)
    assert out["beta"].shape == (2,)
    assert torch.all((out["beta"] >= 0.0) & (out["beta"] <= 0.4))
    assert torch.allclose(out["sigma0"], 1.0 - out["beta"])
    assert out["memory_reliability"].shape == (2, 3, 4, 6)
    assert torch.isfinite(out["memory_prior"]).all()

    noise = torch.randn_like(inputs["memory"])
    zero_beta = torch.zeros(2)
    state = model.make_initial_state(
        out["memory_prior"], noise, zero_beta, inputs["current"]
    )
    assert torch.allclose(state[:, :, 0:1], inputs["current"])
    assert torch.allclose(state[:, :, 1:], noise[:, :, 1:])


def test_posterior_video_initializer_backward():
    model = _initializer().train()
    inputs = _inputs()
    out = model(
        inputs["memory"],
        inputs["current"],
        inputs["context"],
        retime=inputs["retime"],
        retime_frames=9,
        frame_confidence=inputs["frame_confidence"],
        memory_reliability=inputs["reliability"],
        memory_variance=inputs["variance"],
        memory_band_precision=inputs["band_precision"],
    )
    loss = out["memory_prior"].pow(2).mean() + out["beta"].mean()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)
    assert any(float(g.abs().sum()) > 0.0 for g in gradients)
