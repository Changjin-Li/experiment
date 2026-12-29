"""Tests for the MAC-Flow coupled video-action flow prior."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from memwam.memflow.video.flow_model import MemoryConditionedFlowPrior
from memwam.memflow.video.objectives import (
    flow_matching_loss,
    sample_flow_state,
    spectral_initializer_loss,
)
from memwam.memflow.video.spectral import radial_band_masks, split_bands
from memwam.memflow.video.spectral_initializer import SpectralMemoryInitializer


def _model() -> MemoryConditionedFlowPrior:
    return MemoryConditionedFlowPrior(
        latent_channels=4,
        latent_frames=3,
        latent_height=4,
        latent_width=6,
        action_horizon=4,
        action_dim=3,
        bands=3,
        context_dim=9,
        proprio_dim=8,
        patch_t=1,
        patch_h=2,
        patch_w=3,
        d_model=32,
        depth=2,
        condition_depth=1,
        heads=4,
        ffn_dim=64,
        modulation_hidden=16,
        memory_dropout=0.0,
    )


def _batch(batch: int = 2):
    torch.manual_seed(0)
    return {
        "video_target": torch.randn(batch, 4, 3, 4, 6),
        "action_target": torch.randn(batch, 4, 3),
        "memory_latent": torch.randn(batch, 4, 3, 4, 6),
        "current_latent": torch.randn(batch, 4, 1, 4, 6),
        "memory_reliability": torch.rand(batch, 3, 4, 6),
        "memory_variance": torch.rand(batch, 3, 4, 6) * 0.5 + 0.02,
        "memory_band_precision": torch.rand(batch, 3, 3),
        "action_prior_norm": torch.randn(batch, 4, 3) * 0.1,
        "action_prior_weights": torch.rand(batch, 4),
        "action_quality": torch.rand(batch),
        "context": torch.randn(batch, 9),
        "proprio": torch.randn(batch, 8),
        "retime": torch.linspace(0.0, 8.0, 9).unsqueeze(0).repeat(batch, 1),
        "frame_confidence": torch.ones(batch, 3),
    }


def test_flow_prior_shapes_and_loss_backward():
    model = _model().train()
    batch = _batch(2)
    timesteps = torch.rand(2)
    video_noisy, action_noisy, eps_v, eps_a = sample_flow_state(
        batch["video_target"], batch["action_target"], timesteps
    )
    outputs = model(
        video_latent=video_noisy,
        action_latent=action_noisy,
        timestep=timesteps,
        memory_latent=batch["memory_latent"],
        current_latent=batch["current_latent"],
        retime=batch["retime"],
        frame_confidence=batch["frame_confidence"],
        memory_reliability=batch["memory_reliability"],
        memory_variance=batch["memory_variance"],
        memory_band_precision=batch["memory_band_precision"],
        action_prior_norm=batch["action_prior_norm"],
        action_prior_weights=batch["action_prior_weights"],
        action_quality=batch["action_quality"],
        context=batch["context"],
        proprio=batch["proprio"],
        memory_mask=torch.ones(2),
    )
    assert outputs["video_velocity"].shape == batch["video_target"].shape
    assert outputs["action_velocity"].shape == batch["action_target"].shape
    assert torch.isfinite(outputs["video_velocity"]).all()
    losses = flow_matching_loss(
        outputs,
        batch["video_target"],
        batch["action_target"],
        eps_v,
        eps_a,
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)


def test_flow_prior_sampling_handoff_and_memory_conditioning():
    model = _model().eval()
    batch = _batch(1)
    kwargs = {
        "memory_latent": batch["memory_latent"],
        "current_latent": batch["current_latent"],
        "retime": batch["retime"],
        "frame_confidence": batch["frame_confidence"],
        "memory_reliability": batch["memory_reliability"],
        "memory_variance": batch["memory_variance"],
        "memory_band_precision": batch["memory_band_precision"],
        "action_prior_norm": batch["action_prior_norm"],
        "action_prior_weights": batch["action_prior_weights"],
        "action_quality": batch["action_quality"],
        "context": batch["context"],
        "proprio": batch["proprio"],
    }
    with torch.no_grad():
        result = model.sample(
            steps=2,
            handoff_t=0.5,
            cfg_scale=1.0,
            **kwargs,
        )
    assert result["video_latent"].shape == batch["video_target"].shape
    assert result["action_latent"].shape == batch["action_target"].shape
    assert torch.isfinite(result["video_latent"]).all()
    with torch.no_grad():
        cfg_result = model.sample(
            steps=1,
            handoff_t=0.5,
            cfg_scale=1.5,
            **kwargs,
        )
    assert torch.isfinite(cfg_result["video_latent"]).all()
    assert torch.isfinite(cfg_result["action_latent"]).all()
    with torch.no_grad():
        condition_keep, static_keep, _ = model.encode_condition(
            memory_mask=torch.ones(1), **kwargs
        )
        condition_drop, static_drop, _ = model.encode_condition(
            memory_mask=torch.zeros(1), **kwargs
        )
    assert float((condition_keep - condition_drop).abs().max()) > 0.0
    assert static_keep.shape[1] < condition_keep.shape[1]
    assert float((static_keep - static_drop).abs().max()) > 0.0


def test_condition_attention_isolates_branch_information():
    model = _model().eval()
    batch = _batch(2)
    kwargs = {
        "memory_latent": batch["memory_latent"],
        "current_latent": batch["current_latent"],
        "retime": batch["retime"],
        "frame_confidence": batch["frame_confidence"],
        "memory_reliability": batch["memory_reliability"],
        "memory_variance": batch["memory_variance"],
        "memory_band_precision": batch["memory_band_precision"],
        "action_prior_norm": batch["action_prior_norm"],
        "action_prior_weights": batch["action_prior_weights"],
        "action_quality": batch["action_quality"],
        "context": batch["context"],
        "proprio": batch["proprio"],
    }
    with torch.no_grad():
        condition, static, _ = model.encode_condition(
            memory_mask=torch.ones(2), **kwargs
        )
        modified_kwargs = dict(kwargs)
        modified_kwargs["action_prior_norm"] = kwargs["action_prior_norm"] + 1.0
        modified_kwargs["action_prior_weights"] = (
            kwargs["action_prior_weights"] + 0.5
        )
        modified_kwargs["action_quality"] = kwargs["action_quality"] + 0.3
        modified_kwargs["context"] = kwargs["context"] + 1.0
        modified_kwargs["proprio"] = kwargs["proprio"] + 1.0
        modified, modified_static, _ = model.encode_condition(
            memory_mask=torch.ones(2), **modified_kwargs
        )
    assert torch.allclose(static, modified_static, atol=1e-6)
    assert not torch.allclose(condition, modified, atol=1e-4)

    captured = {"video": [], "action": []}
    video_hook = model.flow_blocks[0].cross_attention_video.register_forward_pre_hook(
        lambda module, args: captured["video"].append(args[1].detach())
    )
    action_hook = model.flow_blocks[0].cross_attention_action.register_forward_pre_hook(
        lambda module, args: captured["action"].append(args[1].detach())
    )
    try:
        with torch.no_grad():
            model(
                video_latent=batch["video_target"],
                action_latent=batch["action_target"],
                timestep=torch.full((2,), 0.5),
                memory_mask=torch.ones(2),
                **kwargs,
            )
    finally:
        video_hook.remove()
        action_hook.remove()
    assert captured["video"][0].shape == static.shape
    assert captured["action"][0].shape == condition.shape
    assert torch.allclose(captured["video"][0], static)
    assert torch.allclose(captured["action"][0], condition)


def _spectral_model() -> SpectralMemoryInitializer:
    return SpectralMemoryInitializer(
        latent_channels=4,
        latent_frames=3,
        latent_height=4,
        latent_width=6,
        action_horizon=4,
        action_dim=3,
        bands=3,
        context_dim=9,
        proprio_dim=8,
        patch_t=1,
        patch_h=2,
        patch_w=3,
        d_model=32,
        depth=2,
        condition_depth=1,
        heads=4,
        ffn_dim=64,
        modulation_hidden=16,
        memory_dropout=0.0,
    )


def _spectral_inputs(batch: dict) -> dict:
    return {
        "memory_latent": batch["memory_latent"],
        "current_latent": batch["current_latent"],
        "retime": batch["retime"],
        "retime_frames": 9,
        "frame_confidence": batch["frame_confidence"],
        "memory_reliability": batch["memory_reliability"],
        "memory_variance": batch["memory_variance"],
        "memory_band_precision": batch["memory_band_precision"],
        "action_prior_norm": batch["action_prior_norm"],
        "action_prior_weights": batch["action_prior_weights"],
        "action_quality": batch["action_quality"],
        "context": batch["context"],
        "proprio": batch["proprio"],
    }


def test_spectral_bands_reconstruct_signal():
    tensor = torch.randn(2, 4, 3, 4, 6)
    masks = radial_band_masks(4, 6, 3)
    parts = split_bands(tensor, masks)
    assert len(parts) == 3
    assert torch.allclose(sum(parts), tensor, atol=1e-4)


def test_spectral_initializer_clean_prediction_and_loss():
    model = _spectral_model().train()
    batch = _batch(2)
    inputs = _spectral_inputs(batch)
    outputs = model.predict_clean(**inputs)
    assert outputs["video_latent"].shape == batch["video_target"].shape
    assert torch.allclose(
        outputs["video_latent"][:, :, 0:1], batch["current_latent"]
    )
    assert outputs["action_latent"].shape == batch["action_target"].shape
    assert outputs["band_gates"].shape == (2, 3)
    losses = spectral_initializer_loss(
        outputs,
        batch["video_target"],
        batch["current_latent"],
        batch["action_target"],
        model.spectral_band_masks,
        band_weights=(1.0, 0.5, 0.15),
        memory_reliability=batch["memory_reliability"],
    )
    assert torch.isfinite(losses["loss"])
    assert "future_mse" in losses and "copy_future_mse" in losses
    losses["loss"].backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)


def test_spectral_initializer_handoff_state_and_cfg():
    model = _spectral_model().eval()
    batch = _batch(2)
    inputs = _spectral_inputs(batch)
    video_noise = torch.randn(2, 4, 3, 4, 6)
    action_noise = torch.randn(2, 4, 3)
    with torch.no_grad():
        result = model.sample(
            steps=1,
            handoff_t=0.5,
            cfg_scale=1.0,
            video_noise=video_noise,
            action_noise=action_noise,
            **inputs,
        )
    assert torch.allclose(
        result["video_latent"][:, :, 0:1], batch["current_latent"]
    )
    assert torch.allclose(
        result["video_latent"][:, :, 1:],
        0.5 * result["video_clean"][:, :, 1:] + 0.5 * video_noise[:, :, 1:],
        atol=1e-5,
    )
    assert torch.allclose(
        result["action_latent"],
        0.5 * result["action_clean"] + 0.5 * action_noise,
        atol=1e-5,
    )
    with torch.no_grad():
        cfg_result = model.sample(
            steps=1,
            handoff_t=0.5,
            cfg_scale=1.5,
            video_noise=video_noise,
            action_noise=action_noise,
            **inputs,
        )
    assert torch.isfinite(cfg_result["video_latent"]).all()
    assert torch.isfinite(cfg_result["action_latent"]).all()
