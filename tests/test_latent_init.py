"""Tests for posterior memory construction and coupled latent initialization."""

from __future__ import annotations

import numpy as np
import pytest

from memwam.injection.latent_init.memory_prior import (
    action_posterior_from_result,
    action_precision_from_weights,
    build_joint_memory_prior,
    ego_anchor_action_norm,
    load_clip_posterior,
    video_posterior_from_clip,
)
from memwam.injection.action_memory import normalize_action_poses
from memwam.memory3d.geometry import camera_intrinsics, camera_rotation
from memwam.memory3d.posterior import (
    compose_static_posterior,
    multi_visit_latent_posterior,
    retime_latent_numpy,
    spectral_precision_summary,
)
from memwam.memory3d.surfel import fuse_surfels_for_prototype


def test_spectral_precision_summary_tracks_reliability():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(2, 3, 8, 12)).astype(np.float32)
    ones = np.ones((3, 8, 12), dtype=np.float32)
    zeros = np.zeros((3, 8, 12), dtype=np.float32)
    precision_ones, energy_ones = spectral_precision_summary(latent, ones, bands=4)
    precision_zeros, _ = spectral_precision_summary(latent, zeros, bands=4)
    assert precision_ones.shape == (4, 3)
    assert energy_ones.shape == (4, 3)
    assert np.all(precision_ones > 0.95)
    assert np.allclose(precision_zeros, 0.0, atol=1e-5)
    assert np.all(energy_ones >= 0.0)


def test_retime_latent_numpy_identity_and_stop():
    memory = np.arange(3, dtype=np.float32)[None, :, None, None] * np.ones(
        (1, 1, 1, 2, 3), dtype=np.float32
    )
    identity = np.arange(9, dtype=np.float32)[None]
    retimed = retime_latent_numpy(memory, identity, retime_frames=9)
    assert np.allclose(retimed, memory)
    stopped = np.zeros((1, 9), dtype=np.float32)
    retimed = retime_latent_numpy(memory, stopped, retime_frames=9)
    assert np.allclose(retimed, memory[:, :, :1].repeat(3, axis=2))


def test_multi_visit_posterior_suppresses_outlier_and_reduces_variance():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(2, 2, 4, 6)).astype(np.float32)
    good = base + 0.02 * rng.normal(size=base.shape).astype(np.float32)
    outlier = base + 4.0 * rng.normal(size=base.shape).astype(np.float32)
    fused = multi_visit_latent_posterior([base, good, outlier], qualities=[1.0, 1.0, 1.0])
    simple_mean = np.mean([base, good, outlier], axis=0)
    error_fused = float(np.mean(np.abs(fused["latent"] - base)))
    error_mean = float(np.mean(np.abs(simple_mean - base)))
    assert error_fused < error_mean * 0.25
    assert fused["latent"].shape == base.shape
    assert fused["variance"].shape == base.shape[1:]
    assert fused["band_precision"].shape == (4, 2)
    assert fused["reliability"].mean() > 0.5
    identical = multi_visit_latent_posterior([base, base], qualities=[1.0, 1.0])
    disagree = multi_visit_latent_posterior(
        [base, base + 0.8 * rng.normal(size=base.shape).astype(np.float32)],
        qualities=[1.0, 1.0],
    )
    assert identical["variance"].mean() <= disagree["variance"].mean()


def test_compose_static_posterior_mixture():
    prototype = np.zeros((2, 1, 2, 2), dtype=np.float32)
    rendered = np.ones((2, 1, 2, 2), dtype=np.float32)
    confidence = np.asarray([[[0.5, 0.0], [0.25, 1.0]]], dtype=np.float32)
    rendered_variance = np.asarray([[[0.1, 0.2], [0.3, 0.4]]], dtype=np.float32)
    composed = compose_static_posterior(
        prototype,
        rendered,
        confidence,
        rendered_variance=rendered_variance,
        reliability_target=0.5,
        replacement_weight=1.0,
        band_count=4,
    )
    reliability = composed["reliability"]
    assert np.allclose(reliability, [[[1.0, 0.0], [0.5, 1.0]]], atol=1e-6)
    assert np.allclose(composed["latent"][0, 0], [[1.0, 0.0], [0.5, 1.0]], atol=1e-6)
    assert np.all(composed["variance"] >= 0.0)
    assert composed["variance"][0, 0, 0] > 0.0
    assert np.all(composed["precision"] >= 0.0)
    assert np.all(composed["precision"] <= 1.0)
    assert composed["band_precision"].shape == (4, 1)
    assert composed["mean_variance"] > 0.0


def test_action_anchor_and_posterior_are_finite():
    anchor = ego_anchor_action_norm([10.0, 0.0, 0.0, 0.0], horizon=4, frame_dt=0.5)
    physical = np.asarray([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32)
    assert np.allclose(anchor, normalize_action_poses(physical), atol=1e-4)
    precision = action_precision_from_weights(np.asarray([1.0, 0.5, 0.1], dtype=np.float32))
    assert precision.shape == (3,)
    assert precision[0] > precision[1] > precision[2]
    geometry = {
        "progress": [0.0, 3.0, 6.0, 9.0],
        "x_mean": [0.0, 0.1, 0.2, 0.3],
        "z_mean": [0.0, 3.0, 6.0, 9.0],
        "yaw_mean": [0.0, 0.02, 0.04, 0.06],
        "x_std": [0.2, 0.2, 0.2, 0.2],
        "z_std": [0.1, 0.1, 0.1, 0.1],
        "yaw_std": [0.02, 0.02, 0.02, 0.02],
        "speed_median": [6.0, 6.0, 6.0, 6.0],
        "speed_q10": [5.5, 5.5, 5.5, 5.5],
        "speed_q90": [6.5, 6.5, 6.5, 6.5],
        "curvature_mean": [0.0, 0.0, 0.0, 0.0],
        "confidence": [0.8, 0.8, 0.8, 0.8],
        "consistency": [0.9, 0.9, 0.9, 0.9],
        "mean_consistency": 0.9,
    }
    entry = {"pose": [0.0, 0.0, 0.0], "ego": [6.0, 0.0, 0.0, 0.0]}
    result = {
        "geometry": geometry,
        "canonical_frame": [0.0, 0.0, 0.0],
        "current_progress": 0.0,
        "confidence": {"speed_ratio": 1.0, "retrieval_score": 0.8},
        "trajectory_modes": [{"weight": 1.0, "n_visits": 2}],
    }
    posterior = action_posterior_from_result(entry, result, horizon=8)
    assert posterior is not None
    assert posterior["prior_norm"].shape == (8, 3)
    assert posterior["anchor_norm"].shape == (8, 3)
    assert posterior["weights"].shape == (8,)
    assert np.all((posterior["weights"] >= 0.0) & (posterior["weights"] <= 1.0))
    assert np.all(np.isfinite(posterior["variance_norm"]))
    assert np.all(posterior["variance_norm"] > 0.0)
    assert np.all(np.isfinite(posterior["precision_norm"]))


def test_fuse_surfels_returns_feature_variance():
    image_h, image_w = 64, 96
    latent_shape = (1, 4, 6)
    intrinsics = camera_intrinsics(image_w, image_h)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    cell_y, cell_x = 1, 2
    u = (cell_x + 0.5) * image_w / latent_shape[2]
    v = (cell_y + 0.5) * image_h / latent_shape[1]
    z = 10.0
    local_point = np.asarray(
        [[(u - cx) * z / fx, (v - cy) * z / fy, z]], dtype=np.float32
    )
    surfels = {
        "positions": local_point,
        "variance": np.asarray([0.05], dtype=np.float32),
        "quality": np.asarray([0.9], dtype=np.float32),
        "features": np.asarray([[1.0, 2.0]], dtype=np.float32),
        "visit_index": np.asarray([0], dtype=np.int64),
        "voxel_ids": np.asarray([0], dtype=np.int64),
    }
    frames = [
        (np.zeros(3), np.zeros(3), camera_rotation(0.0))
        for _ in range(latent_shape[0])
    ]
    rendered = fuse_surfels_for_prototype(
        surfels,
        [0],
        [1.0],
        frames,
        np.zeros(3),
        (image_h, image_w),
        latent_shape,
        intrinsics=intrinsics,
        n_visits=1,
    )
    assert rendered is not None
    assert rendered["variance"].shape == tuple(latent_shape)
    assert rendered["variance"][0, cell_y, cell_x] >= 0.0
    assert "mean_feature_variance" in rendered["stats"]


def test_video_posterior_from_clip_retimes_all_fields(tmp_path):
    rng = np.random.default_rng(2)
    latents = rng.normal(size=(4, 3, 4, 6)).astype(np.float32)
    reliability = np.clip(rng.random((3, 4, 6)), 0.0, 1.0).astype(np.float32)
    clip_path = tmp_path / "clip.npz"
    np.savez(
        clip_path,
        latents=latents.astype(np.float16),
        reliability=reliability.astype(np.float16),
    )
    clip = load_clip_posterior(str(clip_path), bands=3)
    assert clip["variance"].shape == reliability.shape
    assert clip["band_precision"].shape == (3, 3)
    retime = np.linspace(0.0, 8.0, 9).astype(np.float32)
    posterior = video_posterior_from_clip(
        clip, retime=retime, retime_frames=9, bands=3
    )
    assert posterior["latents"].shape == (4, 3, 4, 6)
    assert posterior["reliability"].shape == (3, 4, 6)
    assert posterior["variance"].shape == (3, 4, 6)
    assert posterior["precision"].shape == (3, 4, 6)
    assert posterior["band_precision"].shape == (3, 3)
    assert posterior["frame_confidence"].shape == (3,)


def test_build_joint_memory_prior(tmp_path):
    rng = np.random.default_rng(4)
    latents = rng.normal(size=(4, 3, 4, 6)).astype(np.float32)
    clip_path = tmp_path / "clip.npz"
    np.savez(
        clip_path,
        latents=latents.astype(np.float16),
        reliability=np.ones((3, 4, 6), dtype=np.float16),
    )
    geometry = {
        "progress": [0.0, 3.0, 6.0, 9.0],
        "x_mean": [0.0, 0.1, 0.2, 0.3],
        "z_mean": [0.0, 3.0, 6.0, 9.0],
        "yaw_mean": [0.0, 0.02, 0.04, 0.06],
        "x_std": [0.2, 0.2, 0.2, 0.2],
        "z_std": [0.1, 0.1, 0.1, 0.1],
        "yaw_std": [0.02, 0.02, 0.02, 0.02],
        "speed_median": [6.0, 6.0, 6.0, 6.0],
        "speed_q10": [5.5, 5.5, 5.5, 5.5],
        "speed_q90": [6.5, 6.5, 6.5, 6.5],
        "curvature_mean": [0.0, 0.0, 0.0, 0.0],
        "confidence": [0.8, 0.8, 0.8, 0.8],
        "consistency": [0.9, 0.9, 0.9, 0.9],
        "mean_consistency": 0.9,
    }
    entry = {"pose": [0.0, 0.0, 0.0], "ego": [6.0, 0.0, 0.0, 0.0]}
    result = {
        "geometry": geometry,
        "canonical_frame": [0.0, 0.0, 0.0],
        "current_progress": 0.0,
        "retime": list(np.linspace(0.0, 8.0, 9)),
        "confidence": {"speed_ratio": 1.0, "retrieval_score": 0.8},
        "trajectory_modes": [{"weight": 1.0, "n_visits": 2}],
    }
    joint = build_joint_memory_prior(
        entry,
        result,
        clip_path=str(clip_path),
        horizon=8,
        retime_frames=9,
        source_frames=9,
        bands=3,
    )
    assert joint is not None
    assert joint["video"]["latents"].shape == (4, 3, 4, 6)
    assert joint["action"]["prior_norm"].shape == (8, 3)
    assert 0.0 <= joint["joint_support"] <= 1.0


torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from memwam.injection.latent_init.data import load_record_tensors
from memwam.injection.latent_init.network import (
    CoupledLatentInitializer,
    coupled_initialization_loss,
)
from memwam.injection.latent_init.rollout import (
    denoise_action_from_state,
    joint_memory_conditioned_rollout,
    video_spectral_guidance,
)


class _Scheduler:
    shift = 5.0
    num_train_timesteps = 1000

    @staticmethod
    def step(model_output, delta, sample):
        delta = delta.to(device=sample.device, dtype=sample.dtype)
        return sample + model_output * delta.view(-1, *([1] * (sample.ndim - 1)))


class _FakeVideoExpert:
    fuse_vae_embedding_in_latents = False


class _FakeModel:
    infer_video_scheduler = _Scheduler()
    infer_action_scheduler = _Scheduler()
    video_expert = _FakeVideoExpert()
    action_prediction_type = "velocity"


def _initializer() -> CoupledLatentInitializer:
    return CoupledLatentInitializer(
        context_dim=9,
        behavior_dim=20,
        latent_channels=4,
        latent_frames=3,
        bands=3,
        action_horizon=4,
        action_dim=3,
        hidden_dim=64,
        video_hidden=32,
        action_hidden=32,
        rank=2,
        grid=(2, 3),
        fusion_layers=1,
        fusion_heads=4,
        fusion_ffn=128,
        spatial_gains=1,
        beta_min=0.0,
        beta_max=0.8,
        action_beta_min=0.0,
        action_beta_max=0.8,
        max_action_correction=(0.03, 0.015, 0.02),
    )


def _synthetic_batch(batch: int = 2):
    torch.manual_seed(0)
    latent_shape = (4, 3, 4, 6)
    return {
        "video_memory": torch.randn(batch, *latent_shape),
        "video_reliability": torch.rand(batch, 3, 4, 6),
        "video_variance": torch.rand(batch, 3, 4, 6) * 0.5 + 0.02,
        "video_band_precision": torch.rand(batch, 3, 3),
        "current_latent": torch.randn(batch, 4, 1, 4, 6),
        "target_latent": torch.randn(batch, *latent_shape),
        "context": torch.randn(batch, 9),
        "retime": torch.linspace(0.0, 8.0, 9).unsqueeze(0).repeat(batch, 1),
        "frame_confidence": torch.ones(batch, 3),
        "action_prior_norm": torch.clamp(torch.randn(batch, 4, 3) * 0.2, -1.0, 1.0),
        "action_anchor_norm": torch.zeros(batch, 4, 3),
        "action_weights": torch.rand(batch, 4),
        "action_precision": torch.rand(batch, 4) + 0.1,
        "action_target_norm": torch.clamp(torch.randn(batch, 4, 3) * 0.2, -1.0, 1.0),
        "behavior": torch.randn(batch, 20),
        "active": torch.ones(batch),
    }


def test_coupled_initializer_forward_shapes_and_ranges():
    model = _initializer().eval()
    batch = _synthetic_batch(2)
    with torch.no_grad():
        outputs = model(
            video_memory=batch["video_memory"],
            current_latent=batch["current_latent"],
            context=batch["context"],
            action_prior_norm=batch["action_prior_norm"],
            action_anchor_norm=batch["action_anchor_norm"],
            video_reliability=batch["video_reliability"],
            video_variance=batch["video_variance"],
            video_band_precision=batch["video_band_precision"],
            retime=batch["retime"],
            retime_frames=9,
            frame_confidence=batch["frame_confidence"],
            action_weights=batch["action_weights"],
            action_precision=batch["action_precision"],
            behavior=batch["behavior"],
            active=batch["active"],
        )
    assert outputs["video_prior"].shape == (2, 4, 3, 4, 6)
    assert outputs["video_beta"].shape == (2,)
    assert torch.all((outputs["video_beta"] >= 0.0) & (outputs["video_beta"] <= 0.8))
    assert torch.allclose(outputs["video_sigma0"], 1.0 - outputs["video_beta"])
    assert outputs["action_prior_norm"].shape == (2, 4, 3)
    assert outputs["action_weights"].shape == (2, 4)
    assert torch.all((outputs["action_weights"] >= 0.0) & (outputs["action_weights"] <= 1.0))
    assert outputs["joint_confidence"].shape == (2,)
    assert torch.all((outputs["joint_confidence"] >= 0.0) & (outputs["joint_confidence"] <= 1.0))
    expected_tokens = 3 * 2 * 3 + 3 * 3
    assert outputs["video_tokens"].shape == (2, expected_tokens, 64)
    assert outputs["action_tokens"].shape == (2, 5, 64)
    assert outputs["video_correction"].shape == (2, 4, 3, 4, 6)
    assert outputs["action_correction"].shape == (2, 4, 3)
    assert outputs["video_logvar"].shape == (2,)
    assert outputs["action_logvar"].shape == (2, 4)
    assert outputs["video_band_gains"].shape == (2, 3, 3)
    assert outputs["video_gain_map"].shape == (2, 3, 3, 4, 6)
    assert torch.all(torch.isfinite(outputs["video_prior"]))


def test_inactive_mask_reproduces_pure_noise_initialization():
    model = _initializer().eval()
    batch = _synthetic_batch(2)
    noise_video = torch.randn_like(batch["video_memory"])
    noise_action = torch.randn_like(batch["action_prior_norm"])
    with torch.no_grad():
        result = model.initialize(
            video_memory=batch["video_memory"],
            current_latent=batch["current_latent"],
            context=batch["context"],
            action_prior_norm=batch["action_prior_norm"],
            action_anchor_norm=batch["action_anchor_norm"],
            video_reliability=batch["video_reliability"],
            video_variance=batch["video_variance"],
            video_band_precision=batch["video_band_precision"],
            retime=batch["retime"],
            retime_frames=9,
            frame_confidence=batch["frame_confidence"],
            action_weights=batch["action_weights"],
            action_precision=batch["action_precision"],
            behavior=batch["behavior"],
            active=torch.zeros(2),
            noise_video=noise_video,
            noise_action=noise_action,
        )
    outputs = result["outputs"]
    assert torch.allclose(outputs["video_beta"], torch.zeros(2))
    assert torch.allclose(outputs["action_beta"], torch.zeros(2))
    assert torch.allclose(result["video_state"][:, :, 0:1], batch["current_latent"])
    assert torch.allclose(result["video_state"][:, :, 1:], noise_video[:, :, 1:])
    assert torch.allclose(result["action_state"], noise_action)
    assert torch.allclose(outputs["action_weights"], torch.zeros(2, 4))


def test_branches_are_coupled_in_both_directions():
    model = _initializer().eval()
    batch = _synthetic_batch(1)
    with torch.no_grad():
        first = model(
            video_memory=batch["video_memory"],
            current_latent=batch["current_latent"],
            context=batch["context"],
            action_prior_norm=batch["action_prior_norm"],
            action_anchor_norm=batch["action_anchor_norm"],
            video_reliability=batch["video_reliability"],
            action_weights=batch["action_weights"],
            behavior=batch["behavior"],
        )
        second = model(
            video_memory=batch["video_memory"] * 2.0,
            current_latent=batch["current_latent"],
            context=batch["context"],
            action_prior_norm=batch["action_prior_norm"],
            action_anchor_norm=batch["action_anchor_norm"],
            video_reliability=batch["video_reliability"],
            action_weights=batch["action_weights"],
            behavior=batch["behavior"],
        )
        assert float((first["action_prior_norm"] - second["action_prior_norm"]).abs().max()) > 0.0
        third = model(
            video_memory=batch["video_memory"],
            current_latent=batch["current_latent"],
            context=batch["context"],
            action_prior_norm=batch["action_prior_norm"] + 0.2,
            action_anchor_norm=batch["action_anchor_norm"],
            video_reliability=batch["video_reliability"],
            action_weights=batch["action_weights"],
            behavior=batch["behavior"],
        )
        assert float((first["video_prior"] - third["video_prior"]).abs().max()) > 0.0


def test_coupled_loss_backward_is_finite():
    torch.manual_seed(0)
    model = _initializer().train()
    batch = _synthetic_batch(2)
    outputs = model(
        video_memory=batch["video_memory"],
        current_latent=batch["current_latent"],
        context=batch["context"],
        action_prior_norm=batch["action_prior_norm"],
        action_anchor_norm=batch["action_anchor_norm"],
        video_reliability=batch["video_reliability"],
        video_variance=batch["video_variance"],
        video_band_precision=batch["video_band_precision"],
        retime=batch["retime"],
        retime_frames=9,
        frame_confidence=batch["frame_confidence"],
        action_weights=batch["action_weights"],
        action_precision=batch["action_precision"],
        behavior=batch["behavior"],
        active=batch["active"],
    )
    losses = coupled_initialization_loss(
        outputs, batch["target_latent"], batch["action_target_norm"]
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(float(gradient.abs().sum()) > 0.0 for gradient in gradients)


def test_joint_rollout_shapes_and_anchor_pinning():
    model = _initializer().eval()
    batch = _synthetic_batch(1)
    first_frame = batch["current_latent"]
    noise_video = torch.randn_like(batch["video_memory"])
    noise_action = torch.randn_like(batch["action_prior_norm"])
    fake_model = _FakeModel()

    def zero_velocity(latents, sigma):
        return torch.zeros_like(latents)

    with torch.no_grad():
        result = joint_memory_conditioned_rollout(
            fake_model,
            model,
            video_memory=batch["video_memory"],
            current_latent=batch["current_latent"],
            context=batch["context"],
            context_mask=torch.ones(1, 4, dtype=torch.bool),
            first_frame_latents=first_frame,
            action_prior_norm=batch["action_prior_norm"],
            action_anchor_norm=batch["action_anchor_norm"],
            video_reliability=batch["video_reliability"],
            video_variance=batch["video_variance"],
            video_band_precision=batch["video_band_precision"],
            retime=batch["retime"],
            retime_frames=9,
            frame_confidence=batch["frame_confidence"],
            action_weights=batch["action_weights"],
            action_precision=batch["action_precision"],
            behavior=batch["behavior"],
            active=batch["active"],
            noise_video=noise_video,
            noise_action=noise_action,
            num_inference_steps=2,
            velocity_fn_video=zero_velocity,
            velocity_fn_action=zero_velocity,
            guidance_enabled=False,
        )
    assert result["latents_video"].shape == batch["video_memory"].shape
    assert result["latents_action"].shape == batch["action_prior_norm"].shape
    assert torch.allclose(result["latents_video"][:, :, 0:1], first_frame)
    action_only = denoise_action_from_state(
        fake_model,
        result["action_state"],
        result["initialization"]["action_sigma0"],
        steps=2,
        velocity_fn=zero_velocity,
    )
    assert action_only.shape == batch["action_prior_norm"].shape
    assert torch.allclose(action_only, result["action_state"], atol=1e-5)
    after_step = video_spectral_guidance(
        result["initialization"], noise_video, sigma_stop=0.0, use_guidance=True
    )
    guided = after_step(
        result["video_state"], torch.tensor([0.5]), 0
    )
    assert guided.shape == batch["video_memory"].shape
    assert torch.isfinite(guided).all()


def test_load_record_tensors_fills_missing_posterior_fields(tmp_path):
    rng = np.random.default_rng(3)
    latents = rng.normal(size=(4, 3, 4, 6)).astype(np.float32)
    clip_path = tmp_path / "clip.npz"
    target_path = tmp_path / "target.npz"
    np.savez(
        clip_path,
        latents=latents.astype(np.float16),
        reliability=np.ones((3, 4, 6), dtype=np.float16),
    )
    np.savez(target_path, latents=latents.astype(np.float16))
    entry = {
        "token": "demo",
        "memory_latent": str(clip_path),
        "target_latent": str(target_path),
        "context": [0.1] * 9,
        "retime": [],
        "frame_confidence": [],
        "action_prior_norm": np.zeros((4, 3), dtype=np.float32),
        "action_anchor_norm": np.zeros((4, 3), dtype=np.float32),
        "action_weights": np.asarray([1.0, 0.8, 0.6, 0.4], dtype=np.float32),
        "action_target_norm": np.zeros((4, 3), dtype=np.float32),
        "behavior": np.zeros(20, dtype=np.float32),
    }
    tensors = load_record_tensors(
        entry,
        latent_channels=4,
        latent_frames=3,
        bands=3,
        retime_frames=9,
        action_horizon=4,
    )
    assert tensors["video_memory"].shape == (4, 3, 4, 6)
    assert tensors["video_variance"].shape == (3, 4, 6)
    assert tensors["video_band_precision"].shape == (3, 3)
    assert tensors["current_latent"].shape == (4, 1, 4, 6)
    assert tensors["retime"].shape == (9,)
    assert tensors["frame_confidence"].shape == (3,)
    assert tensors["action_precision"].shape == (4,)
    assert tensors["action_target_norm"].shape == (4, 3)
