"""Tests for the uncertainty-aware spectral memory adapter."""

from __future__ import annotations

import json

import numpy as np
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
from dcrm.injection.action_memory import (
    load_static_memory_quality,
    memory_action_prior_uncertainty,
    scene_injection_gate,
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


def _action_memory_case(std_scale=1.0):
    geometry = {
        "progress": [0.0, 3.0, 6.0, 9.0],
        "x_mean": [0.0, 0.1, 0.2, 0.3],
        "z_mean": [0.0, 3.0, 6.0, 9.0],
        "yaw_mean": [0.0, 0.02, 0.04, 0.06],
        "x_std": [0.2 * std_scale] * 4,
        "z_std": [0.1 * std_scale] * 4,
        "yaw_std": [0.02 * std_scale] * 4,
        "speed_median": [6.0] * 4,
        "speed_q10": [5.5] * 4,
        "speed_q90": [6.5] * 4,
        "curvature_mean": [0.0] * 4,
        "confidence": [0.8] * 4,
        "consistency": [0.9] * 4,
        "mean_consistency": 0.9,
    }
    entry = {
        "pose": [0.0, 0.0, 0.0],
        "ego": [6.0, 0.0, 0.0, 0.0],
    }
    result = {
        "geometry": geometry,
        "canonical_frame": [0.0, 0.0, 0.0],
        "current_progress": 0.0,
        "confidence": {
            "speed_ratio": 1.0,
            "retrieval_score": 0.6,
            "progress_confidence": 0.8,
        },
        "prototypes": [
            {
                "clip_path": "clips/demo.npz",
                "reliability": 0.8,
                "valid_mask": [1, 1, 1],
            }
        ],
    }
    return entry, result


def test_uncertainty_action_prior_reduces_weight_for_noisy_geometry():
    entry, result = _action_memory_case(std_scale=0.5)
    poses, weights, diagnostics = memory_action_prior_uncertainty(
        entry, result, horizon=8, frame_dt=0.5, uncertainty_tau=1.0
    )
    assert poses.shape == (8, 3)
    assert weights.shape == (8,)
    assert float(weights.min()) >= 0.1 and float(weights.max()) <= 1.0
    assert diagnostics["mean_step_weight"] > 0.0
    _, noisy_weights, _ = memory_action_prior_uncertainty(
        _action_memory_case(std_scale=4.0)[0],
        _action_memory_case(std_scale=4.0)[1],
        horizon=8,
        frame_dt=0.5,
        uncertainty_tau=1.0,
    )
    assert float(noisy_weights.mean()) < float(weights.mean())


def test_scene_gate_uses_ssm_static_quality(tmp_path):
    sidecar_dir = tmp_path / "sidecar"
    sidecar_dir.mkdir()
    rows = [
        {
            "prototypes": [
                {
                    "clip_path": "clips/good.npz",
                    "static_memory": {
                        "applied": True,
                        "mean_reliability": 0.7,
                        "latent_coverage": 0.9,
                    },
                },
                {
                    "clip_path": "clips/bad.npz",
                    "static_memory": {
                        "applied": True,
                        "mean_reliability": 0.1,
                        "latent_coverage": 0.2,
                    },
                },
            ]
        }
    ]
    path = sidecar_dir / "segments.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    quality = load_static_memory_quality(str(tmp_path))
    assert set(quality) == {"clips/good.npz", "clips/bad.npz"}
    entry, result = _action_memory_case()
    good_gate, good_stats = scene_injection_gate(result, quality)
    result["prototypes"][0]["clip_path"] = "clips/bad.npz"
    bad_gate, bad_stats = scene_injection_gate(result, quality)
    assert good_gate > bad_gate >= 0.6
    assert good_stats["static_mean_reliability"] > bad_stats["static_mean_reliability"]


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


def test_refiner_feature_construction_and_shapes():
    from dcrm.injection.action_refiner import (
        FEATURE_DIM,
        METADATA_DIM,
        build_metadata_features,
        build_refiner_features,
        memory_latent_features,
    )

    latents = np.random.default_rng(0).normal(size=(48, 3, 24, 42)).astype(np.float16)
    reliability = np.clip(
        np.random.default_rng(1).normal(0.5, 0.2, size=(3, 24, 42)), 0.0, 1.0
    ).astype(np.float16)
    retime = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    latent_features = memory_latent_features(
        latents, reliability, retime=retime, retime_frames=9
    )
    assert latent_features.shape == (1, FEATURE_DIM - METADATA_DIM)
    assert torch.isfinite(latent_features).all()
    confidence = {
        "retrieval_score": 0.6,
        "geometry_score": 0.8,
        "segment_reliability": 0.7,
        "progress_confidence": 0.5,
        "n_valid_visits": 4,
        "appearance_score": 0.9,
        "dpos": 0.2,
        "dyaw": 0.01,
        "speed_ratio": 1.1,
    }
    geometry = {
        "progress": [0.0, 3.0],
        "x_std": [0.2, 0.2],
        "z_std": [0.4, 0.4],
        "yaw_std": [0.02, 0.02],
        "speed_median": [8.0, 8.0],
        "speed_q10": [7.0, 7.0],
        "speed_q90": [9.0, 9.0],
        "curvature_mean": [0.01, 0.01],
        "consistency": [0.8, 0.8],
        "confidence": [0.7, 0.7],
    }
    entry = {"ego": [8.0, 0.1, 0.2, -0.1], "cmd": [0, 1, 0, 0]}
    sidecar = {
        "mean_reliability": 0.6,
        "latent_coverage": 0.8,
        "static_fraction": 0.5,
        "signal_scale": 0.4,
        "applied": True,
    }
    metadata = build_metadata_features(
        confidence=confidence,
        geometry=geometry,
        entry=entry,
        sidecar_stats=sidecar,
    )
    assert metadata.shape == (METADATA_DIM,)
    features = build_refiner_features(
        latents,
        reliability,
        retime=retime,
        retime_frames=9,
        confidence=confidence,
        geometry=geometry,
        entry=entry,
        sidecar_stats=sidecar,
    )
    assert features.shape == (1, FEATURE_DIM)
    assert torch.isfinite(features).all()


def test_action_refiner_forward_loss_and_checkpoint(tmp_path):
    from dcrm.injection.action_refiner import (
        FEATURE_DIM,
        BaseAnchoredActionRefiner,
        action_refiner_loss,
        load_action_refiner,
        save_action_refiner,
    )

    torch.manual_seed(0)
    model = BaseAnchoredActionRefiner(feature_dim=FEATURE_DIM, hidden=32, dropout=0.0)
    features = torch.randn(2, FEATURE_DIM)
    base_norm = torch.randn(2, 8, 3)
    prior = torch.randn(2, 8, 3)
    weights = torch.ones(2, 8)
    out = model(features, base_norm, prior, weights)
    assert out["delta_phys"].shape == (2, 8, 3)
    assert out["log_var"].shape == (2, 8)
    assert torch.allclose(out["delta_phys"], torch.zeros_like(out["delta_phys"]))
    target = torch.randn(2, 8, 3)
    scale = torch.ones(2)
    loss, metrics = action_refiner_loss(out, base_norm, target, scale)
    assert set(metrics) == {"loss", "nll", "ade", "fde", "heading"}
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    model.set_feature_normalization(torch.zeros(FEATURE_DIM), torch.ones(FEATURE_DIM))
    path = tmp_path / "adapter.pt"
    config = {
        "feature_dim": FEATURE_DIM,
        "horizon": 8,
        "action_dim": 3,
        "hidden": 32,
        "dropout": 0.0,
    }
    save_action_refiner(str(path), model, config)
    loaded, loaded_config = load_action_refiner(str(path), device="cpu")
    assert loaded_config["feature_dim"] == FEATURE_DIM
    with torch.no_grad():
        out_model = model(features, base_norm, prior, weights)["delta_phys"]
        out_loaded = loaded(features, base_norm, prior, weights)["delta_phys"]
    assert torch.allclose(out_model, out_loaded, atol=1e-5)


def test_cross_modal_action_decoder_forward_and_loss():
    from dcrm.injection.action_decoder import (
        CrossModalActionDecoder,
        action_decoder_loss,
        features_to_memory_tokens,
    )
    from dcrm.injection.action_refiner import FEATURE_DIM

    torch.manual_seed(0)
    model = CrossModalActionDecoder(hidden=32, heads=4, dropout=0.0)
    features = torch.randn(2, FEATURE_DIM)
    tokens, metadata, reliability = features_to_memory_tokens(features)
    assert tokens.shape == (2, 72, 97)
    assert metadata.shape == (2, 34)
    assert reliability.shape == (2, 72)
    model.set_normalization_from_features(features)
    base_norm = torch.randn(2, 8, 3)
    prior_norm = torch.randn(2, 8, 3)
    weights = torch.ones(2, 8)
    quality = torch.full((2,), 0.5)
    out = model(features, base_norm, prior_norm, weights, quality=quality)
    assert out["delta_phys"].shape == (2, 8, 3)
    assert out["effective_delta"].shape == (2, 8, 3)
    assert out["gate_scene"].shape == (2,)
    assert out["gate_horizon"].shape == (2, 8)
    target = torch.randn(2, 8, 3)
    loss, metrics = action_decoder_loss(
        out, base_norm, target, hard_weight=0.5
    )
    assert "ade" in metrics and "gate" in metrics
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
