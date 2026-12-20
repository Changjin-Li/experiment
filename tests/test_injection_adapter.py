"""Tests for the uncertainty-aware spectral memory adapter."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from memwam.injection import (
    SpectralMemoryAdapter,
    apply_band_filter,
    band_relative_mse,
    memory_conditioned_rollout,
    radial_band_masks,
    retime_latent,
)
from memwam.injection.action_memory import (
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


def test_spatial_gain_map_filter_and_adapter():
    latents = torch.randn(2, 4, 3, 8, 12)
    masks = radial_band_masks(8, 12, 4, latents.device)
    spatial_weights = torch.ones(2, 4, 3, 8, 12)
    restored = apply_band_filter(latents, spatial_weights, masks=masks)
    assert torch.allclose(restored, latents, atol=1e-4)
    adapter = SpectralMemoryAdapter(
        context_dim=9,
        latent_channels=4,
        latent_frames=3,
        bands=3,
        hidden=16,
        rank=2,
        grid=(2, 3),
        beta_min=0.05,
        beta_max=0.8,
        spatial_gains=1,
    )
    out = adapter(
        memory=latents,
        current=latents[:, :, 0:1],
        context=torch.randn(2, 9),
        frame_confidence=torch.ones(2, 3),
    )
    assert out["band_gain_map"] is not None
    assert out["band_gain_map"].shape == (2, 3, 3, 8, 12)
    assert torch.isfinite(out["memory_prior"]).all()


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
    from memwam.injection.action_refiner import (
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
    from memwam.injection.action_refiner import (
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


def _load_stratify_module():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    path = root / "scripts" / "stratify_memory_samples.py"
    spec = importlib.util.spec_from_file_location("stratify_memory_samples", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stratify_args(**overrides):
    from argparse import Namespace

    values = {
        "action_min_quality": 0.6,
        "action_min_retrieval_score": 0.35,
        "action_min_geometry_score": 0.8,
        "action_min_segment_reliability": 0.55,
        "action_min_sidecar_reliability": 0.45,
        "action_min_appearance_score": 0.9,
        "action_max_dpos": 0.6,
        "action_max_dyaw": 0.06,
        "action_speed_ratio_min": 0.75,
        "action_speed_ratio_max": 1.3,
        "action_min_valid_visits": 1.0,
        "action_min_consistency": 0.65,
        "action_require_sidecar_applied": 1,
        "pairs_min_retrieval_score": 0.35,
        "pairs_min_geometry_score": 0.8,
        "pairs_min_segment_reliability": 0.55,
        "pairs_min_progress_confidence": 0.6,
        "pairs_min_appearance_score": 0.9,
        "pairs_max_dpos": 0.35,
        "pairs_max_dyaw": 0.05,
        "pairs_speed_ratio_min": 0.8,
        "pairs_speed_ratio_max": 1.25,
        "pairs_min_frame_confidence": 0.5,
        "pairs_min_clip_reliability": 0.25,
        "pairs_min_clip_coverage": 0.5,
    }
    values.update(overrides)
    return Namespace(**values)


def test_stratify_action_and_pair_masks(tmp_path):
    from memwam.injection.action_refiner import (
        BASE_METADATA_DIM,
        LATENT_FEATURE_DIM,
        METADATA_DIM,
    )

    module = _load_stratify_module()
    metadata = np.zeros((2, METADATA_DIM), dtype=np.float32)
    good_meta = metadata[0]
    good_meta[0:5] = [0.6, 0.85, 0.85, 0.5, 1.0]
    good_meta[5:14] = [
        0.5,
        0.9,
        0.7,
        0.75,
        10.0 / 24.0,
        0.95,
        0.1 / 2.0,
        0.01 / 0.15,
        1.0 / 2.0,
    ]
    good_meta[BASE_METADATA_DIM + 9] = 0.8
    bad_meta = metadata[1]
    bad_meta[0:5] = [0.3, 0.4, 0.4, 0.5, 0.0]
    bad_meta[5:14] = [0.25, 0.5, 0.4, 0.4, 2.0 / 24.0, 0.7, 0.5, 0.05, 1.0 / 2.0]
    features = np.zeros((2, LATENT_FEATURE_DIM + METADATA_DIM), dtype=np.float32)
    features[:, LATENT_FEATURE_DIM:] = metadata
    data = {
        "features": features,
        "quality": np.asarray([0.8, 0.3], dtype=np.float32),
    }
    components = module.action_reliability_components(data)
    assert abs(float(components["dpos"][0]) - 0.1) < 1e-3
    assert abs(float(components["dyaw"][0]) - 0.01) < 1e-3
    assert abs(float(components["speed_ratio"][0]) - 1.0) < 1e-3
    assert abs(float(components["n_valid_visits"][0]) - 10.0) < 1e-3
    assert abs(float(components["consistency"][0]) - 0.8) < 1e-4
    args = _stratify_args()
    assert module.action_high_mask(components, args).tolist() == [True, False]

    record_conf = {
        "retrieval_score": 0.5,
        "geometry_score": 0.9,
        "segment_reliability": 0.7,
        "progress_confidence": 0.75,
        "appearance_score": 0.95,
        "n_valid_visits": 5,
        "dpos": 0.1,
        "dyaw": 0.01,
        "speed_ratio": 1.0,
    }
    high_clip = np.ones((4, 3, 8, 12), dtype=np.float16)
    low_clip = np.zeros((4, 3, 8, 12), dtype=np.float16)
    np.savez(tmp_path / "high.npz", latents=high_clip, reliability=np.ones((3, 8, 12)))
    np.savez(tmp_path / "low.npz", latents=low_clip, reliability=np.zeros((3, 8, 12)))
    records = [
        {
            "confidence": dict(record_conf),
            "frame_confidence": [0.7, 0.7, 0.7],
            "memory_latent": str(tmp_path / "high.npz"),
        },
        {
            "confidence": dict(record_conf),
            "frame_confidence": [0.7, 0.7, 0.7],
            "memory_latent": str(tmp_path / "low.npz"),
        },
    ]
    pair_components = module.pairs_reliability_components(records)
    assert abs(float(pair_components["clip_mean_reliability"][0]) - 1.0) < 1e-5
    assert float(pair_components["clip_coverage"][1]) == 0.0
    assert module.pairs_high_mask(pair_components, args).tolist() == [True, False]
