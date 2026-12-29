"""Unit tests for the safety-constrained low-dimensional action policy."""

from __future__ import annotations

import numpy as np
import torch

from memwam.memflow.action.safe_action_policy import (
    BEV_RISK_FEATURE_NAMES,
    KinematicLimits,
    SafeActionPolicy,
    apply_safe_action,
    build_bev_risk_features,
    build_policy_features,
    extrapolate_policy_pose,
    kinematic_feasibility,
    safe_action_policy_loss,
    select_beta_indices,
    trajectory_kinematic_metrics,
)


def _base_pose() -> np.ndarray:
    x = np.linspace(0.5, 4.0, 8, dtype=np.float32)
    return np.stack(
        [x, np.zeros_like(x), np.zeros_like(x)], axis=-1
    )[None, :, :]


def test_extrapolate_zero_is_identity_and_positive_extends():
    base = _base_pose()
    np.testing.assert_allclose(extrapolate_policy_pose(base[0], 0.0), base[0])
    extended = extrapolate_policy_pose(base[0], 0.15)
    assert extended[-1, 0] > base[0, -1, 0]
    assert np.allclose(extended[:, 1:], base[0, :, 1:])


def test_lateral_correction_bounded_and_kinematically_feasible():
    base = _base_pose()
    refined = apply_safe_action(
        base,
        np.asarray([0.0], dtype=np.float32),
        lateral=np.asarray([0.05], dtype=np.float32),
        yaw_bias=np.asarray([0.01], dtype=np.float32),
    )
    assert np.isfinite(refined).all()
    assert abs(float(refined[0, -1, 1])) <= 0.05 + 1e-5
    limits = KinematicLimits()
    keep, diagnostics = kinematic_feasibility(base, refined, limits)
    assert bool(keep[0])
    metrics = trajectory_kinematic_metrics(refined)
    assert metrics["curvature"][0] <= limits.max_curvature
    assert "lateral_accel" in diagnostics


def test_policy_forward_loss_and_fallback_selection():
    model = SafeActionPolicy(
        input_dim=16, hidden_dim=32, candidate_betas=(0.0, 0.15, 0.30, 0.50)
    )
    features = torch.zeros(4, 16)
    outputs = model(features)
    assert outputs["utility"].shape == (4, 4)
    assert outputs["risk_logits"].shape == (4, 4)
    assert outputs["lateral"].shape == (4, 2)
    target_utility = torch.zeros(4, 4)
    target_unsafe = torch.zeros(4, 4)
    loss, metrics = safe_action_policy_loss(
        outputs, target_utility, target_unsafe
    )
    assert torch.isfinite(loss)
    assert "risk_loss" in metrics
    chosen = select_beta_indices(
        utility=np.zeros((4, 4), dtype=np.float32),
        risk_logits=np.full((4, 4), 10.0, dtype=np.float32),
        candidate_betas=(0.0, 0.15, 0.30, 0.50),
        risk_weight=0.005,
        margin=0.005,
        max_risk=0.2,
        max_beta=0.30,
    )
    assert chosen.tolist() == [0, 0, 0, 0]


def test_bev_risk_features_and_candidate_risk_head():
    base = _base_pose()
    route_bev = np.zeros((1, 8, 32, 32), dtype=np.float32)
    route_bev[:, 0] = 0.8
    route_bev[:, 1] = 1.0
    route_bev[:, 3] = 0.4
    route_bev[:, 4] = 0.1
    route_bev[:, 5] = 0.9
    route_bev[:, 6] = 0.7
    route_bev[:, 7] = 0.5
    features = build_bev_risk_features(route_bev, base)
    assert features.shape == (1, 4, len(BEV_RISK_FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert abs(float(features[0, 0, 0]) - 0.8) < 1e-4
    assert abs(float(features[0, 1, 30])) > 0.5
    model = SafeActionPolicy(
        input_dim=16,
        hidden_dim=32,
        candidate_betas=(0.0, 0.15, 0.30, 0.50),
        bev_dim=len(BEV_RISK_FEATURE_NAMES),
        bev_hidden=16,
    )
    outputs = model(
        torch.zeros(1, 16),
        bev_risk=torch.from_numpy(features),
    )
    assert outputs["utility"].shape == (1, 4)
    assert outputs["risk_logits"].shape == (1, 4)


def test_policy_features_shape():
    proprio = np.zeros((3, 8), dtype=np.float32)
    context = np.zeros((3, 9), dtype=np.float32)
    quality = np.ones((3,), dtype=np.float32)
    base_norm = np.zeros((3, 8, 3), dtype=np.float32)
    history = np.zeros((3, 36), dtype=np.float32)
    features = build_policy_features(
        proprio, context, quality, base_norm, history
    )
    assert features.shape == (3, 8 + 9 + 1 + 24 + 36)
