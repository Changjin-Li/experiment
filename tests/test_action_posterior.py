"""Unit tests for posterior action-memory fusion."""

from __future__ import annotations

import numpy as np

from memwam.injection.latent_init.action_posterior import (
    apply_action_fusion,
    confidence_scale,
    fit_action_fusion_alpha,
    physical_pose_errors,
)


def test_confidence_scale_and_fusion_shapes():
    weights = np.asarray([[1.0, 0.5, 0.25, 0.0]], dtype=np.float32)
    quality = np.asarray([0.8], dtype=np.float32)
    scale = confidence_scale(weights, quality, weight_power=0.0, quality_power=1.0)
    assert scale.shape == (1, 4)
    assert np.allclose(scale[0], 0.8)
    base = np.zeros((2, 4, 3), dtype=np.float32)
    prior = np.ones((2, 4, 3), dtype=np.float32)
    alpha = np.full((4, 3), 0.5, dtype=np.float32)
    fused = apply_action_fusion(
        base,
        prior,
        np.ones((2, 4), dtype=np.float32),
        np.ones(2, dtype=np.float32),
        alpha,
    )
    assert fused.shape == base.shape
    assert np.allclose(fused, 0.5, atol=1e-6)


def test_fit_action_fusion_alpha_recovers_optimal_weight():
    rng = np.random.default_rng(0)
    base = np.zeros((8, 4, 3), dtype=np.float32)
    target = rng.normal(scale=0.2, size=base.shape).astype(np.float32)
    prior = base + 0.5 * target
    alpha = fit_action_fusion_alpha(
        prior,
        base,
        target,
        np.ones((8, 4), dtype=np.float32),
        np.ones(8, dtype=np.float32),
    )
    assert alpha.shape == (4, 3)
    assert np.allclose(alpha, 1.0, atol=0.1)
    errors = physical_pose_errors(prior, target)
    assert errors["ade"] > 0.0
    assert errors["fde"] > 0.0
