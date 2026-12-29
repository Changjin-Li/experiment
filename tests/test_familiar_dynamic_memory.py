"""Tests for the familiarity-calibrated dynamic memory action policy."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from memwam.memflow.action.familiar_dynamic_memory import (
    FamiliarDynamicMemoryPolicy,
    familiar_dynamic_memory_loss,
)


def _batch(batch: int = 4, candidates: int = 8):
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(batch, 8, 3, generator=generator) * 0.2 - 0.8
    anchor = base + torch.randn(batch, 8, 3, generator=generator) * 0.05
    cand_residual = torch.randn(batch, candidates, 8, 3, generator=generator) * 0.05
    cand_valid = torch.ones(batch, candidates, dtype=torch.bool)
    cand_valid[0, -1] = False
    return {
        "base_norm": base,
        "target_norm": base + torch.randn(batch, 8, 3, generator=generator) * 0.02,
        "query_history": torch.randn(batch, 36, generator=generator),
        "query_anchor": anchor,
        "cand_history": torch.randn(batch, candidates, 36, generator=generator),
        "cand_residual": cand_residual,
        "cand_valid": cand_valid,
        "scene_features": torch.randn(batch, 19, generator=generator),
        "static_features": torch.randn(batch, 64, generator=generator),
    }


def test_policy_forward_loss_and_masking():
    model = FamiliarDynamicMemoryPolicy(
        static_dim=64,
        d_model=32,
        heads=4,
        layers=2,
        hypotheses=1,
    )
    batch = _batch()
    outputs = model(
        base_norm=batch["base_norm"],
        query_history=batch["query_history"],
        query_anchor=batch["query_anchor"],
        cand_history=batch["cand_history"],
        cand_residual=batch["cand_residual"],
        cand_valid=batch["cand_valid"],
        scene_features=batch["scene_features"],
        static_features=batch["static_features"],
    )
    assert outputs["delta_phys"].shape == (4, 1, 8, 3)
    assert outputs["gate"].shape == (4,)
    assert torch.all((outputs["gate"] >= 0.0) & (outputs["gate"] <= 1.0))
    weights = outputs["candidate_weights"]
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert float(weights[0, -1]) == 0.0
    loss, metrics, _ = familiar_dynamic_memory_loss(
        outputs,
        base_norm=batch["base_norm"],
        target_norm=batch["target_norm"],
        query_anchor=batch["query_anchor"],
        cand_residual=batch["cand_residual"],
        cand_valid=batch["cand_valid"],
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert float(metrics["base_ade"]) >= 0.0
    assert 0.0 <= float(metrics["gate_mean"]) <= 1.0


def test_base_fallback_with_zero_residual():
    model = FamiliarDynamicMemoryPolicy(
        static_dim=64,
        d_model=32,
        heads=4,
        layers=2,
        hypotheses=1,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    batch = _batch()
    outputs = model(
        base_norm=batch["base_norm"],
        query_history=batch["query_history"],
        query_anchor=batch["query_anchor"],
        cand_history=batch["cand_history"],
        cand_residual=batch["cand_residual"],
        cand_valid=batch["cand_valid"],
        scene_features=batch["scene_features"],
        static_features=batch["static_features"],
    )
    assert torch.allclose(
        outputs["delta_phys"].detach(),
        torch.zeros_like(outputs["delta_phys"].detach()),
    )
    assert np.allclose(outputs["gate"].detach().numpy(), 0.5)
