"""Unit tests for PRISM-Route memory features and causal agent risk."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memwam.memflow.action.himeflow import (
    CONTROL_DIM,
    HORIZON,
    retrieve_episode_torch,
)
from memwam.memflow.action.prism_route import (
    AGENT_RISK_DIM,
    MEMORY_FEATURE_DIM,
    agent_safety_features,
    build_memory_features,
    project_memory_beta,
)


def _base_pose(batch: int) -> torch.Tensor:
    forward = torch.linspace(4.0, 32.0, HORIZON)[None, :, None].expand(
        batch, HORIZON, 1
    )
    xy = torch.cat(
        [forward, torch.zeros(batch, HORIZON, 1)], dim=-1
    )
    yaw = torch.zeros(batch, HORIZON, 1)
    return torch.cat([xy, yaw], dim=-1).expand(batch, -1, -1).clone()


def test_project_memory_beta_recovers_extension():
    base = _base_pose(3)
    steps = torch.arange(1, HORIZON + 1, dtype=torch.float32) / 2.0
    last = base[:, -1, :2] - base[:, -2, :2]
    beta_true = torch.tensor([0.0, 0.15, 0.30])
    prior = base.clone()
    prior[:, :, :2] = (
        base[:, :, :2]
        + beta_true[:, None, None] * steps[None, :, None] * last[:, None, :]
    )
    beta, fit_rmse = project_memory_beta(prior, base)
    assert torch.allclose(beta, beta_true, atol=1e-4)
    assert float(fit_rmse.max()) < 2e-4


def test_agent_safety_features_clearance_and_empty():
    poses = _base_pose(2)
    agents = torch.zeros(2, 8, 11)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    empty = agent_safety_features(poses, agents, mask)
    assert empty.shape == (2, AGENT_RISK_DIM)
    assert torch.isfinite(empty).all()
    agents[:, 0, 0] = 0.5
    agents[:, 0, 1] = 0.0
    agents[:, 0, 5] = 1.0
    agents[:, 0, 6] = 0.5
    mask[:, 0] = True
    risky = agent_safety_features(poses, agents, mask)
    assert risky.shape == (2, AGENT_RISK_DIM)
    assert float(risky[0, 0]) < float(empty[0, 0])


def test_build_memory_features_shape():
    batch = 2
    memory_output = {
        "evidence_features": torch.randn(batch, 18),
        "memory_gate": torch.rand(batch, 1),
        "prior_residual": torch.randn(
            batch, HORIZON, CONTROL_DIM
        ) * 0.02,
        "episodic_prior": torch.randn(
            batch, HORIZON * CONTROL_DIM
        ) * 0.02,
        "prototype_prior": torch.randn(
            batch, HORIZON * CONTROL_DIM
        ) * 0.02,
    }
    base = _base_pose(batch)
    prior = base.clone()
    prior[:, :, 0] = prior[:, :, 0] + 0.5
    agents = torch.zeros(batch, 8, 11)
    mask = torch.zeros(batch, 8, dtype=torch.bool)
    features = build_memory_features(
        memory_output,
        prior,
        base,
        agents,
        mask,
        residual_scale=0.03,
    )
    assert features.shape == (batch, MEMORY_FEATURE_DIM)
    assert torch.isfinite(features).all()


def test_retrieval_evidence_keys():
    torch.manual_seed(0)
    batch = 2
    query = torch.randn(batch, 16)
    bank_keys = torch.randn(32, 16)
    bank_values = torch.zeros(32, HORIZON * CONTROL_DIM)
    bank_values[:, 0::2] = 1.0
    base_control = torch.zeros(batch, HORIZON * CONTROL_DIM)
    speed = torch.full((batch,), 8.0)
    retrieval = retrieve_episode_torch(
        query,
        bank_keys,
        bank_values,
        base_control=base_control,
        initial_speed=speed,
        top_k=4,
        temperature=0.1,
    )
    for key in (
        "similarity_mean",
        "similarity_std",
        "z_top1",
        "z_weighted",
        "entropy",
        "top1_weight",
    ):
        assert key in retrieval
        assert torch.isfinite(retrieval[key]).all()
