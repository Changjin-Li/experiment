"""Unit tests for HiMeFlow scene tokenizer, memory retrieval and control flow."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from memwam.memflow.action.himeflow import (
    CONTROL_DIM,
    HORIZON,
    HiMeFlow,
    decode_control_torch,
    future_margin_torch,
    inverse_control_numpy,
    retrieve_episode_torch,
    sample_control_residual,
)


def _model() -> HiMeFlow:
    return HiMeFlow(
        d_model=64,
        tokenizer_layers=2,
        tokenizer_heads=4,
        flow_layers=2,
        flow_heads=4,
        schema_count=8,
        mode_dim=16,
        visual_dim=128,
        agent_count=8,
    )


def test_control_inverse_and_decode_round_trip():
    controls = torch.zeros(1, HORIZON, CONTROL_DIM)
    controls[..., 0] = torch.linspace(0.2, 0.5, HORIZON)
    controls[..., 1] = torch.linspace(0.0, 0.05, HORIZON)
    decoded = decode_control_torch(controls)
    assert decoded.shape == (1, HORIZON, 3)
    inverted = inverse_control_numpy(decoded.numpy())
    assert inverted.shape == (1, HORIZON, CONTROL_DIM)
    reconstructed = decode_control_torch(torch.from_numpy(inverted))
    error = torch.linalg.norm(
        reconstructed[..., :2] - decoded[..., :2], dim=-1
    )
    assert float(error.mean()) < 0.1


def test_scene_encode_retrieve_and_sample():
    model = _model()
    batch = 3
    scene = model.encode_scene(
        torch.randn(batch, 8, 32, 32),
        torch.randn(batch, 8),
        torch.randn(batch, 36),
        torch.randn(batch, 8, 11),
        torch.ones(batch, 8, dtype=torch.bool),
        torch.randn(batch, 128),
    )
    assert scene["tokens"].shape == (batch, 30, 64)
    assert scene["pooled"].shape == (batch, 64)
    assert scene["memory_query"].shape == (batch, 64)
    assert "vq_loss" in scene
    bank_keys = torch.randn(12, 64)
    bank_values = torch.randn(12, HORIZON * CONTROL_DIM)
    retrieval = retrieve_episode_torch(
        scene["memory_query"],
        bank_keys,
        bank_values,
        top_k=4,
        temperature=0.1,
    )
    assert retrieval["memory_tokens"].shape == (batch, 4, 18)
    assert retrieval["prior_residual"].shape == (
        batch,
        HORIZON * CONTROL_DIM,
    )
    base_control = torch.zeros(batch, HORIZON * CONTROL_DIM)
    sampled = sample_control_residual(
        model,
        scene,
        retrieval["memory_tokens"],
        retrieval["prior_residual"],
        base_control,
        steps=2,
        init_t0=0.5,
        residual_scale=0.6,
        noise=torch.randn(batch, HORIZON, CONTROL_DIM),
        mode_noise=torch.randn(batch, 16),
    )
    assert sampled["decoded_pose"].shape == (batch, HORIZON, 3)
    assert torch.isfinite(sampled["decoded_pose"]).all()


def test_retrieval_masks_same_log_and_future_margin():
    query = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    )
    keys = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    )
    values = torch.zeros(3, 16)
    retrieval = retrieve_episode_torch(
        query,
        keys,
        values,
        top_k=2,
        query_log_ids=torch.tensor([0, 1]),
        bank_log_ids=torch.tensor([0, 1, 2]),
    )
    assert retrieval["indices"][0, 0].item() == 2
    assert retrieval["indices"][1, 0].item() == 0
    decoded = torch.zeros(1, HORIZON, 3)
    future_agents = torch.zeros(1, HORIZON, 4, 6)
    future_agents[..., 0] = 5.0
    future_agents[..., 4] = 1.0
    future_mask = torch.zeros(1, HORIZON, 4, dtype=torch.bool)
    future_mask[:, :, :2] = True
    margin = future_margin_torch(decoded, future_agents, future_mask)
    assert margin["soft_min_clearance"].shape == (1,)
    assert margin["risk_loss"].shape == ()
    assert torch.isfinite(margin["risk_loss"])
