"""Unit tests for PRISM-Flow dual memory, anchored flow and critic."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memwam.memflow.action.himeflow import (
    CONTROL_DIM,
    HORIZON,
    retrieve_episode_torch,
)
from memwam.memflow.action.prism_flow import (
    EVIDENCE_DIM,
    PrismFlow,
    memory_prior_step_loss,
    refinement_step_loss,
    sample_prism_correction,
)


def _model() -> PrismFlow:
    return PrismFlow(
        d_model=64,
        tokenizer_layers=2,
        tokenizer_heads=4,
        flow_layers=2,
        flow_heads=4,
        schema_count=8,
        mode_dim=16,
        visual_dim=128,
        agent_count=8,
        memory_decoder_dim=32,
        memory_decoder_layers=1,
        memory_decoder_heads=4,
        prototype_count=16,
        prototype_top_m=4,
        gate_hidden=16,
        critic_hidden=32,
        residual_scale=0.03,
        correction_bound=1.5,
    )


def _scene(model: PrismFlow, batch: int) -> dict[str, torch.Tensor]:
    return model.encode_scene(
        torch.randn(batch, 8, 32, 32),
        torch.randn(batch, 8),
        torch.randn(batch, 36),
        torch.randn(batch, 8, 11),
        torch.ones(batch, 8, dtype=torch.bool),
        torch.randn(batch, 128),
    )


def _retrieval(
    model: PrismFlow,
    scene: dict[str, torch.Tensor],
    base_control: torch.Tensor,
    initial_speed: torch.Tensor,
) -> dict[str, torch.Tensor]:
    bank_keys = torch.randn(24, 64)
    bank_values = torch.zeros(24, HORIZON * CONTROL_DIM)
    bank_values[:, 0::2] = 1.0
    return retrieve_episode_torch(
        scene["memory_query"],
        bank_keys,
        bank_values,
        base_control=base_control,
        initial_speed=initial_speed,
        top_k=4,
        temperature=0.1,
    )


def test_prism_memory_flow_and_critic():
    torch.manual_seed(0)
    model = _model()
    batch = 2
    scene = _scene(model, batch)
    base_control = torch.zeros(batch, HORIZON * CONTROL_DIM)
    initial_speed = torch.full((batch,), 8.0)
    retrieval = _retrieval(model, scene, base_control, initial_speed)
    memory = model.encode_memory(
        scene, retrieval, base_control, initial_speed
    )
    assert retrieval["z_top1"].shape == (batch,)
    assert memory["prior_residual"].shape == (
        batch,
        HORIZON * CONTROL_DIM,
    )
    assert memory["memory_gate"].shape == (batch, 1)
    assert memory["evidence_features"].shape == (batch, EVIDENCE_DIM)
    assert memory["memory_tokens"].shape == (batch, 8, 18)
    target_residual = torch.randn(batch, HORIZON, CONTROL_DIM) * 0.03
    target_pose = torch.zeros(batch, HORIZON, 3)
    target_motion = torch.zeros(batch, HORIZON * CONTROL_DIM)
    target_motion[:, 0::2] = 1.0
    future_agents = torch.zeros(batch, HORIZON, 4, 6)
    future_agents[..., 0] = 8.0
    future_agents[..., 4] = 1.0
    future_mask = torch.zeros(batch, HORIZON, 4, dtype=torch.bool)
    future_mask[:, :, :2] = True
    memory_loss, memory_metrics = memory_prior_step_loss(
        model,
        scene,
        memory,
        base_control,
        target_residual,
        target_pose,
        target_motion,
        future_agents,
        future_mask,
    )
    assert torch.isfinite(memory_loss)
    assert "assignment_loss" in memory_metrics
    memory_loss.backward(retain_graph=True)
    flow_loss, flow_metrics = refinement_step_loss(
        model,
        scene,
        memory,
        base_control,
        target_residual,
        target_pose,
        future_agents,
        future_mask,
    )
    assert torch.isfinite(flow_loss)
    assert "correction_rms" in flow_metrics
    flow_loss.backward()
    sampled = sample_prism_correction(
        model,
        scene,
        memory,
        base_control,
        steps=2,
        init_t0=0.5,
        noise=torch.randn(batch, HORIZON, CONTROL_DIM),
    )
    assert sampled["decoded_pose"].shape == (batch, HORIZON, 3)
    assert torch.isfinite(sampled["decoded_pose"]).all()
    assert torch.isfinite(sampled["correction"]).all()
    model.critic.fit_normalizer(memory["evidence_features"].detach())
    scores = model.critic_scores(scene, memory)
    assert scores["gain"].shape == (batch,)
    assert scores["clearance"].shape == (batch,)
    assert scores["progress"].shape == (batch,)


def test_prototype_memory_initializes_from_bank():
    torch.manual_seed(0)
    model = _model()
    keys = torch.randn(64, 64)
    values = torch.randn(64, HORIZON * CONTROL_DIM)
    model.prototype_memory.initialize_from_bank(keys, values, iterations=3)
    assert torch.isfinite(model.prototype_memory.prototype_keys).all()
    assert torch.isfinite(model.prototype_memory.prototype_values).all()
    assert model.prototype_memory.prototype_values.abs().sum() > 0.0


def test_prism_config_roundtrip():
    model = _model()
    config = model.config_dict()
    restored = PrismFlow(**config)
    assert restored.d_model == model.d_model
    assert restored.prototype_count == model.prototype_count
    assert restored.residual_scale == model.residual_scale
