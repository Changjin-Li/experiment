"""Unit tests for episodic world model, bridge and mixture-flow prior."""

from __future__ import annotations

import torch

from memwam.model.memory.action_prior import SceneActionPrior
from memwam.model.simwam.action_condition import SimWAMActionCondition
from memwam.model.simwam.action_flow import flow_action_state
from memwam.model.simwam.world_context import (
    WorldContextBridge,
    WorldImagination,
    attach_context_tokens,
)


def _world_model() -> WorldImagination:
    return WorldImagination(
        d_model=32,
        key_dim=16,
        heads=4,
        blocks=1,
        register_tokens=4,
        memory_top_m=2,
        fallback_tokens=2,
        group_blocks=1,
        decode_blocks=1,
        current_agent_dim=11,
        current_agent_slots=8,
        agent_steps=4,
        agent_slots=2,
        agent_feat=6,
    )


def _memory(batch: int = 2):
    generator = torch.Generator().manual_seed(1)
    return {
        "registers": torch.randn(
            batch, 2, 4, 32, generator=generator
        ),
        "agents": torch.randn(
            batch, 2, 4, 2, 6, generator=generator
        ),
        "future_mask": torch.ones(
            batch, 2, 4, 2, dtype=torch.bool
        ),
        "keys": torch.randn(batch, 2, 16, generator=generator),
        "actions": torch.randn(
            batch, 2, 8, 3, generator=generator
        ),
    }


def test_world_imagination_memory_and_fallback() -> None:
    torch.manual_seed(0)
    model = _world_model().eval()
    scene_tokens = torch.randn(2, 5, 32)
    scene_mask = torch.ones(2, 5, dtype=torch.bool)
    current_agents = torch.randn(2, 8, 11)
    current_mask = torch.ones(2, 8, dtype=torch.bool)
    memory = _memory()
    with_memory = model(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        current_agents=current_agents,
        current_agent_mask=current_mask,
        memory=memory,
    )
    assert with_memory["predicted_registers"].shape == (2, 4, 32)
    assert with_memory["predicted_agents"].shape == (2, 4, 2, 6)
    assert with_memory["memory_registers"].shape == (2, 4, 32)
    without_memory = model(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        current_agents=current_agents,
        current_agent_mask=current_mask,
        memory=None,
    )
    assert without_memory["predicted_registers"].shape == (2, 4, 32)
    assert not torch.equal(
        with_memory["predicted_registers"],
        without_memory["predicted_registers"],
    )
    target_registers = torch.randn(2, 4, 32)
    target_agents = torch.randn(2, 4, 2, 6)
    target_mask = torch.ones(2, 4, 2, dtype=torch.bool)
    loss, metrics = model.world_loss(
        with_memory,
        target_registers,
        target_agents,
        target_mask,
    )
    assert torch.isfinite(loss)
    assert "register_mse" in metrics
    loss.backward()
    assert model.register_head[-1].weight.grad is not None


def test_world_context_bridge_and_attach() -> None:
    torch.manual_seed(0)
    bridge = WorldContextBridge(
        d_model=32,
        heads=4,
        blocks=1,
        context_dim=64,
        hidden_dim=32,
    ).eval()
    world_registers = torch.randn(2, 4, 32)
    summary = torch.randn(2, 32)
    out = bridge(
        world_registers=world_registers,
        scene_summary=summary,
        retrieval_similarity=torch.rand(2, 4),
        memory_agreement=torch.rand(2, 1),
    )
    assert out["context_tokens"].shape == (2, 5, 64)
    assert out["context_mask"].shape == (2, 5)
    assert out["gate"].shape == (2, 1)
    assert torch.all(out["gate"] > 0.0)
    assert torch.all(out["gate"] < 1.0)
    norms = out["context_tokens"].norm(dim=-1)
    expected = (
        torch.full_like(norms, float(out["context_scale"]))
        * out["gate"]
    )
    assert torch.allclose(norms, expected, atol=1e-4)
    condition = SimWAMActionCondition(
        context=torch.zeros(1, 4, 64),
        context_mask=torch.ones(1, 4, dtype=torch.bool),
        video_kv_cache=[],
        attention_mask=torch.zeros(6, 6, dtype=torch.bool),
        video_seq_len=4,
        action_seq_len=2,
        fuse_flag=False,
    )
    attached = attach_context_tokens(
        condition, out["context_tokens"], out["context_mask"]
    )
    assert attached.context.shape == (2, 9, 64)
    assert attached.context_mask.shape == (2, 9)
    assert torch.all(attached.context_mask)
    assert attached.video_seq_len == 4
    assert attached.action_seq_len == 2


def test_scene_action_prior_mixture_flow() -> None:
    torch.manual_seed(0)
    prior = SceneActionPrior(
        d_model=32,
        heads=4,
        blocks=1,
        action_horizon=8,
        action_dim=3,
        condition_dim=32,
        frequency_dim=32,
        component_hidden=32,
    )
    condition = torch.randn(2, 5, 32)
    cond_mask = torch.ones(2, 5, dtype=torch.bool)
    exemplar = torch.randn(2, 2, 8, 3)
    target = torch.randn(2, 8, 3)
    loss, metrics = prior.flow_loss(
        target, condition, cond_mask, exemplar
    )
    assert torch.isfinite(loss)
    assert "flow" in metrics and "mixture_ce" in metrics
    loss.backward()
    assert prior.component_mean_head[-1].weight.grad is not None
    weights = prior.mixture_weights(condition, cond_mask, exemplar)
    assert weights.shape == (2, 3)
    assert torch.allclose(
        weights.sum(dim=-1), torch.ones(2), atol=1e-5
    )
    selection = torch.rand(2, 3)
    sample, components = prior.sample(
        condition.detach(),
        cond_mask,
        exemplar.detach(),
        noise=torch.randn(2, 8, 3),
        steps=4,
        selection_noise=selection,
    )
    assert sample.shape == (2, 8, 3)
    assert components.shape == (2,)
    assert torch.isfinite(sample).all()
    empty = torch.zeros(2, 0, 8, 3)
    sample_fallback, _ = prior.sample(
        condition.detach(),
        cond_mask,
        empty,
        noise=torch.randn(2, 8, 3),
        steps=4,
        selection_noise=selection[:, :1],
    )
    assert sample_fallback.shape == (2, 8, 3)


def test_flow_action_state_interpolation() -> None:
    prior = torch.ones(2, 8, 3)
    noise = torch.zeros(2, 8, 3)
    state = flow_action_state(prior, 0.5, noise)
    assert torch.allclose(state, torch.full_like(prior, 0.5))
    sigma = torch.tensor([0.0, 1.0])
    state = flow_action_state(prior, sigma, noise)
    assert torch.allclose(state[0], prior[0])
    assert torch.allclose(state[1], noise[1])
