"""Unit tests for action-interventional memory modules."""

from __future__ import annotations

import numpy as np
import torch

from memwam.data.episodic_memory import EpisodicMemoryBank
from memwam.intervention.action_intervention import ActionInterventionHead
from memwam.intervention.pairing import select_intervention_memory
from memwam.model.simwam.world_context import WorldImagination


def test_action_intervention_head_and_no_memory_baseline() -> None:
    torch.manual_seed(0)
    head = ActionInterventionHead(
        d_model=32,
        heads=4,
        blocks=1,
        register_tokens=4,
        planning_tokens=8,
        action_horizon=8,
        action_dim=3,
    )
    scene_tokens = torch.randn(2, 5, 32)
    scene_mask = torch.ones(2, 5, dtype=torch.bool)
    memory_tokens = torch.randn(2, 6, 32)
    action = torch.randn(2, 8, 3)
    with_memory = head(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        action_tokens=action,
        memory_tokens=memory_tokens,
    )
    without_memory = head(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        action_tokens=action,
        memory_tokens=None,
    )
    assert with_memory["predicted_registers"].shape == (2, 4, 32)
    assert with_memory["predicted_action"].shape == (2, 8, 3)
    assert without_memory["predicted_registers"].shape == (2, 4, 32)
    assert not torch.equal(
        with_memory["predicted_registers"],
        without_memory["predicted_registers"],
    )
    target_registers = torch.randn(2, 4, 32)
    loss, metrics = head.outcome_loss(
        with_memory,
        target_registers,
        action_target=action,
        action_weight=0.5,
        per_sample=True,
    )
    assert loss.shape == (2,)
    assert metrics["register_mse"].shape == (2,)
    assert torch.isfinite(loss).all()
    loss.mean().backward()
    assert head.planning_action_head.weight.grad is not None


def test_world_imagination_includes_memory_action_tokens() -> None:
    torch.manual_seed(0)
    model = WorldImagination(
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
    ).eval()
    scene_tokens = torch.randn(2, 5, 32)
    scene_mask = torch.ones(2, 5, dtype=torch.bool)
    current_agents = torch.randn(2, 8, 11)
    current_mask = torch.ones(2, 8, dtype=torch.bool)
    memory = {
        "registers": torch.randn(2, 2, 4, 32),
        "agents": torch.randn(2, 2, 4, 2, 6),
        "future_mask": torch.ones(2, 2, 4, 2, dtype=torch.bool),
        "keys": torch.randn(2, 2, 16),
        "actions": torch.randn(2, 2, 8, 3),
    }
    with_actions = model(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        current_agents=current_agents,
        current_agent_mask=current_mask,
        memory=memory,
    )
    memory_no_actions = dict(memory)
    memory_no_actions["actions"] = torch.zeros_like(memory["actions"])
    no_actions = model(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        current_agents=current_agents,
        current_agent_mask=current_mask,
        memory=memory_no_actions,
    )
    assert with_actions["memory_tokens"].shape == (
        2,
        with_actions["memory_tokens"].shape[1],
        32,
    )
    assert not torch.equal(
        with_actions["memory_tokens"], no_actions["memory_tokens"]
    )


def test_select_intervention_memory_prefers_discrepant_action(tmp_path) -> None:
    count = 6
    registers = np.ones((count, 2, 8), dtype=np.float16)
    registers[2] = -1.0
    actions = np.zeros((count, 8, 3), dtype=np.float32)
    actions[2] = 2.0
    keys = np.eye(count, 8, dtype=np.float32)
    payload = {
        "tokens": np.array([f"t{index}" for index in range(count)]),
        "logs": np.array([f"l{index}" for index in range(count)]),
        "keys": keys,
        "registers": registers,
        "static_tokens": np.zeros((count, 2, 8), dtype=np.float16),
        "agents": np.zeros((count, 4, 2, 6), dtype=np.float16),
        "future_mask": np.ones((count, 4, 2), dtype=np.bool_),
        "actions": actions,
    }
    path = tmp_path / "bank.npz"
    np.savez(path, **payload)
    bank = EpisodicMemoryBank(
        str(path), torch.device("cpu"), scene_key_dim=8
    )
    query = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1]])
    target_registers = torch.ones(1, 2, 8)
    target_actions = torch.zeros(1, 8, 3)
    indices = select_intervention_memory(
        bank,
        query,
        target_registers,
        target_actions,
        top_m=1,
        query_logs=["query_log"],
        candidate_pool=6,
    )
    assert indices.shape == (1, 1)
    assert int(indices[0, 0]) == 2
