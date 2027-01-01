"""Unit tests for conditional redundancy diagnostics and VoI memory gating."""

from __future__ import annotations

import numpy as np
import torch

from memwam.data.episodic_memory import EpisodicMemoryBank
from memwam.model.simwam.world_context import (
    WorldContextBridge,
    attach_context_tokens,
)
from memwam.voi.diagnostics import (
    coverage_frontier,
    paired_summary,
    stratified_paired_summary,
)
from memwam.voi.scene_prior import ScenePriorPredictor
from memwam.voi.value_gate import ValueOfInformationGate


def test_scene_prior_outputs_and_per_sample_loss() -> None:
    torch.manual_seed(0)
    prior = ScenePriorPredictor(
        d_model=32,
        heads=4,
        blocks=1,
        register_tokens=4,
        planning_tokens=8,
        action_horizon=8,
        action_dim=3,
        current_agent_dim=11,
        current_agent_slots=8,
        agent_steps=4,
        agent_slots=2,
        agent_feat=6,
    )
    scene_tokens = torch.randn(2, 5, 32)
    scene_mask = torch.ones(2, 5, dtype=torch.bool)
    current_agents = torch.randn(2, 8, 11)
    current_mask = torch.ones(2, 8, dtype=torch.bool)
    out = prior(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        current_agents=current_agents,
        current_agent_mask=current_mask,
    )
    assert out["predicted_registers"].shape == (2, 4, 32)
    assert out["predicted_agents"].shape == (2, 4, 2, 6)
    assert out["predicted_action"].shape == (2, 8, 3)
    loss, metrics = prior.world_loss(
        out,
        torch.randn(2, 4, 32),
        torch.randn(2, 4, 2, 6),
        torch.ones(2, 4, 2, dtype=torch.bool),
        action_target=torch.randn(2, 8, 3),
        action_weight=0.5,
        per_sample=True,
    )
    assert loss.shape == (2,)
    assert metrics["register_mse"].shape == (2,)
    assert torch.isfinite(loss).all()
    loss.mean().backward()
    assert prior.planning_action_head.weight.grad is not None


def test_value_gate_shape_and_bridge_prefix() -> None:
    torch.manual_seed(0)
    gate = ValueOfInformationGate(
        d_model=32,
        heads=4,
        hidden=16,
        memory_top_m=2,
    )
    out = gate(
        scene_summary=torch.randn(2, 32),
        world_registers=torch.randn(2, 4, 32),
        planning_tokens=torch.randn(2, 2, 32),
        scene_registers=torch.randn(2, 4, 32),
        retrieval_similarity=torch.rand(2, 2),
        memory_agreement=torch.rand(2, 1),
    )
    assert out["gate"].shape == (2, 1)
    assert out["value_logit"].shape == (2, 1)
    assert torch.all(out["gate"] > 0.0)
    assert torch.all(out["gate"] < 1.0)
    assert torch.allclose(
        out["expected_value"],
        out["value_logit"] * gate.temperature,
    )


def test_bridge_with_value_gate_and_attach() -> None:
    torch.manual_seed(0)
    bridge = WorldContextBridge(
        d_model=32,
        heads=4,
        blocks=1,
        context_dim=64,
        hidden_dim=32,
        use_value_gate=True,
    ).eval()
    out = bridge(
        world_registers=torch.randn(2, 4, 32),
        scene_summary=torch.randn(2, 32),
        planning_tokens=torch.randn(2, 2, 32),
        scene_registers=torch.randn(2, 4, 32),
        retrieval_similarity=torch.rand(2, 2),
        memory_agreement=torch.rand(2, 1),
    )
    assert "value_logit" in out
    assert out["gate"].shape == (2, 1)
    norms = out["context_tokens"].norm(dim=-1)
    expected = (
        torch.full_like(norms, float(out["context_scale"]))
        * out["gate"]
    )
    assert torch.allclose(norms, expected, atol=1e-4)
    from memwam.model.simwam.action_condition import SimWAMActionCondition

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
    assert attached.context.shape == (2, 11, 64)


def test_diagnostics_paired_and_frontier() -> None:
    off = np.array([1.0, 1.0, 1.0, 1.0])
    on = np.array([0.5, 0.9, 1.1, 1.0])
    summary = paired_summary(off, on)
    assert np.isclose(summary["delta"], -0.125)
    assert summary["wins"] == 2
    assert summary["losses"] == 1
    assert summary["ties"] == 1
    strata = stratified_paired_summary(
        np.array([0.4, 0.2, 0.1, 0.0]),
        off,
        on,
        bins=2,
    )
    assert len(strata) == 2
    frontier = coverage_frontier(
        np.array([0.4, 0.2, 0.1, 0.0]),
        off,
        on,
        coverages=[1.0, 0.5, 0.0],
    )
    assert frontier["coverages"][0]["metric_mean"] == on.mean()
    assert frontier["coverages"][-1]["metric_mean"] == off.mean()
    assert frontier["coverages"][1]["metric_mean"] == np.mean(
        [0.5, 0.9, 1.0, 1.0]
    )


def test_bank_hard_negative_indices(tmp_path) -> None:
    count = 6
    registers = np.ones((count, 2, 8), dtype=np.float16)
    registers[2] = -1.0
    keys = np.eye(count, 8, dtype=np.float32)[:, :8]
    payload = {
        "tokens": np.array([f"t{index}" for index in range(count)]),
        "logs": np.array([f"l{index}" for index in range(count)]),
        "keys": keys,
        "registers": registers,
        "static_tokens": np.zeros(
            (count, 2, 8), dtype=np.float16
        ),
        "agents": np.zeros((count, 4, 2, 6), dtype=np.float16),
        "future_mask": np.ones((count, 4, 2), dtype=np.bool_),
        "actions": np.zeros((count, 8, 3), dtype=np.float32),
    }
    path = tmp_path / "bank.npz"
    np.savez(path, **payload)
    bank = EpisodicMemoryBank(
        str(path), torch.device("cpu"), scene_key_dim=8
    )
    query = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1]])
    target = torch.ones(1, 2, 8)
    hard = bank.hard_negative_indices(
        query,
        target,
        top_m=1,
        query_logs=["query_log"],
        candidate_pool=6,
    )
    assert hard.shape == (1, 1)
    assert int(hard[0, 0]) == 2
