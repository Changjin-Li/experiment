"""Tests for static-structure and strategy prototype memory modules."""

from __future__ import annotations

import numpy as np
import torch

from memwam.memory.prototype.storage import (
    load_static_structure_bank,
    load_strategy_bank,
    save_static_structure_bank,
    save_strategy_bank,
)
from memwam.model.memory.assignment import (
    assignment_balance_loss,
    sinkhorn_assign,
)
from memwam.model.memory.static_structure import (
    StaticStructurePrototypeMemory,
)
from memwam.model.memory.strategy import (
    StrategyPrototypeMemory,
    TrajectoryStrategyTokenizer,
)


def test_sinkhorn_and_diversity_loss() -> None:
    logits = torch.randn(6, 4)
    assignment = sinkhorn_assign(logits, iterations=3)
    assert torch.allclose(
        assignment.sum(dim=1), torch.ones(6), atol=1e-3
    )
    assert torch.isfinite(assignment_balance_loss(assignment.mean(0)))


def test_static_structure_prototype_memory() -> None:
    model = StaticStructurePrototypeMemory(
        d_model=16,
        heads=2,
        key_dim=16,
        num_prototypes=4,
        latent_channels=8,
        patch_t=1,
        patch_h=4,
        patch_w=7,
        latent_frames=1,
        latent_height=8,
        latent_width=14,
        route_in_channels=8,
        route_patch_size=8,
    )
    latent = torch.randn(2, 8, 1, 8, 14)
    route = torch.randn(2, 8, 32, 32)
    out = model(latent, route)
    assert out["keys"].shape == (2, 16)
    assert out["assignment"].shape == (2, 4)
    assert out["reconstructed_latent"].shape == latent.shape
    assert torch.isfinite(out["reconstructed_latent"]).all()


def test_strategy_tokenizer_and_memory() -> None:
    tokenizer = TrajectoryStrategyTokenizer(
        action_horizon=4,
        action_dim=3,
        d_model=16,
        num_codes=8,
    )
    actions = torch.randn(3, 4, 3)
    token_out = tokenizer(actions)
    assert token_out["reconstructed"].shape == actions.shape
    assert token_out["code_indices"].shape == (3,)
    memory = StrategyPrototypeMemory(
        d_model=16,
        heads=2,
        key_dim=16,
        num_prototypes=4,
        num_codes=8,
        agent_dim=11,
        proprio_dim=8,
        context_dim=9,
    )
    out = memory(
        torch.randn(3, 8, 32, 32),
        torch.randn(3, 8, 11),
        torch.ones(3, 8, dtype=torch.bool),
        torch.randn(3, 8),
        torch.randn(3, 9),
    )
    assert out["keys"].shape == (3, 16)
    assert out["prototype_strategy_probs"].shape == (4, 8)
    assert out["record_strategy_log_probs"].shape == (3, 8)


def test_prototype_bank_storage(tmp_path) -> None:
    keys = np.random.randn(4, 8).astype(np.float32)
    tokens = np.random.randn(4, 3, 8).astype(np.float16)
    latents = np.random.randn(4, 2, 1, 4, 4).astype(np.float16)
    usage = np.ones(4, dtype=np.float32) / 4
    members = ["t1", "t2"]
    logs = ["l1", "l2"]
    proto = np.asarray([0, 1], dtype=np.int32)
    static_path = tmp_path / "static.npz"
    save_static_structure_bank(
        str(static_path),
        keys=keys,
        tokens=tokens,
        prototype_latents=latents,
        prototype_usage=usage,
        member_tokens=members,
        member_logs=logs,
        member_proto=proto,
    )
    loaded = load_static_structure_bank(str(static_path))
    assert loaded["keys"].shape == (4, 8)
    assert loaded["member_tokens"] == members
    strategy_path = tmp_path / "strategy.npz"
    save_strategy_bank(
        str(strategy_path),
        keys=keys,
        strategy_probs=np.ones((4, 3), dtype=np.float32) / 3,
        strategy_trajectories=np.random.randn(3, 4, 3).astype(np.float32),
        prototype_usage=usage,
        member_tokens=members,
        member_logs=logs,
        member_proto=proto,
    )
    loaded_strategy = load_strategy_bank(str(strategy_path))
    assert loaded_strategy["strategy_probs"].shape == (4, 3)
    assert loaded_strategy["strategy_trajectories"].shape == (3, 4, 3)
