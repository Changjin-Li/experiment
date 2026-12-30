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
from memwam.model.memory.prototype_retrieval import PrototypeLogIndex
from memwam.model.memory.slot_fusion import CompetitiveSlotAttention
from memwam.model.memory.static_injection import PSSFVideoMemoryRollout
from memwam.model.memory.strategy import (
    StrategyPrototypeMemory,
    TrajectoryStrategyTokenizer,
)
from memwam.model.memory.strategy_injection import (
    HSHFStrategyMemoryInjection,
)
from memwam.model.simwam.memory_init import (
    action_clean_prediction,
    memory_action_state,
    memory_video_state,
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


class _DummyStaticEncoder(torch.nn.Module):
    def __init__(self, d_model: int, key_dim: int) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.d_model = d_model
        self.key_dim = key_dim

    def forward(self, *args):
        batch = args[0].shape[0]
        tokens = self.anchor.expand(batch, 4, self.d_model)
        keys = torch.ones(batch, self.key_dim)
        return tokens, keys


class _DummyBehaviorEncoder(torch.nn.Module):
    def __init__(self, key_dim: int) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.key_dim = key_dim

    def forward(self, *args):
        batch = args[0].shape[0]
        return torch.ones(batch, self.key_dim)


def test_competitive_slot_attention() -> None:
    layer = CompetitiveSlotAttention(
        d_model=16, heads=2, num_slots=4, rounds=2
    )
    tokens = torch.randn(2, 7, 16)
    mask = torch.ones(2, 7, dtype=torch.bool)
    slots = layer(tokens, token_mask=mask)
    assert slots.shape == (2, 4, 16)
    assert torch.isfinite(slots).all()


def test_video_memory_injection_modes() -> None:
    log_index = PrototypeLogIndex(
        ["log_a", "log_b"], [0, 1], 3
    )
    model = PSSFVideoMemoryRollout(
        query_encoder=_DummyStaticEncoder(16, 8),
        bank_keys=torch.randn(3, 8),
        bank_tokens=torch.randn(3, 4, 16),
        log_index=log_index,
        d_model=16,
        heads=2,
        key_dim=8,
        visual_dim=8,
        retrieval_top_m=2,
        num_slots=4,
        slot_rounds=1,
        rollout_steps=2,
        latent_channels=4,
        patch_t=1,
        patch_h=2,
        patch_w=2,
        latent_frames=1,
        latent_height=4,
        latent_width=4,
    )
    inputs = {
        "route_bev": torch.randn(2, 8, 32, 32),
        "agent_features": torch.randn(2, 8, 11),
        "agent_mask": torch.ones(2, 8, dtype=torch.bool),
        "proprio": torch.randn(2, 8),
        "context": torch.randn(2, 9),
        "visual_features": torch.randn(2, 8),
        "static_latent": torch.randn(2, 4, 1, 4, 4),
        "logs": ["log_x", "log_y"],
    }
    outputs = {}
    for mode in ("on", "off", "shuffled"):
        out = model(**inputs, memory_mode=mode)
        assert out["final_latent"].shape == (2, 4, 1, 4, 4)
        assert torch.isfinite(out["final_latent"]).all()
        outputs[mode] = out["final_latent"]
    assert not torch.allclose(outputs["on"], outputs["off"])
    assert not torch.allclose(outputs["on"], outputs["shuffled"])


def test_action_memory_injection_modes() -> None:
    log_index = PrototypeLogIndex(
        ["log_a", "log_b"], [0, 1], 3
    )
    model = HSHFStrategyMemoryInjection(
        key_encoder=_DummyBehaviorEncoder(8),
        bank_keys=torch.randn(3, 8),
        strategy_probs=torch.softmax(torch.randn(3, 6), dim=-1),
        strategy_trajectories=torch.randn(6, 4, 3),
        log_index=log_index,
        d_model=16,
        heads=2,
        key_dim=8,
        visual_dim=8,
        retrieval_top_m=2,
        num_slots=4,
        slot_rounds=1,
        action_horizon=4,
        action_dim=3,
    )
    inputs = {
        "route_bev": torch.randn(2, 8, 32, 32),
        "agent_features": torch.randn(2, 8, 11),
        "agent_mask": torch.ones(2, 8, dtype=torch.bool),
        "proprio": torch.randn(2, 8),
        "context": torch.randn(2, 9),
        "visual_features": torch.randn(2, 8),
        "logs": ["log_x", "log_y"],
    }
    outputs = {}
    for mode in ("on", "off", "shuffled"):
        out = model(**inputs, memory_mode=mode)
        assert out["candidates"].shape == (2, 4, 4, 3)
        assert out["scores"].shape == (2, 4)
        assert torch.isfinite(out["candidates"]).all()
        outputs[mode] = out["candidates"]
    assert not torch.allclose(outputs["on"], outputs["off"])
    assert not torch.allclose(outputs["on"], outputs["shuffled"])


def test_memory_action_state_interpolation() -> None:
    candidate = torch.zeros(2, 4, 3)
    noise = torch.ones(2, 4, 3)
    state = memory_action_state(candidate, 0.25, noise)
    assert torch.allclose(state, torch.full_like(state, 0.25))
    sigma = torch.tensor([0.0, 1.0])
    state = memory_action_state(candidate, sigma, noise)
    assert torch.allclose(state[0], torch.zeros(4, 3))
    assert torch.allclose(state[1], torch.ones(4, 3))


def test_memory_video_state_pins_first_frame() -> None:
    memory = torch.zeros(1, 2, 3, 2, 2)
    first = torch.ones(1, 2, 1, 2, 2) * 5.0
    noise = torch.ones(1, 2, 3, 2, 2)
    state = memory_video_state(memory, first, 0.5, noise)
    assert torch.allclose(state[:, :, 0:1], first)
    assert torch.allclose(
        state[:, :, 1:], torch.full_like(state[:, :, 1:], 0.5)
    )


def test_action_clean_prediction() -> None:
    class _DummyScheduler:
        num_train_timesteps = 1000

    class _DummyModel:
        action_prediction_type = "velocity"
        infer_action_scheduler = _DummyScheduler()

    latents = torch.full((2, 4, 3), 0.5)
    timestep = torch.full((2,), 500.0)
    output = torch.full((2, 4, 3), 0.2)
    prediction = action_clean_prediction(
        _DummyModel(), output, latents, timestep
    )
    assert torch.allclose(prediction, torch.full((2, 4, 3), 0.4))

    class _SampleModel(_DummyModel):
        action_prediction_type = "sample"

    prediction = action_clean_prediction(
        _SampleModel(), output, latents, timestep
    )
    assert torch.allclose(prediction, output)
