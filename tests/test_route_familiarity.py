"""Unit tests for route-familiarity memory construction and reader."""

from __future__ import annotations

import numpy as np
import torch

from memwam.data.action_utils import (
    denormalize_action_poses,
    denormalize_action_poses_torch,
    normalize_action_poses,
)
from memwam.memory.route_familiarity import (
    denormalize_waypoints_normalized,
    frenet_waypoints,
    normalize_waypoints_physical,
    project_points_to_route,
)
from memwam.model.memory.route_familiarity import (
    RouteFamiliarityReader,
    RouteKeyEncoder,
)
from memwam.model.simwam.action_condition import SimWAMActionCondition
from memwam.model.simwam.memory_flow import (
    MemoryKVCacheProjector,
    attach_memory_kv,
)
from memwam.model.simwam.safety import (
    interaction_safety_metrics,
    interaction_safety_terms,
    reference_safety_penalty,
    safety_barrier,
)


def _straight_route(points: int = 81, spacing: float = 0.5) -> np.ndarray:
    arc = np.arange(points, dtype=np.float32) * spacing
    return np.stack([arc, 0.02 * arc], axis=-1)


def test_frenet_projection_recovers_arc_and_lateral() -> None:
    route = _straight_route()
    waypoints = np.asarray([[10.0, 1.0, 0.05], [20.0, -0.5, -0.02]])
    arc, lateral, tangent = project_points_to_route(
        waypoints[:, :2], route
    )
    assert np.allclose(arc[0], 10.0, atol=0.3)
    assert np.allclose(lateral[0], 1.0 - 0.02 * 10.0, atol=0.1)
    assert np.allclose(np.tan(tangent), 0.02, atol=1e-3)
    frenet = frenet_waypoints(waypoints, route)
    assert frenet.shape == (2, 3)
    assert np.allclose(frenet[0, 2], 0.05 - tangent[0], atol=1e-5)


def test_action_pose_normalization_roundtrip() -> None:
    physical = np.asarray([[5.0, -0.2, 0.1], [12.0, 0.4, -0.05]])
    restored = denormalize_waypoints_normalized(
        normalize_waypoints_physical(physical)
    )
    assert np.allclose(restored, physical, atol=1e-4)


def _tiny_bank(entries: int = 6) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    keys = torch.randn(entries, 16, generator=generator)
    keys = torch.nn.functional.normalize(keys, dim=-1)
    return {
        "bank_keys": keys,
        "bank_traj": torch.randn(entries, 8, 3, generator=generator),
        "bank_frenet": torch.randn(entries, 8, 3, generator=generator),
        "bank_static": torch.randn(entries, 8, generator=generator),
        "bank_route_points": torch.randn(
            entries, 9, 2, generator=generator
        ),
        "bank_route_speeds": torch.rand(entries, 9, generator=generator),
        "bank_log_ids": torch.tensor([0, 0, 1, 1, 2, 2]),
    }


def _reader(bank: dict[str, torch.Tensor]) -> RouteFamiliarityReader:
    return RouteFamiliarityReader(
        bank=bank,
        d_model=32,
        heads=4,
        key_dim=16,
        retrieval_top_m=3,
        route_points=81,
        route_stride=3,
        visual_dim=12,
        use_visual=False,
        scene_blocks=1,
        visit_blocks=1,
        action_horizon=8,
        action_dim=3,
    )


def test_route_key_encoder_normalizes_keys() -> None:
    encoder = RouteKeyEncoder(
        d_model=32, heads=4, key_dim=16, blocks=1
    )
    points = torch.randn(2, 81, 2)
    speeds = torch.rand(2, 81) * 10.0
    keys = encoder(points, speeds)
    assert keys.shape == (2, 16)
    assert torch.allclose(keys.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_reader_masks_same_log_and_returns_tokens() -> None:
    torch.manual_seed(0)
    bank = _tiny_bank()
    reader = _reader(bank).eval()
    batch = 2
    route_points = (
        torch.from_numpy(_straight_route()).unsqueeze(0).repeat(batch, 1, 1)
    )
    route_speeds = torch.full((batch, 81), 6.0)
    route_bev = torch.zeros(batch, 8, 32, 32)
    agent_features = torch.zeros(batch, 8, 11)
    agent_mask = torch.zeros(batch, 8, dtype=torch.bool)
    agent_mask[:, 0] = True
    proprio = torch.zeros(batch, 8)
    context = torch.zeros(batch, 9)
    route_key = torch.nn.functional.normalize(
        torch.randn(batch, 16), dim=-1
    )
    log_ids = torch.tensor([0, 2])
    output = reader(
        route_points=route_points,
        route_speeds=route_speeds,
        route_bev=route_bev,
        agent_features=agent_features,
        agent_mask=agent_mask,
        proprio=proprio,
        context=context,
        visual_features=None,
        route_key=route_key,
        log_ids=log_ids,
        memory_mode="on",
        shuffle_seed=0,
    )
    count = output["retrieved_indices"].shape[1]
    assert count == 3
    assert all(
        int(index) not in (0, 1)
        for index in output["retrieved_indices"][0].tolist()
    )
    assert output["familiarity_memory_tokens"].shape == (
        batch,
        count * 4,
        32,
    )
    assert output["strategy_prediction"].shape == (batch, 8, 3)
    assert torch.all(output["familiarity_gate"] >= 0.0)
    assert torch.all(output["familiarity_gate"] <= 1.0)

    shuffled = reader(
        route_points=route_points,
        route_speeds=route_speeds,
        route_bev=route_bev,
        agent_features=agent_features,
        agent_mask=agent_mask,
        proprio=proprio,
        context=context,
        visual_features=None,
        route_key=route_key,
        log_ids=log_ids,
        memory_mode="shuffled",
        shuffle_seed=7,
    )
    assert (
        shuffled["familiarity_memory_tokens"].shape
        == output["familiarity_memory_tokens"].shape
    )


def test_attach_memory_kv_extends_action_attention() -> None:
    projector = MemoryKVCacheProjector(
        d_model=8, num_layers=2, attn_dim=4, head_dim=4
    )
    tokens = torch.randn(2, 3, 8)
    mask = torch.ones(2, 3, dtype=torch.bool)
    kv = projector(tokens, mask)
    video_kv = [
        {"k": torch.zeros(2, 5, 4), "v": torch.zeros(2, 5, 4)}
        for _ in range(2)
    ]
    attention = torch.zeros(7, 7, dtype=torch.bool)
    attention[:5, :5] = True
    attention[5:, :5] = True
    attention[5:, 5:] = True
    condition = SimWAMActionCondition(
        context=torch.zeros(2, 4, 8),
        context_mask=torch.ones(2, 4, dtype=torch.bool),
        video_kv_cache=video_kv,
        attention_mask=attention,
        video_seq_len=5,
        action_seq_len=2,
        fuse_flag=False,
    )
    extended = attach_memory_kv(condition, kv)
    assert extended.video_seq_len == 8
    assert extended.video_kv_cache[0]["k"].shape == (2, 8, 4)
    assert extended.attention_mask.shape == (10, 10)
    assert bool(extended.attention_mask[8:, 5:8].all())


def test_torch_action_denormalization_matches_numpy() -> None:
    physical = np.asarray([[5.0, -0.2, 0.1], [12.0, 0.4, -0.05]])
    normalized = normalize_action_poses(physical)
    restored = denormalize_action_poses(normalized)
    torch_restored = denormalize_action_poses_torch(
        torch.from_numpy(normalized)
    ).numpy()
    assert np.allclose(torch_restored, restored, atol=1e-4)


def test_interaction_safety_terms_detect_collision_and_flow_grad() -> None:
    poses = torch.zeros(2, 8, 3)
    poses[..., 0] = torch.arange(1, 9, dtype=torch.float32) * 3.0
    agents = torch.zeros(2, 8, 4, 6)
    agents[..., 0] = 9.0
    agents[..., 1] = 50.0
    agents[..., 4] = 1.0
    mask = torch.ones(2, 8, 4, dtype=torch.bool)
    safe = interaction_safety_metrics(
        poses, agents, mask, softmin_tau=0.15, ego_radius=1.0,
        agent_extent_scale=0.5,
    )
    assert float(safe["min_clearance"].min()) > 40.0
    terms_safe = interaction_safety_terms(
        torch.from_numpy(
            normalize_waypoints_physical(poses.numpy())
        ),
        agents,
        mask,
        margin=0.5,
    )
    assert float(terms_safe["absolute"].max()) == 0.0

    colliding = agents.clone()
    colliding[..., 1] = 0.0
    colliding_terms = interaction_safety_terms(
        torch.from_numpy(
            normalize_waypoints_physical(poses.numpy())
        ),
        colliding,
        mask,
        margin=0.5,
    )
    assert float(colliding_terms["absolute"].min()) > 0.0
    assert float(colliding_terms["collision_mask"].float().min()) == 1.0

    normalized = torch.from_numpy(
        normalize_waypoints_physical(poses.numpy())
    ).requires_grad_(True)
    loss_terms = interaction_safety_terms(
        normalized, colliding, mask, margin=0.5
    )
    loss_terms["absolute"].mean().backward()
    assert normalized.grad is not None
    assert float(normalized.grad.abs().sum()) > 0.0


def test_reference_safety_penalty_only_penalizes_new_risk() -> None:
    reference = torch.tensor([0.4, 2.0])
    candidate = torch.tensor([0.1, 1.5])
    penalty = reference_safety_penalty(
        reference, candidate, margin=1.0, tau=0.2
    )
    expected = torch.relu(
        safety_barrier(candidate, margin=1.0, tau=0.2)
        - safety_barrier(reference, margin=1.0, tau=0.2)
    )
    assert torch.allclose(penalty, expected)
    assert float(penalty[0]) > 0.2
    assert float(penalty[1]) < 0.02
    tolerant = reference_safety_penalty(
        reference, candidate, margin=1.0, tau=0.2, tolerance=0.1
    )
    assert torch.allclose(tolerant, torch.relu(expected - 0.1))
    safer = reference_safety_penalty(
        reference, torch.tensor([0.8, 2.5]), margin=1.0, tau=0.2
    )
    assert float(safer.max()) == 0.0
