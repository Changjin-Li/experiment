"""Differentiable interaction-safety energy against tracked future agents.

SimWAM trajectories live in normalized action space; the safety energy
denormalizes predicted ego poses into the ego frame and compares them with
tracked future agent poses (training-time supervision only, never a model
input). A smooth soft-margin barrier focuses learning on near-collision
regions, and a counterfactual barrier compares the memory-conditioned
prediction with the frozen memory-off planner without penalizing harmless
clearance differences far above the safety margin.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from memwam.data.action_utils import denormalize_action_poses_torch

DEFAULT_EMPTY_CLEARANCE = 10.0


def ego_agent_clearance(
    physical_poses: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    ego_radius: float = 1.0,
    agent_extent_scale: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed ego-agent clearance per horizon step and agent slot.

    ``physical_poses`` is ``[B, T, 3]`` in the ego frame and ``future_agents``
    is ``[B, T, A, 6]`` with layout ``(forward, lateral, vf, vl,
    half_extent, heading)``. Returns clearance ``[B, T, A]`` in metres and the
    boolean validity mask ``[B, T, A]``.
    """
    poses = physical_poses.float()
    agents = future_agents.float()
    if poses.ndim != 3 or poses.shape[-1] < 2:
        raise ValueError(
            f"physical_poses must be [B, T, 3], got {tuple(poses.shape)}"
        )
    if agents.ndim != 4 or agents.shape[-1] < 5:
        raise ValueError(
            f"future_agents must be [B, T, A, 6], got {tuple(agents.shape)}"
        )
    if agents.shape[:2] != poses.shape[:2]:
        raise ValueError(
            "horizon mismatch between ego poses "
            f"{tuple(poses.shape[:2])} and future agents "
            f"{tuple(agents.shape[:2])}"
        )
    ego_xy = poses[:, :, None, :2]
    agent_xy = agents[..., :2]
    distance = torch.linalg.norm(ego_xy - agent_xy, dim=-1)
    half_extent = agents[..., 4].clamp_min(0.0) * float(agent_extent_scale)
    clearance = distance - (float(ego_radius) + half_extent)
    return clearance, future_mask.bool()


def _masked_min(
    clearance: torch.Tensor,
    valid: torch.Tensor,
    *,
    tau: float,
    fill: float,
) -> torch.Tensor:
    masked = torch.where(
        valid, clearance, torch.full_like(clearance, 1.0e3)
    )
    softmin = -float(tau) * torch.logsumexp(
        -masked / float(tau), dim=(1, 2)
    )
    any_valid = valid.any(dim=(1, 2))
    return torch.where(any_valid, softmin, torch.full_like(softmin, fill))


def safety_barrier(
    clearance: torch.Tensor,
    *,
    margin: float = 0.5,
    tau: float = 0.3,
) -> torch.Tensor:
    """Smooth soft-margin barrier that decays away from near collisions."""
    return float(tau) * F.softplus(
        (float(margin) - clearance.float()) / float(tau)
    )


def interaction_safety_metrics(
    physical_poses: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    softmin_tau: float = 0.15,
    ego_radius: float = 1.0,
    agent_extent_scale: float = 0.5,
    empty_clearance: float = DEFAULT_EMPTY_CLEARANCE,
) -> dict[str, torch.Tensor]:
    """Per-sample safety statistics of predicted ego poses."""
    clearance, valid = ego_agent_clearance(
        physical_poses,
        future_agents,
        future_mask,
        ego_radius=ego_radius,
        agent_extent_scale=agent_extent_scale,
    )
    any_valid = valid.any(dim=(1, 2))
    softmin = _masked_min(
        clearance,
        valid,
        tau=softmin_tau,
        fill=float(empty_clearance),
    )
    hard_min = torch.where(
        valid, clearance, torch.full_like(clearance, 1.0e3)
    ).amin(dim=(1, 2))
    hard_min = torch.where(
        any_valid,
        hard_min,
        torch.full_like(hard_min, float(empty_clearance)),
    )
    return {
        "clearance": clearance,
        "valid": valid,
        "softmin_clearance": softmin,
        "min_clearance": hard_min,
        "collision_mask": (hard_min < 0.0) & any_valid,
        "any_valid": any_valid,
    }


def denormalized_safety_metrics(
    normalized_poses: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    softmin_tau: float = 0.15,
    ego_radius: float = 1.0,
    agent_extent_scale: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Safety statistics for normalized flow action trajectories."""
    physical = denormalize_action_poses_torch(normalized_poses.float())
    return interaction_safety_metrics(
        physical,
        future_agents,
        future_mask,
        softmin_tau=softmin_tau,
        ego_radius=ego_radius,
        agent_extent_scale=agent_extent_scale,
    )


def interaction_safety_terms(
    normalized_poses: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    margin: float = 0.5,
    softmin_tau: float = 0.15,
    barrier_tau: float = 0.3,
    ego_radius: float = 1.0,
    agent_extent_scale: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Per-sample near-collision barrier and interpretable diagnostics."""
    metrics = denormalized_safety_metrics(
        normalized_poses,
        future_agents,
        future_mask,
        softmin_tau=softmin_tau,
        ego_radius=ego_radius,
        agent_extent_scale=agent_extent_scale,
    )
    barrier = safety_barrier(
        metrics["softmin_clearance"],
        margin=margin,
        tau=barrier_tau,
    )
    violation = F.relu(
        float(margin) - metrics["softmin_clearance"]
    )
    return {
        "absolute": barrier,
        "barrier": barrier,
        "violation": violation,
        "softmin_clearance": metrics["softmin_clearance"],
        "min_clearance": metrics["min_clearance"],
        "collision_mask": metrics["collision_mask"],
    }


def reference_safety_penalty(
    reference_softmin_clearance: torch.Tensor,
    candidate_softmin_clearance: torch.Tensor,
    *,
    margin: float = 0.5,
    tau: float = 0.3,
    tolerance: float = 0.0,
) -> torch.Tensor:
    """Penalize candidate near-collision risk beyond a safety reference.

    The reference is the demonstrated human trajectory (or any frozen
    planner output). Both are mapped through the same soft-margin barrier and
    only an increase of near-collision risk over the reference is penalized,
    so memory remains free to improve trajectories that stay clear of
    traffic.
    """
    reference_barrier = safety_barrier(
        reference_softmin_clearance.detach(),
        margin=margin,
        tau=tau,
    )
    candidate_barrier = safety_barrier(
        candidate_softmin_clearance,
        margin=margin,
        tau=tau,
    )
    return F.relu(
        candidate_barrier - reference_barrier - float(tolerance)
    )
