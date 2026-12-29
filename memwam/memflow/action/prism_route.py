"""Memory-conditioned safe-action routing utilities for PRISM-Route."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from memwam.memflow.action.himeflow import CONTROL_DIM, HORIZON

AGENT_RISK_DIM = 9
AGENT_RISK_FEATURE_NAMES = (
    "min_clearance",
    "p10_clearance",
    "mean_clearance",
    "risk_sum",
    "frac_below_1",
    "frac_below_2",
    "min_delta_clearance",
    "current_min_clearance",
    "agent_count",
)

MEMORY_FEATURE_NAMES = (
    "evidence_top1",
    "evidence_weighted",
    "evidence_margin",
    "evidence_entropy",
    "evidence_dispersion",
    "evidence_retrieval_std",
    "evidence_z_top1",
    "evidence_z_weighted",
    "evidence_top1_weight",
    "proto_top1",
    "proto_weighted",
    "proto_margin",
    "proto_entropy",
    "proto_top1_weight",
    "proto_z_top1",
    "prior_diff_std",
    "episodic_prior_std",
    "prototype_prior_std",
    "memory_gate",
    "beta_projected",
    "beta_endpoint",
    "prior_dist_mean",
    "prior_dist_end",
    "prior_heading_abs_mean",
    "prior_lateral_end",
    "prior_residual_speed_abs",
    "prior_residual_yaw_abs",
    "prior_residual_rms",
    "prior_residual_maxabs",
    "prior_minus_episodic_rms",
    "prior_minus_prototype_rms",
    "prior_speed_mean",
    "base_speed_mean",
    "path_length_ratio",
    "prior_end_forward",
    "prior_end_left",
    "prior_min_clearance",
    "prior_p10_clearance",
    "prior_mean_clearance",
    "prior_risk_sum",
    "prior_frac_below_1",
    "prior_frac_below_2",
    "prior_min_delta_clearance",
    "prior_current_min_clearance",
    "prior_agent_count",
    "beta_fit_rmse",
)

MEMORY_FEATURE_DIM = len(MEMORY_FEATURE_NAMES)


def wrap_angle_torch(values: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(values), torch.cos(values))


def agent_safety_features(
    poses: torch.Tensor,
    agent_features: torch.Tensor,
    agent_mask: torch.Tensor,
    *,
    dt: float = 0.5,
    ego_radius: float = 1.0,
) -> torch.Tensor:
    """Causal clearance features against constant-velocity agent rollouts."""
    batch, horizon = poses.shape[:2]
    device = poses.device
    dtype = poses.dtype
    forward = agent_features[..., 0] * 50.0
    left = agent_features[..., 1] * 25.0
    vf = agent_features[..., 2] * 15.0
    vl = agent_features[..., 3] * 15.0
    length = agent_features[..., 5] * 5.0
    width = agent_features[..., 6] * 2.5
    half_size = torch.clamp(
        0.5 * torch.maximum(length, width), 0.2, 1.2
    )
    times = (
        torch.arange(horizon, device=device, dtype=dtype) + 1.0
    ) * float(dt)
    agent_x = (
        forward[:, None, :]
        + vf[:, None, :] * times[None, :, None]
    )
    agent_y = (
        left[:, None, :]
        + vl[:, None, :] * times[None, :, None]
    )
    ego_x = poses[:, :, None, 0]
    ego_y = poses[:, :, None, 1]
    distance = torch.sqrt(
        (ego_x - agent_x).pow(2) + (ego_y - agent_y).pow(2) + 1e-6
    )
    clearance = distance - (float(ego_radius) + half_size[:, None, :])
    mask = agent_mask[:, None, :].expand(
        batch, horizon, agent_mask.shape[1]
    )
    valid_count = mask.sum(dim=(1, 2)).clamp_min(1).to(dtype)
    any_valid = mask.any(dim=(1, 2))
    masked = torch.where(
        mask, clearance, torch.full_like(clearance, 5.0)
    )
    flat = masked.reshape(batch, -1)
    no_agent = torch.full_like(any_valid.to(dtype), 5.0)
    min_clearance = torch.where(
        any_valid, flat.min(dim=-1).values, no_agent
    )
    sorted_clear = flat.sort(dim=-1).values
    k = max(1, int(flat.shape[-1]) // 10)
    p10 = torch.where(any_valid, sorted_clear[:, :k].mean(dim=-1), no_agent)
    mean_clearance = torch.where(
        any_valid,
        (masked * mask).sum(dim=(1, 2)) / valid_count,
        no_agent,
    )
    risk_sum = F.relu(1.0 - clearance).pow(2)
    risk_sum = torch.where(
        any_valid,
        (risk_sum * mask).sum(dim=(1, 2)) / valid_count,
        torch.zeros_like(no_agent),
    )
    frac_below_1 = (
        ((clearance < 1.0) & mask).sum(dim=(1, 2)).to(dtype) / valid_count
    )
    frac_below_2 = (
        ((clearance < 2.0) & mask).sum(dim=(1, 2)).to(dtype) / valid_count
    )
    if horizon > 1:
        delta = clearance[:, 1:, :] - clearance[:, :-1, :]
        delta_mask = mask[:, 1:, :]
        min_delta = torch.where(
            delta_mask.any(dim=(1, 2)),
            torch.where(
                delta_mask, delta, torch.full_like(delta, 100.0)
            )
            .reshape(batch, -1)
            .min(dim=-1)
            .values,
            torch.zeros(batch, device=device, dtype=dtype),
        )
    else:
        min_delta = torch.zeros(batch, device=device, dtype=dtype)
    current_clearance = (
        torch.sqrt(forward.pow(2) + left.pow(2) + 1e-6)
        - float(ego_radius)
        - half_size
    )
    current_min = torch.where(
        any_valid,
        torch.where(
            agent_mask,
            current_clearance,
            torch.full_like(current_clearance, 100.0),
        ).min(dim=-1).values,
        torch.full_like(min_clearance, 5.0),
    )
    agent_count = agent_mask.sum(dim=-1).to(dtype) / 8.0
    return torch.stack(
        [
            min_clearance / 5.0,
            p10 / 5.0,
            mean_clearance / 5.0,
            risk_sum,
            frac_below_1,
            frac_below_2,
            min_delta / 5.0,
            current_min / 5.0,
            agent_count,
        ],
        dim=-1,
    )


def project_memory_beta(
    prior_phys: torch.Tensor, base_phys: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project prior/base displacement onto terminal-velocity extension."""
    horizon = int(base_phys.shape[1])
    base_xy = base_phys[..., :2]
    prior_xy = prior_phys[..., :2]
    last = base_xy[:, -1, :] - base_xy[:, -2, :]
    steps = (
        torch.arange(1, horizon + 1, device=base_phys.device, dtype=base_phys.dtype)
        / 2.0
    )
    basis = steps[None, :, None] * last[:, None, :]
    difference = prior_xy - base_xy
    denominator = basis.pow(2).sum(dim=(1, 2)).clamp_min(1e-4)
    beta = (difference * basis).sum(dim=(1, 2)) / denominator
    fit = difference - beta[:, None, None] * basis
    fit_rmse = torch.sqrt(
        fit.pow(2).sum(dim=-1).mean(dim=-1) + 1e-8
    )
    return beta.clamp(-5.0, 5.0), fit_rmse


def build_memory_features(
    memory_output: dict[str, torch.Tensor],
    prior_phys: torch.Tensor,
    base_phys: torch.Tensor,
    agent_features: torch.Tensor,
    agent_mask: torch.Tensor,
    *,
    residual_scale: float = 0.03,
) -> torch.Tensor:
    """Assemble PRISM memory-prior, projection and causal risk features."""
    batch, horizon, _ = prior_phys.shape
    scale = max(float(residual_scale), 1e-6)
    base_xy = base_phys[..., :2]
    prior_xy = prior_phys[..., :2]
    difference = prior_xy - base_xy
    prior_dist_mean = torch.sqrt(
        difference.pow(2).sum(dim=-1) + 1e-8
    ).mean(dim=-1)
    prior_dist_end = torch.sqrt(
        difference[:, -1, :].pow(2).sum(dim=-1) + 1e-8
    )
    heading_diff = wrap_angle_torch(
        prior_phys[..., 2] - base_phys[..., 2]
    )
    prior_heading_abs = heading_diff.abs().mean(dim=-1)
    last = base_xy[:, -1, :] - base_xy[:, -2, :]
    beta, beta_fit_rmse = project_memory_beta(prior_phys, base_phys)
    beta_endpoint = (
        (difference[:, -1, :] * last).sum(dim=-1)
        / (4.0 * last.pow(2).sum(dim=-1).clamp_min(1e-2))
    ).clamp(-5.0, 5.0)
    final_yaw = base_phys[:, -1, 2]
    normal = torch.stack(
        [-torch.sin(final_yaw), torch.cos(final_yaw)], dim=-1
    )
    prior_lateral_end = (
        difference[:, -1, :] * normal
    ).sum(dim=-1)
    prior_residual = memory_output["prior_residual"].reshape(
        batch, horizon, CONTROL_DIM
    )
    speed_residual = prior_residual[..., 0].abs().mean(dim=-1)
    yaw_residual = prior_residual[..., 1].abs().mean(dim=-1)
    residual_rms = torch.sqrt(
        prior_residual.pow(2).mean(dim=(1, 2)) + 1e-8
    )
    residual_max = prior_residual.abs().amax(dim=(1, 2))
    episodic_prior = memory_output["episodic_prior"].reshape(
        batch, horizon, CONTROL_DIM
    )
    prototype_prior = memory_output["prototype_prior"].reshape(
        batch, horizon, CONTROL_DIM
    )
    minus_episodic = torch.sqrt(
        prior_residual.sub(episodic_prior).pow(2).mean(dim=(1, 2)) + 1e-8
    )
    minus_prototype = torch.sqrt(
        prior_residual.sub(prototype_prior).pow(2).mean(dim=(1, 2)) + 1e-8
    )
    origin = torch.zeros(
        batch, 1, 2, device=prior_phys.device, dtype=prior_phys.dtype
    )
    prior_sequence = torch.cat([origin, prior_xy], dim=1)
    base_sequence = torch.cat([origin, base_xy], dim=1)
    prior_step = prior_sequence[:, 1:, :] - prior_sequence[:, :-1, :]
    base_step = base_sequence[:, 1:, :] - base_sequence[:, :-1, :]
    prior_speed = (
        torch.sqrt(prior_step.pow(2).sum(dim=-1) + 1e-8)
        / 0.5
        / 15.0
    ).mean(dim=-1)
    base_speed = (
        torch.sqrt(base_step.pow(2).sum(dim=-1) + 1e-8)
        / 0.5
        / 15.0
    ).mean(dim=-1)
    path_length_ratio = (
        torch.sqrt(prior_step.pow(2).sum(dim=-1) + 1e-8).sum(dim=-1)
        / torch.sqrt(base_step.pow(2).sum(dim=-1) + 1e-8)
        .sum(dim=-1)
        .clamp_min(1e-4)
    )
    prior_end_forward = prior_xy[:, -1, 0] / 50.0
    prior_end_left = prior_xy[:, -1, 1] / 25.0
    prior_agent_risk = agent_safety_features(
        prior_phys, agent_features, agent_mask
    )
    return torch.cat(
        [
            memory_output["evidence_features"],
            memory_output["memory_gate"],
            beta[:, None],
            beta_endpoint[:, None],
            (prior_dist_mean / 2.0)[:, None],
            (prior_dist_end / 5.0)[:, None],
            (prior_heading_abs / 0.2)[:, None],
            (prior_lateral_end / 2.0)[:, None],
            (speed_residual / scale)[:, None],
            (yaw_residual / scale)[:, None],
            (residual_rms / scale)[:, None],
            (residual_max / scale)[:, None],
            (minus_episodic / scale)[:, None],
            (minus_prototype / scale)[:, None],
            prior_speed[:, None],
            base_speed[:, None],
            path_length_ratio[:, None],
            prior_end_forward[:, None],
            prior_end_left[:, None],
            prior_agent_risk,
            (beta_fit_rmse / 2.0)[:, None],
        ],
        dim=-1,
    )
