"""Low-dimensional safety-constrained action residual policy.

The policy separates longitudinal progress calibration from bounded lateral /
heading corrections, predicts both expected PDM change and the probability of
safety-metric degradation, and falls back to the frozen base trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CANDIDATE_BETAS = (0.0, 0.15, 0.30, 0.50)
ACTION_HORIZON = 8
ACTION_DT = 0.5


def extrapolate_policy_pose(pose: np.ndarray, beta: float) -> np.ndarray:
    """Extend a physical [H, 3] pose along its terminal velocity."""
    pose = np.asarray(pose, dtype=np.float32)
    xy = pose[..., :2]
    heading = pose[..., 2]
    last = xy[..., -1, :] - xy[..., -2, :]
    steps = (np.arange(1, xy.shape[-2] + 1, dtype=np.float32) / 2.0)[..., None]
    shifted = xy + np.float32(beta) * steps * last[..., None, :]
    return np.concatenate([shifted, heading[..., None]], axis=-1).astype(np.float32)


def extrapolate_policy_pose_torch(
    pose: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """Torch version of terminal-velocity extension for [B, H, 3] poses."""
    xy = pose[..., :2]
    heading = pose[..., 2]
    last = xy[:, -1, :] - xy[:, -2, :]
    steps = torch.arange(
        1, xy.shape[1] + 1, device=pose.device, dtype=pose.dtype
    ) / 2.0
    shifted = (
        xy
        + beta[:, None, None]
        * steps[None, :, None]
        * last[:, None, :]
    )
    return torch.cat([shifted, heading[..., None]], dim=-1)


def lateral_basis(device: torch.device, dtype: torch.dtype, horizon: int) -> torch.Tensor:
    u = torch.linspace(1.0 / horizon, 1.0, horizon, device=device, dtype=dtype)
    return u * u


def apply_lateral_correction(
    pose: np.ndarray,
    lateral_offset: np.ndarray,
    yaw_bias: np.ndarray,
) -> np.ndarray:
    """Add a smooth lateral offset and heading bias with zero start slope."""
    pose = np.asarray(pose, dtype=np.float32)
    lateral_offset = np.asarray(lateral_offset, dtype=np.float32).reshape(-1)
    yaw_bias = np.asarray(yaw_bias, dtype=np.float32).reshape(-1)
    horizon = pose.shape[-2]
    u = np.arange(1, horizon + 1, dtype=np.float32) / float(horizon)
    shape = (u * u)[None, :]
    heading = pose[..., 2]
    normal = np.stack([-np.sin(heading), np.cos(heading)], axis=-1)
    xy = pose[..., :2] + lateral_offset[:, None, None] * shape[:, :, None] * normal
    yaw = heading + yaw_bias[:, None] * shape
    return np.concatenate([xy, yaw[..., None]], axis=-1).astype(np.float32)


def apply_lateral_correction_torch(
    pose: torch.Tensor,
    lateral_offset: torch.Tensor,
    yaw_bias: torch.Tensor,
) -> torch.Tensor:
    horizon = pose.shape[-2]
    shape = lateral_basis(pose.device, pose.dtype, horizon)[None, :]
    heading = pose[..., 2]
    normal = torch.stack([-torch.sin(heading), torch.cos(heading)], dim=-1)
    xy = pose[..., :2] + lateral_offset[:, None, None] * shape[:, :, None] * normal
    yaw = heading + yaw_bias[:, None] * shape
    return torch.cat([xy, yaw[..., None]], dim=-1)


def apply_safe_action(
    base_phys: np.ndarray,
    betas: np.ndarray,
    lateral: np.ndarray | None = None,
    yaw_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Apply one bounded longitudinal beta plus optional lateral correction."""
    base_phys = np.asarray(base_phys, dtype=np.float32)
    betas = np.asarray(betas, dtype=np.float32).reshape(base_phys.shape[0])
    xy = base_phys[..., :2]
    heading = base_phys[..., 2]
    last = xy[..., -1, :] - xy[..., -2, :]
    horizon = xy.shape[-2]
    steps = (np.arange(1, horizon + 1, dtype=np.float32) / 2.0)[None, :, None]
    shifted = xy + betas[:, None, None] * steps * last[:, None, :]
    pose = np.concatenate([shifted, heading[..., None]], axis=-1).astype(np.float32)
    if lateral is not None and yaw_bias is not None:
        pose = apply_lateral_correction(
            pose,
            np.asarray(lateral, dtype=np.float32),
            np.asarray(yaw_bias, dtype=np.float32),
        )
    return pose.astype(np.float32)


def trajectory_kinematic_metrics(
    pose: np.ndarray, dt: float = ACTION_DT
) -> dict[str, np.ndarray]:
    """Compute per-trajectory max speed, curvature, lateral accel and jerk."""
    pose = np.asarray(pose, dtype=np.float32)
    xy = pose[..., :2]
    yaw = pose[..., 2]
    velocity = np.diff(xy, axis=-2) / float(dt)
    speed = np.linalg.norm(velocity, axis=-1)
    yaw_rate = np.diff(yaw, axis=-1) / float(dt)
    curvature = np.abs(yaw_rate) / np.clip(speed, 0.5, None)
    lateral_accel = speed * yaw_rate
    jerk = np.diff(lateral_accel, axis=-1) / float(dt)
    return {
        "speed": speed.max(axis=-1),
        "yaw_rate": np.abs(yaw_rate).max(axis=-1),
        "curvature": curvature.max(axis=-1),
        "lateral_accel": np.abs(lateral_accel).max(axis=-1),
        "jerk": np.abs(jerk).max(axis=-1),
    }


@dataclass(frozen=True)
class KinematicLimits:
    max_curvature: float = 0.20
    max_lateral_accel: float = 4.0
    max_jerk: float = 5.0
    max_yaw_rate: float = 0.50
    max_curvature_delta: float = 0.05
    max_lateral_accel_delta: float = 0.80
    max_jerk_delta: float = 2.0
    max_yaw_rate_delta: float = 0.08


def kinematic_feasibility(
    base_phys: np.ndarray,
    refined_phys: np.ndarray,
    limits: KinematicLimits,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return per-sample feasibility mask and kinematic diagnostics."""
    base = trajectory_kinematic_metrics(base_phys)
    new = trajectory_kinematic_metrics(refined_phys)
    keep = (
        (new["curvature"] <= limits.max_curvature)
        & (new["lateral_accel"] <= limits.max_lateral_accel)
        & (new["jerk"] <= limits.max_jerk)
        & (new["yaw_rate"] <= limits.max_yaw_rate)
        & (
            new["curvature"] - base["curvature"]
            <= limits.max_curvature_delta
        )
        & (
            new["lateral_accel"] - base["lateral_accel"]
            <= limits.max_lateral_accel_delta
        )
        & (new["jerk"] - base["jerk"] <= limits.max_jerk_delta)
        & (
            new["yaw_rate"] - base["yaw_rate"]
            <= limits.max_yaw_rate_delta
        )
    )
    diagnostics = {
        key: np.maximum(new[key], base[key])
        for key in ("curvature", "lateral_accel", "jerk", "yaw_rate")
    }
    return keep.astype(bool), diagnostics


def build_policy_features(
    proprio: np.ndarray,
    context: np.ndarray,
    quality: np.ndarray,
    base_norm: np.ndarray,
    query_history: np.ndarray,
) -> np.ndarray:
    """Assemble compact causal features for the safe action policy."""
    proprio = np.asarray(proprio, dtype=np.float32)
    context = np.asarray(context, dtype=np.float32)
    quality = np.asarray(quality, dtype=np.float32).reshape(-1, 1)
    base_norm = np.asarray(base_norm, dtype=np.float32).reshape(
        proprio.shape[0], -1
    )
    query_history = np.asarray(query_history, dtype=np.float32)
    return np.concatenate(
        [
            np.nan_to_num(proprio),
            np.nan_to_num(context),
            np.nan_to_num(quality),
            np.nan_to_num(base_norm),
            np.nan_to_num(query_history),
        ],
        axis=-1,
    ).astype(np.float32)


BEV_RISK_FEATURE_NAMES = (
    "occ_mean",
    "occ_min",
    "occ_end",
    "top1_mean",
    "top1_min",
    "top1_end",
    "support_gap_mean",
    "sigma_mean",
    "sigma_max",
    "sigma_end",
    "corridor_mean",
    "corridor_max",
    "corridor_end",
    "consistency_mean",
    "consistency_min",
    "consistency_end",
    "heading_align_mean",
    "heading_align_min",
    "heading_align_end",
    "heading_err_mean",
    "heading_err_max",
    "speed_diff_mean",
    "speed_diff_max",
    "overspeed_mean",
    "overspeed_max",
    "off_support_frac",
    "off_corridor_frac",
    "path_length",
    "end_forward",
    "abs_end_lateral",
    "has_bev_support",
    "occ_mean_delta",
    "occ_end_delta",
    "sigma_max_delta",
    "corridor_max_delta",
    "consistency_min_delta",
    "heading_align_min_delta",
    "speed_diff_max_delta",
    "overspeed_max_delta",
    "path_length_delta",
)


def load_bev_risk_features(
    path: str,
    wanted_tokens: list[str],
) -> np.ndarray:
    """Load candidate BEV risk features aligned to ``wanted_tokens``."""
    payload = np.load(path, allow_pickle=True)
    tokens = [str(token) for token in payload["tokens"].tolist()]
    values = np.asarray(payload["features"], dtype=np.float32)
    index = {token: row for row, token in enumerate(tokens)}
    output = np.zeros(
        (len(wanted_tokens), values.shape[1], values.shape[2]), dtype=np.float32
    )
    missing = 0
    for row, token in enumerate(wanted_tokens):
        source = index.get(str(token))
        if source is None:
            missing += 1
            continue
        output[row] = values[source]
    if tokens and missing == len(wanted_tokens):
        raise KeyError(f"no BEV risk features matched in {path}")
    return output


def _sample_bev_grid(
    route_bev: np.ndarray,
    forward: np.ndarray,
    left: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample ``route_bev [N, C, H, W]`` at ego-frame points.

    Returns ``[N, C, P, channels]`` with the same grid convention used by
    ``route_bev_grid`` (forward in ``[0, 64]`` m, left in ``[-32, 32]`` m).
    """
    route_bev = np.asarray(route_bev, dtype=np.float32)
    if route_bev.ndim != 4:
        raise ValueError(f"route_bev must be [N, C, H, W], got {route_bev.shape}")
    count, channels, height, width = route_bev.shape
    forward = np.asarray(forward, dtype=np.float32)
    left = np.asarray(left, dtype=np.float32)
    original_shape = forward.shape
    points = forward.size // count
    forward = forward.reshape(count, points)
    left = left.reshape(count, points)
    row = forward / 64.0 * float(height - 1)
    col = (left + 32.0) / 64.0 * float(width - 1)
    row = np.clip(np.nan_to_num(row), 0.0, float(height - 1) - 1e-4)
    col = np.clip(np.nan_to_num(col), 0.0, float(width - 1) - 1e-4)
    r0 = np.floor(row).astype(np.int64)
    c0 = np.floor(col).astype(np.int64)
    r1 = np.minimum(r0 + 1, height - 1)
    c1 = np.minimum(c0 + 1, width - 1)
    wr = (row - r0).astype(np.float32)
    wc = (col - c0).astype(np.float32)
    batch_index = np.repeat(np.arange(count, dtype=np.int64), points)
    r0_flat = r0.reshape(-1)
    c0_flat = c0.reshape(-1)
    r1_flat = r1.reshape(-1)
    c1_flat = c1.reshape(-1)
    wr_flat = wr.reshape(-1)
    wc_flat = wc.reshape(-1)
    sampled = np.zeros((count, points, channels), dtype=np.float32)
    for channel in range(channels):
        plane = route_bev[:, channel]
        values = (
            plane[batch_index, r0_flat, c0_flat]
            * (1.0 - wr_flat)
            * (1.0 - wc_flat)
            + plane[batch_index, r0_flat, c1_flat] * (1.0 - wr_flat) * wc_flat
            + plane[batch_index, r1_flat, c0_flat] * wr_flat * (1.0 - wc_flat)
            + plane[batch_index, r1_flat, c1_flat] * wr_flat * wc_flat
        )
        sampled[:, :, channel] = values.reshape(count, points)
    return sampled.reshape((count,) + original_shape[1:] + (channels,))


def build_bev_risk_features(
    route_bev: np.ndarray,
    base_phys: np.ndarray,
    betas: tuple[float, ...] | np.ndarray = DEFAULT_CANDIDATE_BETAS,
) -> np.ndarray:
    """Compute candidate-conditioned memory BEV risk features ``[N, C, D]``."""
    route_bev = np.asarray(route_bev, dtype=np.float32)
    base_phys = np.asarray(base_phys, dtype=np.float32)
    betas = np.asarray(betas, dtype=np.float32)
    count = len(base_phys)
    candidate_count = len(betas)
    horizon = base_phys.shape[1]
    candidates = np.stack(
        [
            apply_safe_action(base_phys, np.full(count, float(beta), np.float32))
            for beta in betas
        ],
        axis=1,
    )
    xy = candidates[..., :2]
    yaw = candidates[..., 2]
    forward = xy[..., 0]
    left = xy[..., 1]
    sampled = _sample_bev_grid(route_bev, forward, left)
    occ = sampled[..., 0]
    cos_h = sampled[..., 1]
    sin_h = sampled[..., 2]
    speed_mem_ratio = sampled[..., 3]
    sigma = sampled[..., 4]
    consistency = sampled[..., 5]
    top1 = sampled[..., 6]
    corridor = sampled[..., 7]
    memory_heading = np.arctan2(sin_h, cos_h)
    heading_align = np.cos(yaw - memory_heading)
    heading_diff = np.abs(np.arctan2(np.sin(yaw - memory_heading), np.cos(yaw - memory_heading)))
    heading_err = np.clip(heading_diff / np.pi, 0.0, 1.0)
    origin = np.zeros((count, candidate_count, 1, 2), dtype=np.float32)
    previous_xy = np.concatenate([origin, xy[:, :, :-1, :]], axis=2)
    speed_candidate = np.linalg.norm(xy - previous_xy, axis=-1) / ACTION_DT
    speed_memory = speed_mem_ratio * 15.0
    speed_diff = np.abs(speed_candidate - speed_memory) / 10.0
    overspeed = np.maximum(0.0, speed_candidate - speed_memory) / 10.0
    path_length = np.linalg.norm(
        np.diff(np.concatenate([origin[:, :, :1], xy], axis=2), axis=-1),
        axis=-1,
    ).sum(axis=-1)
    has_bev = ((occ.max(axis=-1) > 1e-6) | (corridor.max(axis=-1) > 1e-6)).astype(np.float32)
    base_occ_mean = occ[:, 0:1].mean(axis=-1, keepdims=True)
    base_occ_end = occ[:, 0:1, -1][..., None]
    base_sigma_max = sigma[:, 0:1].max(axis=-1, keepdims=True)
    base_corridor_max = corridor[:, 0:1].max(axis=-1, keepdims=True)
    base_consistency_min = consistency[:, 0:1].min(axis=-1, keepdims=True)
    base_align_min = heading_align[:, 0:1].min(axis=-1, keepdims=True)
    base_speed_diff_max = speed_diff[:, 0:1].max(axis=-1, keepdims=True)
    base_overspeed_max = overspeed[:, 0:1].max(axis=-1, keepdims=True)
    base_path_length = path_length[:, 0:1]
    features = np.stack(
        [
            occ.mean(axis=-1),
            occ.min(axis=-1),
            occ[..., -1],
            top1.mean(axis=-1),
            top1.min(axis=-1),
            top1[..., -1],
            np.maximum(0.0, occ - top1).mean(axis=-1),
            sigma.mean(axis=-1),
            sigma.max(axis=-1),
            sigma[..., -1],
            corridor.mean(axis=-1),
            corridor.max(axis=-1),
            corridor[..., -1],
            consistency.mean(axis=-1),
            consistency.min(axis=-1),
            consistency[..., -1],
            heading_align.mean(axis=-1),
            heading_align.min(axis=-1),
            heading_align[..., -1],
            heading_err.mean(axis=-1),
            heading_err.max(axis=-1),
            speed_diff.mean(axis=-1),
            speed_diff.max(axis=-1),
            overspeed.mean(axis=-1),
            overspeed.max(axis=-1),
            (occ < 0.05).mean(axis=-1),
            (corridor < 0.05).mean(axis=-1),
            path_length,
            forward[..., -1],
            np.abs(left[..., -1]),
            has_bev,
            occ.mean(axis=-1) - base_occ_mean[..., 0],
            occ[..., -1] - base_occ_end[..., 0],
            sigma.max(axis=-1) - base_sigma_max[..., 0],
            corridor.max(axis=-1) - base_corridor_max[..., 0],
            consistency.min(axis=-1) - base_consistency_min[..., 0],
            heading_align.min(axis=-1) - base_align_min[..., 0],
            speed_diff.max(axis=-1) - base_speed_diff_max[..., 0],
            overspeed.max(axis=-1) - base_overspeed_max[..., 0],
            path_length - base_path_length,
        ],
        axis=-1,
    )
    if features.shape[-1] != len(BEV_RISK_FEATURE_NAMES):
        raise RuntimeError("BEV risk feature dimension mismatch")
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )


class SafeActionPolicy(nn.Module):
    """Compact policy predicting PDM utility, safety risk and lateral params."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.05,
        candidate_betas: tuple[float, ...] = DEFAULT_CANDIDATE_BETAS,
        max_lateral: float = 0.08,
        max_yaw: float = 0.012,
        bev_dim: int = 0,
        bev_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.candidate_betas = tuple(float(value) for value in candidate_betas)
        self.max_lateral = float(max_lateral)
        self.max_yaw = float(max_yaw)
        self.bev_dim = int(bev_dim)
        self.bev_hidden = int(bev_hidden)
        self.register_buffer(
            "betas", torch.tensor(self.candidate_betas, dtype=torch.float32)
        )
        self.trunk = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        if self.bev_dim > 0:
            self.bev_encoder = nn.Sequential(
                nn.LayerNorm(self.bev_dim),
                nn.Linear(self.bev_dim, self.bev_hidden),
                nn.GELU(),
                nn.Linear(self.bev_hidden, self.bev_hidden),
                nn.GELU(),
            )
            head_dim = self.hidden_dim + self.bev_hidden + 1
            self.utility_head = nn.Sequential(
                nn.Linear(head_dim, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            self.risk_head = nn.Sequential(
                nn.Linear(head_dim, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
        else:
            self.utility_head = nn.Linear(
                self.hidden_dim, len(self.candidate_betas)
            )
            self.risk_head = nn.Linear(
                self.hidden_dim, len(self.candidate_betas)
            )
        self.lateral_head = nn.Linear(self.hidden_dim, 2)
        nn.init.zeros_(self.lateral_head.weight)
        nn.init.zeros_(self.lateral_head.bias)

    def forward(
        self,
        features: torch.Tensor,
        bev_risk: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.trunk(features)
        lateral = torch.tanh(self.lateral_head(hidden))
        lateral = torch.stack(
            [
                lateral[:, 0] * self.max_lateral,
                lateral[:, 1] * self.max_yaw,
            ],
            dim=-1,
        )
        if self.bev_dim > 0:
            if bev_risk is None:
                raise ValueError("bev_risk is required when bev_dim > 0")
            bev = self.bev_encoder(bev_risk)
            count = features.shape[0]
            candidate_count = len(self.candidate_betas)
            scene = hidden[:, None, :].expand(count, candidate_count, -1)
            beta_scalar = (
                self.betas[None, :, None]
                .expand(count, candidate_count, 1)
                / 0.5
            )
            fused = torch.cat([scene, bev, beta_scalar], dim=-1)
            utility = self.utility_head(fused).squeeze(-1)
            risk_logits = self.risk_head(fused).squeeze(-1)
        else:
            utility = self.utility_head(hidden)
            risk_logits = self.risk_head(hidden)
        return {
            "utility": utility,
            "risk_logits": risk_logits,
            "lateral": lateral,
        }

    def config_dict(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "candidate_betas": list(self.candidate_betas),
            "max_lateral": self.max_lateral,
            "max_yaw": self.max_yaw,
            "bev_dim": self.bev_dim,
            "bev_hidden": self.bev_hidden,
        }

    @classmethod
    def load(cls, path: str, device: torch.device) -> "SafeActionPolicy":
        payload = torch.load(path, map_location=device)
        config = payload.get("model_config", payload)
        model = cls(**config)
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model


def build_policy_targets(
    pdm_labels: dict[str, np.ndarray],
    base_col: int,
    candidate_cols: tuple[int, ...],
    report_threshold: float = -0.05,
) -> dict[str, np.ndarray]:
    """Convert cached official PDM labels into utility and safety targets."""
    base_pdms = np.asarray(pdm_labels["pdms"][:, base_col], dtype=np.float32)
    count = len(base_pdms)
    num_candidates = len(candidate_cols) + 1
    utility = np.zeros((count, num_candidates), dtype=np.float32)
    unsafe = np.zeros((count, num_candidates), dtype=np.float32)
    safety_drop = np.zeros((count, num_candidates), dtype=np.float32)
    for index, column in enumerate(candidate_cols, start=1):
        pdms_delta = (
            np.asarray(pdm_labels["pdms"][:, column], dtype=np.float32) - base_pdms
        )
        nc_drop = np.maximum(
            0.0,
            np.asarray(pdm_labels["nc"][:, base_col], dtype=np.float32)
            - np.asarray(pdm_labels["nc"][:, column], dtype=np.float32),
        )
        dac_drop = np.maximum(
            0.0,
            np.asarray(pdm_labels["dac"][:, base_col], dtype=np.float32)
            - np.asarray(pdm_labels["dac"][:, column], dtype=np.float32),
        )
        ttc_drop = np.maximum(
            0.0,
            np.asarray(pdm_labels["ttc"][:, base_col], dtype=np.float32)
            - np.asarray(pdm_labels["ttc"][:, column], dtype=np.float32),
        )
        drop = nc_drop * 4.0 + dac_drop * 2.0 + ttc_drop * 2.0
        utility[:, index] = pdms_delta
        safety_drop[:, index] = drop
        unsafe[:, index] = (
            (nc_drop > 1e-9)
            | (dac_drop > 1e-9)
            | (ttc_drop > 1e-9)
            | (pdms_delta < float(report_threshold))
        ).astype(np.float32)
    return {
        "utility": utility,
        "unsafe": unsafe,
        "safety_drop": safety_drop,
    }


def safe_action_policy_loss(
    outputs: dict[str, torch.Tensor],
    target_utility: torch.Tensor,
    target_unsafe: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    base_phys: torch.Tensor | None = None,
    target_phys: torch.Tensor | None = None,
    candidate_phys: torch.Tensor | None = None,
    utility_weight: float = 1.0,
    risk_weight: float = 1.0,
    lateral_weight: float = 0.05,
    positive_weight: float = 5.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Utility regression, hard-negative risk BCE and bounded lateral ADE."""
    utility_pred = outputs["utility"]
    risk_logits = outputs["risk_logits"]
    if sample_weight is None:
        sample_weight = torch.ones_like(utility_pred[:, 0])
    utility_bce = F.smooth_l1_loss(
        utility_pred, target_utility, reduction="none", beta=0.02
    )
    utility_loss = (
        utility_bce * sample_weight[:, None]
    ).mean()
    bce = F.binary_cross_entropy_with_logits(
        risk_logits, target_unsafe, reduction="none"
    )
    pos_weight = torch.where(
        target_unsafe > 0.5,
        torch.full_like(bce, float(positive_weight)),
        torch.ones_like(bce),
    )
    bce = bce * pos_weight * sample_weight[:, None]
    risk_loss = bce.mean()
    total = utility_weight * utility_loss + risk_weight * risk_loss
    metrics = {
        "utility_loss": float(utility_loss.detach()),
        "risk_loss": float(risk_loss.detach()),
    }
    if (
        lateral_weight > 0.0
        and base_phys is not None
        and target_phys is not None
        and candidate_phys is not None
    ):
        probabilities = torch.softmax(utility_pred.detach(), dim=-1)
        expected = (probabilities[:, :, None, None] * candidate_phys).sum(dim=1)
        refined = apply_lateral_correction_torch(
            expected, outputs["lateral"][:, 0], outputs["lateral"][:, 1]
        )
        lateral_loss = F.smooth_l1_loss(
            refined, target_phys, reduction="none"
        ).mean()
        total = total + lateral_weight * lateral_loss
        metrics["lateral_loss"] = float(lateral_loss.detach())
    metrics["loss"] = float(total.detach())
    return total, metrics


def select_beta_indices(
    utility: np.ndarray,
    risk_logits: np.ndarray,
    candidate_betas: np.ndarray | tuple[float, ...],
    risk_weight: float = 1.0,
    margin: float = 0.0,
    max_risk: float = 1.0,
    max_beta: float = 0.30,
) -> np.ndarray:
    """Select a longitudinal beta with conservative fallback to beta=0."""
    utility = np.asarray(utility, dtype=np.float32)
    risk_logits = np.asarray(risk_logits, dtype=np.float32)
    betas = np.asarray(candidate_betas, dtype=np.float32)
    risk = 1.0 / (1.0 + np.exp(-risk_logits))
    scores = utility - float(risk_weight) * risk
    base_index = int(np.argmin(np.abs(betas)))
    scores[:, base_index] = 0.0
    allowed = (betas <= float(max_beta) + 1e-6) & (betas >= -1e-6)
    allowed[base_index] = True
    scores = np.where(allowed[None, :], scores, -1e9)
    risky = risk > float(max_risk)
    risky[:, base_index] = False
    scores = np.where(risky, -1e9, scores)
    best = scores.argmax(axis=1)
    best_score = scores[np.arange(len(best)), best]
    chosen = np.where(best_score > float(margin), best, base_index)
    return chosen.astype(np.int64)
