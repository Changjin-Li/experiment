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
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.candidate_betas = tuple(float(value) for value in candidate_betas)
        self.max_lateral = float(max_lateral)
        self.max_yaw = float(max_yaw)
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
        self.utility_head = nn.Linear(self.hidden_dim, len(self.candidate_betas))
        self.risk_head = nn.Linear(self.hidden_dim, len(self.candidate_betas))
        self.lateral_head = nn.Linear(self.hidden_dim, 2)
        nn.init.zeros_(self.lateral_head.weight)
        nn.init.zeros_(self.lateral_head.bias)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.trunk(features)
        lateral = torch.tanh(self.lateral_head(hidden))
        lateral = torch.stack(
            [
                lateral[:, 0] * self.max_lateral,
                lateral[:, 1] * self.max_yaw,
            ],
            dim=-1,
        )
        return {
            "utility": self.utility_head(hidden),
            "risk_logits": self.risk_head(hidden),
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
