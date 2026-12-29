"""Familiarity-calibrated dynamic memory policy for frozen SimWAM actions.

The policy keeps the frozen SimWAM action proposal as its base and predicts a
bounded residual in physical ego-frame coordinates.  Static scene memory stays
exclusive to the video rollout; the action policy consumes only dynamic memory:

* ego motion history and the kinematic anchor derived from it;
* retrieved multimodal behavior modes from historical traversals at the same
  route segment (mode residual, candidate history and validity);
* a familiarity vector computed from retrieval-history agreement and mode
  geometry relative to the base proposal.

The model cross-attends over base, dynamic-mode and scene tokens, predicts
several residual hypotheses, a familiarity gate and per-candidate mode scores.
The gate is calibrated against whether the retrieved modes improve over the
base proposal on the training split so unreliable memory is suppressed.
"""

from __future__ import annotations

import os

import torch
from torch import nn
from torch.nn import functional as F

POSE_OFFSET = (1.57, 19.68, 1.67)
POSE_RANGE = (66.74, 42.0, 3.53)
PHYSICAL_PER_NORMALIZED = tuple(value / 2.0 for value in POSE_RANGE)
FAMILIARITY_DIM = 12
CANDIDATE_STAT_DIM = 8


def denormalize_pose_torch(poses: torch.Tensor) -> torch.Tensor:
    """Inverse of the official SimWAM NAVSIM action normalization."""
    x = (poses[..., 0:1] + 1.0) / 2.0 * POSE_RANGE[0] - POSE_OFFSET[0]
    y = (poses[..., 1:2] + 1.0) / 2.0 * POSE_RANGE[1] - POSE_OFFSET[1]
    heading = (poses[..., 2:3] + 1.0) / 2.0 * POSE_RANGE[2] - POSE_OFFSET[2]
    return torch.cat([x, y, heading], dim=-1)


class FamiliarDynamicMemoryPolicy(nn.Module):
    """Base-anchored multimodal residual policy with familiarity calibration."""

    def __init__(
        self,
        *,
        horizon: int = 8,
        action_dim: int = 3,
        candidate_count: int = 8,
        history_dim: int = 36,
        scene_dim: int = 19,
        static_dim: int = 7055,
        hypotheses: int = 1,
        d_model: int = 256,
        heads: int = 8,
        layers: int = 4,
        dropout: float = 0.05,
        residual_bounds: str = "2.0,1.5,0.2",
        gate_init_bias: float = 0.0,
        route_tau: float = 0.2,
        candidate_tau: float = 0.25,
        familiarity_tau: float = 0.25,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.candidate_count = int(candidate_count)
        self.history_dim = int(history_dim)
        self.scene_dim = int(scene_dim)
        self.static_dim = int(static_dim)
        self.hypotheses = int(hypotheses)
        self.register_buffer("static_mean", torch.zeros(self.static_dim))
        self.register_buffer("static_std", torch.ones(self.static_dim))
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.gate_init_bias = float(gate_init_bias)
        self.route_tau = float(route_tau)
        self.candidate_tau = float(candidate_tau)
        self.familiarity_tau = float(familiarity_tau)
        bounds = [float(item) for item in str(residual_bounds).split(",")]
        if len(bounds) != 3:
            raise ValueError(
                f"residual_bounds must have 3 values, got {residual_bounds}"
            )
        self.register_buffer(
            "residual_bounds", torch.tensor(bounds, dtype=torch.float32)
        )
        self.register_buffer(
            "physical_per_normalized",
            torch.tensor(PHYSICAL_PER_NORMALIZED, dtype=torch.float32),
        )
        self.base_in = nn.Linear(self.action_dim * 3, self.d_model)
        self.waypoint_pos = nn.Parameter(
            torch.randn(1, self.horizon, self.d_model) * 0.02
        )
        self.query_history_in = nn.Sequential(
            nn.LayerNorm(self.history_dim),
            nn.Linear(self.history_dim, self.d_model),
        )
        self.candidate_history_in = nn.Sequential(
            nn.LayerNorm(self.history_dim),
            nn.Linear(self.history_dim, self.d_model),
        )
        self.candidate_residual_in = nn.Sequential(
            nn.LayerNorm(self.horizon * self.action_dim),
            nn.Linear(self.horizon * self.action_dim, self.d_model),
        )
        self.candidate_stats_in = nn.Linear(CANDIDATE_STAT_DIM, self.d_model)
        self.candidate_type = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.query_type = nn.Parameter(torch.randn(1, self.d_model) * 0.02)
        self.scene_type = nn.Parameter(torch.randn(1, self.d_model) * 0.02)
        self.scene_in = nn.Sequential(
            nn.LayerNorm(self.scene_dim),
            nn.Linear(self.scene_dim, self.d_model),
        )
        self.static_in = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.static_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )
        self.static_type = nn.Parameter(torch.randn(1, self.d_model) * 0.02)
        self.familiarity_in = nn.Linear(FAMILIARITY_DIM, self.d_model)
        self.attended_residual_in = nn.Linear(
            self.horizon * self.action_dim, self.d_model
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.heads,
            dim_feedforward=2 * self.d_model,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=self.layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(self.d_model * 6),
            nn.Linear(self.d_model * 6, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
        )
        self.residual_head = nn.Linear(
            self.d_model, self.hypotheses * self.horizon * self.action_dim
        )
        self.route_head = nn.Linear(self.d_model, self.hypotheses)
        self.gate_head = nn.Linear(self.d_model, 1)
        self.candidate_score_head = nn.Linear(self.d_model, 1)
        nn.init.normal_(self.residual_head.weight, std=0.002)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.route_head.weight)
        nn.init.zeros_(self.route_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, self.gate_init_bias)
        nn.init.zeros_(self.candidate_score_head.weight)
        nn.init.zeros_(self.candidate_score_head.bias)

    def config(self) -> dict:
        return {
            "horizon": self.horizon,
            "action_dim": self.action_dim,
            "candidate_count": self.candidate_count,
            "history_dim": self.history_dim,
            "scene_dim": self.scene_dim,
            "static_dim": self.static_dim,
            "hypotheses": self.hypotheses,
            "d_model": self.d_model,
            "heads": self.heads,
            "layers": self.layers,
            "dropout": self.dropout,
            "residual_bounds": ",".join(
                f"{float(value):g}" for value in self.residual_bounds.tolist()
            ),
            "gate_init_bias": self.gate_init_bias,
            "route_tau": self.route_tau,
            "candidate_tau": self.candidate_tau,
            "familiarity_tau": self.familiarity_tau,
        }

    def set_static_normalization(
        self, mean: torch.Tensor, std: torch.Tensor
    ) -> None:
        mean = mean.to(device=self.static_mean.device, dtype=torch.float32).reshape(-1)
        std = std.to(device=self.static_std.device, dtype=torch.float32).reshape(-1)
        if mean.numel() != self.static_dim or std.numel() != self.static_dim:
            raise ValueError(
                f"static normalization size mismatch: {mean.numel()} / {std.numel()}"
            )
        self.static_mean.copy_(mean)
        self.static_std.copy_(std.clamp_min(1e-3))

    def forward(
        self,
        *,
        base_norm: torch.Tensor,
        query_history: torch.Tensor,
        query_anchor: torch.Tensor,
        cand_history: torch.Tensor,
        cand_residual: torch.Tensor,
        cand_valid: torch.Tensor,
        scene_features: torch.Tensor,
        static_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = int(base_norm.shape[0])
        base = base_norm.float()
        anchor = query_anchor.float()
        query_hist = query_history.float()
        cand_hist = cand_history.float()
        cand_res = cand_residual.float()
        valid = cand_valid.bool()
        scene = scene_features.float()
        static = static_features.float()
        scale = self.physical_per_normalized.view(1, 1, 1, 3)
        mode_norm = anchor[:, None, :, :] + cand_res
        mode_delta = (mode_norm - base[:, None, :, :]) * scale
        mode_xy = torch.linalg.norm(mode_delta[..., :2], dim=-1)
        mode_xy_mean = mode_xy.mean(dim=-1)
        mode_xy_end = mode_xy[:, :, -1]
        mode_lateral = mode_delta[..., 1].abs().mean(dim=-1)
        mode_yaw = mode_delta[..., 2].abs().mean(dim=-1)
        sim_history = F.cosine_similarity(
            query_hist[:, None, :], cand_hist, dim=-1, eps=1e-6
        )
        valid_float = valid.float()
        candidate_stats = torch.stack(
            [
                sim_history,
                valid_float,
                mode_xy_mean,
                mode_xy_end,
                mode_lateral,
                mode_yaw,
                mode_delta[..., 0].mean(dim=-1),
                mode_delta[..., 1].mean(dim=-1),
            ],
            dim=-1,
        )
        candidate_tokens = (
            self.candidate_history_in(cand_hist)
            + self.candidate_residual_in(
                cand_res.reshape(batch, self.candidate_count, -1)
            )
            + self.candidate_stats_in(candidate_stats)
            + self.candidate_type
        )
        base_tokens = (
            self.base_in(torch.cat([base, anchor, base - anchor], dim=-1))
            + self.waypoint_pos
        )
        query_token = (
            self.query_history_in(query_hist) + self.query_type
        ).unsqueeze(1)
        scene_token = (self.scene_in(scene) + self.scene_type).unsqueeze(1)
        static_normalized = (static - self.static_mean) / self.static_std
        static_token = (
            self.static_in(static_normalized) + self.static_type
        ).unsqueeze(1)
        anchor_delta = (anchor - base) * self.physical_per_normalized.view(
            1, 1, 3
        )
        anchor_xy = torch.linalg.norm(anchor_delta[..., :2], dim=-1).mean(dim=-1)
        familiarity = torch.stack(
            [
                valid_float.mean(dim=-1),
                sim_history[:, 0],
                sim_history.mean(dim=-1),
                sim_history.max(dim=-1).values,
                sim_history.std(dim=-1, unbiased=False),
                mode_xy_mean[:, 0],
                mode_xy_mean.mean(dim=-1),
                mode_xy_mean.std(dim=-1, unbiased=False),
                mode_xy_end.mean(dim=-1),
                mode_lateral.mean(dim=-1),
                mode_yaw.mean(dim=-1),
                anchor_xy,
            ],
            dim=-1,
        )
        familiarity_token = self.familiarity_in(familiarity).unsqueeze(1)
        tokens = torch.cat(
            [
                base_tokens,
                candidate_tokens,
                query_token,
                scene_token,
                static_token,
                familiarity_token,
            ],
            dim=1,
        )
        padding = torch.zeros(
            (batch, tokens.shape[1]), dtype=torch.bool, device=tokens.device
        )
        candidate_start = self.horizon
        padding[
            :, candidate_start : candidate_start + self.candidate_count
        ] = ~valid
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        encoded = self.final_norm(encoded)
        base_hidden = encoded[:, : self.horizon]
        candidate_hidden = encoded[
            :, self.horizon : self.horizon + self.candidate_count
        ]
        candidate_mean = (
            candidate_hidden * valid_float.unsqueeze(-1)
        ).sum(dim=1) / valid_float.sum(dim=1, keepdim=True).clamp_min(1.0)
        query_start = self.horizon + self.candidate_count
        query_hidden = encoded[:, query_start]
        scene_hidden = encoded[:, query_start + 1]
        static_hidden = encoded[:, query_start + 2]
        candidate_logits = self.candidate_score_head(candidate_hidden).squeeze(-1)
        has_valid = valid.any(dim=-1, keepdim=True)
        candidate_logits = candidate_logits.masked_fill(~valid, -1e9)
        candidate_logits = torch.where(
            has_valid, candidate_logits, torch.zeros_like(candidate_logits)
        )
        candidate_weights = torch.softmax(candidate_logits, dim=-1)
        candidate_weights = torch.where(
            valid, candidate_weights, torch.zeros_like(candidate_weights)
        )
        candidate_weights = torch.where(
            has_valid, candidate_weights, torch.zeros_like(candidate_weights)
        )
        attended_residual = (
            candidate_weights[:, :, None, None] * mode_delta
        ).sum(dim=1)
        attended_feature = self.attended_residual_in(
            attended_residual.reshape(batch, -1)
        )
        pooled = torch.cat(
            [
                base_hidden.mean(dim=1),
                candidate_mean,
                query_hidden,
                scene_hidden,
                static_hidden,
                attended_feature,
            ],
            dim=-1,
        )
        hidden = self.head(pooled)
        delta_raw = self.residual_head(hidden).reshape(
            batch, self.hypotheses, self.horizon, self.action_dim
        )
        delta_phys = torch.tanh(delta_raw) * self.residual_bounds.view(
            1, 1, 1, self.action_dim
        )
        route_logits = self.route_head(hidden)
        gate_logit = self.gate_head(hidden).squeeze(-1)
        gate = torch.sigmoid(gate_logit)
        return {
            "delta_phys": delta_phys,
            "route_logits": route_logits,
            "gate": gate,
            "gate_logit": gate_logit,
            "candidate_logits": candidate_logits,
            "candidate_weights": candidate_weights,
            "attended_residual": attended_residual,
            "mode_delta": mode_delta,
            "familiarity": familiarity,
            "residual_bounds": self.residual_bounds,
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {"config": self.config(), "state_dict": self.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path: str, device: torch.device) -> "FamiliarDynamicMemoryPolicy":
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        return model.to(device).eval()


def compute_pose_metrics(
    pred_phys: torch.Tensor, target_phys: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-trajectory ADE, FDE and heading MAE."""
    xy_error = torch.linalg.norm(
        pred_phys[..., :2] - target_phys[..., :2], dim=-1
    )
    ade = xy_error.mean(dim=-1)
    fde = xy_error[..., -1]
    heading_error = pred_phys[..., 2] - target_phys[..., 2]
    heading_error = torch.atan2(
        torch.sin(heading_error), torch.cos(heading_error)
    ).abs()
    heading = heading_error.mean(dim=-1)
    return ade, fde, heading


def familiar_dynamic_memory_loss(
    outputs: dict[str, torch.Tensor],
    *,
    base_norm: torch.Tensor,
    target_norm: torch.Tensor,
    query_anchor: torch.Tensor,
    cand_residual: torch.Tensor,
    cand_valid: torch.Tensor,
    route_tau: float = 0.2,
    candidate_tau: float = 0.25,
    familiarity_tau: float = 0.25,
    weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
    """Trajectory, routing, mode-ranking and familiarity-calibration losses."""
    weights = dict(weights or {})
    base_phys = denormalize_pose_torch(base_norm.float())
    target_phys = denormalize_pose_torch(target_norm.float())
    gate = outputs["gate"].float()
    delta_phys = outputs["delta_phys"].float()
    pred_phys = base_phys[:, None] + gate[:, None, None, None] * delta_phys
    ade_h, fde_h, heading_h = compute_pose_metrics(pred_phys, target_phys[:, None])
    composite_h = ade_h + 0.5 * fde_h + 0.5 * heading_h
    best_index = composite_h.argmin(dim=1)
    route_index = outputs["route_logits"].detach().argmax(dim=1)
    best_composite = composite_h.gather(1, best_index[:, None]).squeeze(1)
    trajectory_loss = best_composite.mean() + 0.25 * composite_h.mean()
    route_target = torch.softmax(
        -composite_h.detach() / max(float(route_tau), 1e-6), dim=-1
    )
    route_loss = (
        -route_target
        * torch.log_softmax(outputs["route_logits"].float(), dim=-1)
    ).sum(dim=-1).mean()
    mode_norm = query_anchor.float()[:, None] + cand_residual.float()
    mode_phys = denormalize_pose_torch(mode_norm)
    mode_ade, _, _ = compute_pose_metrics(
        mode_phys, target_phys[:, None].expand_as(mode_phys)
    )
    valid = cand_valid.bool()
    base_ade, _, _ = compute_pose_metrics(base_phys, target_phys)
    large = torch.full_like(mode_ade, 1e6)
    masked_mode_ade = torch.where(valid, mode_ade, large)
    has_valid = valid.any(dim=-1)
    min_mode_ade = masked_mode_ade.min(dim=1).values
    min_mode_ade = torch.where(has_valid, min_mode_ade, base_ade)
    candidate_target = torch.softmax(
        (base_ade[:, None] - mode_ade.detach()) / max(float(candidate_tau), 1e-6),
        dim=-1,
    )
    candidate_target = candidate_target * valid.float()
    candidate_target = candidate_target / candidate_target.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-6)
    candidate_log_probs = torch.log_softmax(
        outputs["candidate_logits"].float().masked_fill(~valid, -1e9), dim=-1
    )
    candidate_log_probs = torch.where(
        has_valid[:, None],
        candidate_log_probs,
        torch.zeros_like(candidate_log_probs),
    )
    candidate_loss = -(candidate_target * candidate_log_probs).sum(dim=-1)
    candidate_loss = (
        candidate_loss[has_valid].mean()
        if has_valid.any()
        else candidate_loss.new_zeros(())
    )
    familiarity_target = torch.sigmoid(
        (base_ade - min_mode_ade) / max(float(familiarity_tau), 1e-6)
    )
    gate_loss = F.binary_cross_entropy_with_logits(
        outputs["gate_logit"].float(), familiarity_target
    )
    bounds = outputs["residual_bounds"].float()
    residual = delta_phys / bounds.view(1, 1, 1, -1)
    residual_reg = 0.01 * residual.pow(2).mean()
    smooth_reg = 0.005 * (
        delta_phys[:, :, 1:, :] - delta_phys[:, :, :-1, :]
    ).pow(2).mean()
    loss = (
        trajectory_loss
        + float(weights.get("route_weight", 0.5)) * route_loss
        + float(weights.get("candidate_weight", 0.5)) * candidate_loss
        + float(weights.get("gate_weight", 0.5)) * gate_loss
        + residual_reg
        + smooth_reg
    )
    mode_ade_valid = torch.where(valid, mode_ade, large)
    best_mode = mode_ade_valid.argmin(dim=1)
    candidate_top1 = (
        outputs["candidate_logits"].detach().argmax(dim=1) == best_mode
    ).float()[has_valid].mean() if has_valid.any() else base_ade.new_tensor(0.0)
    routed_ade = ade_h.gather(1, route_index[:, None]).mean()
    routed_fde = fde_h.gather(1, route_index[:, None]).mean()
    routed_heading = heading_h.gather(1, route_index[:, None]).mean()
    oracle_ade = ade_h.gather(1, best_index[:, None]).mean()
    metrics = {
        "loss": float(loss.detach()),
        "trajectory_loss": float(trajectory_loss.detach()),
        "route_loss": float(route_loss.detach()),
        "candidate_loss": float(candidate_loss.detach()),
        "gate_loss": float(gate_loss.detach()),
        "ade": float(routed_ade.detach()),
        "fde": float(routed_fde.detach()),
        "heading": float(routed_heading.detach()),
        "oracle_ade": float(oracle_ade.detach()),
        "base_ade": float(base_ade.mean().detach()),
        "gate_mean": float(gate.mean().detach()),
        "familiarity_target_mean": float(familiarity_target.mean().detach()),
        "candidate_top1": float(candidate_top1.detach()),
    }
    return loss, metrics, {
        "best_index": best_index,
        "familiarity_target": familiarity_target,
    }
