"""Reliability-aware cross-modal action decoder over SSM memory tokens.

Existing trajectory features store the reliability-pooled SSM latent on a
``3 x 4 x 6`` grid, which can be reorganized into 72 spatial-temporal memory
tokens.  This decoder lets each future horizon query attend to reliable memory
tokens, performs two iterative refinement stages, and predicts learned
scene-level and horizon-level trust gates in addition to the physical residual
and heteroscedastic log-variance.
"""

from __future__ import annotations

import os

import torch
from torch import nn
from torch.nn import functional as F

from dcrm.injection.action_refiner import (
    FEATURE_DIM,
    LATENT_CHANNELS,
    denormalize_action_poses_torch,
)

GRID_T = 3
GRID_H = 4
GRID_W = 6
TOKEN_COUNT = GRID_T * GRID_H * GRID_W
LATENT_TOKEN_DIM = LATENT_CHANNELS * 2 + 1
META_DIM = 34


def features_to_memory_tokens(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorganize flattened refiner features into ``[B, 72, 97]`` tokens."""
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"features must be [B,{FEATURE_DIM}], got {tuple(features.shape)}"
        )
    batch = features.shape[0]
    latent_size = LATENT_CHANNELS * TOKEN_COUNT
    latent = features[:, :latent_size].reshape(
        batch, LATENT_CHANNELS, GRID_T, GRID_H, GRID_W
    )
    delta = features[:, latent_size : 2 * latent_size].reshape(
        batch, LATENT_CHANNELS, GRID_T, GRID_H, GRID_W
    )
    weight = features[:, 2 * latent_size : 2 * latent_size + TOKEN_COUNT].reshape(
        batch, TOKEN_COUNT, 1
    )
    latent_tokens = latent.permute(0, 2, 3, 4, 1).reshape(batch, TOKEN_COUNT, LATENT_CHANNELS)
    delta_tokens = delta.permute(0, 2, 3, 4, 1).reshape(batch, TOKEN_COUNT, LATENT_CHANNELS)
    tokens = torch.cat([latent_tokens, delta_tokens, weight], dim=-1)
    metadata = features[:, -META_DIM:]
    reliability = weight.squeeze(-1)
    return tokens, metadata, reliability


class _CrossAttentionBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.heads = int(heads)
        self.head_dim = self.hidden // self.heads
        if self.heads * self.head_dim != self.hidden:
            raise ValueError("hidden must be divisible by heads")
        self.q_proj = nn.Linear(self.hidden, self.hidden)
        self.k_proj = nn.Linear(self.hidden, self.hidden)
        self.v_proj = nn.Linear(self.hidden, self.hidden)
        self.out_proj = nn.Linear(self.hidden, self.hidden)
        self.norm1 = nn.LayerNorm(self.hidden)
        self.norm2 = nn.LayerNorm(self.hidden)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden, self.hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden * 2, self.hidden),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, q_len, _ = query.shape
        n_tokens = key_value.shape[1]
        q = self.q_proj(query).view(batch, q_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(batch, n_tokens, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(batch, n_tokens, self.heads, self.head_dim).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / (float(self.head_dim) ** 0.5)
        if key_bias is not None:
            logits = logits + key_bias[:, None, None, :]
        attention = torch.softmax(logits, dim=-1)
        attended = attention @ v
        attended = attended.transpose(1, 2).reshape(batch, q_len, self.hidden)
        query = query + self.dropout(self.out_proj(attended))
        query = self.norm1(query)
        query = query + self.dropout(self.mlp(self.norm2(query)))
        return query


class CrossModalActionDecoder(nn.Module):
    """Two-stage cross-attention decoder with learned reliability gating."""

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        hidden: int = 128,
        heads: int = 4,
        horizon: int = 8,
        action_dim: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if feature_dim != FEATURE_DIM:
            raise ValueError(f"feature_dim must be {FEATURE_DIM}, got {feature_dim}")
        self.feature_dim = int(feature_dim)
        self.hidden = int(hidden)
        self.heads = int(heads)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.register_buffer("token_mean", torch.zeros(LATENT_TOKEN_DIM))
        self.register_buffer("token_std", torch.ones(LATENT_TOKEN_DIM))
        self.register_buffer("meta_mean", torch.zeros(META_DIM))
        self.register_buffer("meta_std", torch.ones(META_DIM))
        self.register_buffer("residual_bound", torch.tensor([2.0, 2.0, 0.25]))
        self.token_proj = nn.Linear(LATENT_TOKEN_DIM, self.hidden)
        self.token_pos = nn.Embedding(TOKEN_COUNT, self.hidden)
        self.reliability_proj = nn.Linear(1, self.hidden)
        self.token_norm = nn.LayerNorm(self.hidden)
        self.query_proj = nn.Linear(7, self.hidden)
        self.horizon_embed = nn.Embedding(self.horizon, self.hidden)
        self.scene_proj = nn.Linear(META_DIM, self.hidden)
        self.query_norm = nn.LayerNorm(self.hidden)
        self.block1 = _CrossAttentionBlock(self.hidden, self.heads, dropout)
        self.block2 = _CrossAttentionBlock(self.hidden, self.heads, dropout)
        self.delta_proj = nn.Linear(3, self.hidden)
        self.delta_head1 = nn.Linear(self.hidden, 3)
        self.delta_head2 = nn.Linear(self.hidden, 3)
        self.logvar_head = nn.Linear(self.hidden, 1)
        self.gate_scene_head = nn.Linear(self.hidden, 1)
        self.gate_horizon_head = nn.Linear(self.hidden, 1)
        for head in (self.delta_head1, self.delta_head2, self.logvar_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.gate_scene_head.bias, 1.0)
        nn.init.constant_(self.gate_horizon_head.bias, 1.0)

    def set_normalization_from_features(self, train_features: torch.Tensor) -> None:
        tokens, metadata, _ = features_to_memory_tokens(
            train_features.detach().float().cpu()
        )
        token_mean = tokens.mean(dim=(0, 1))
        token_std = tokens.std(dim=(0, 1), unbiased=False).clamp_min(1e-3)
        meta_mean = metadata.mean(dim=0)
        meta_std = metadata.std(dim=0, unbiased=False).clamp_min(1e-3)
        self.token_mean.copy_(token_mean)
        self.token_std.copy_(token_std)
        self.meta_mean.copy_(meta_mean)
        self.meta_std.copy_(meta_std)

    def forward(
        self,
        features: torch.Tensor,
        base_norm: torch.Tensor,
        prior_norm: torch.Tensor,
        prior_weights: torch.Tensor,
        quality: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = features.shape[0]
        tokens, metadata, reliability = features_to_memory_tokens(features.float())
        tokens = (tokens - self.token_mean.view(1, 1, -1)) / self.token_std.view(
            1, 1, -1
        )
        metadata = (metadata - self.meta_mean.view(1, -1)) / self.meta_std.view(
            1, -1
        )
        token_hidden = (
            self.token_proj(tokens)
            + self.token_pos.weight.unsqueeze(0)
            + self.reliability_proj(reliability.unsqueeze(-1))
        )
        token_hidden = self.token_norm(token_hidden)
        key_bias = torch.log(reliability.clamp_min(0.05))
        query_input = torch.cat(
            [
                base_norm.float(),
                prior_norm.float(),
                prior_weights.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        query = (
            self.query_proj(query_input)
            + self.horizon_embed.weight.unsqueeze(0)
            + self.scene_proj(metadata).unsqueeze(1)
        )
        query = self.query_norm(query)
        stage1 = self.block1(query, token_hidden, key_bias)
        delta1 = torch.tanh(self.delta_head1(stage1)) * self.residual_bound.view(
            1, 1, -1
        ) * 0.5
        stage2_query = stage1 + self.horizon_embed.weight.unsqueeze(0) + self.delta_proj(
            delta1
        )
        stage2 = self.block2(stage2_query, token_hidden, key_bias)
        delta2 = torch.tanh(self.delta_head2(stage2)) * self.residual_bound.view(
            1, 1, -1
        ) * 0.5
        delta_phys = delta1 + delta2
        log_var = self.logvar_head(stage2).squeeze(-1).clamp(-6.0, 4.0)
        gate_scene = torch.sigmoid(self.gate_scene_head(stage2.mean(dim=1)))
        gate_horizon = torch.sigmoid(self.gate_horizon_head(stage2).squeeze(-1))
        gate = gate_scene * gate_horizon
        effective = delta_phys * gate.unsqueeze(-1)
        if quality is not None:
            effective = effective * quality.float().view(batch, 1, 1)
        return {
            "delta_phys": delta_phys,
            "effective_delta": effective,
            "gate_scene": gate_scene.squeeze(-1),
            "gate_horizon": gate_horizon,
            "log_var": log_var,
        }


def action_decoder_loss(
    out: dict[str, torch.Tensor],
    base_norm: torch.Tensor,
    target_norm: torch.Tensor,
    *,
    hard_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    base = denormalize_action_poses_torch(base_norm.float())
    pred = base + out["effective_delta"].float()
    target = denormalize_action_poses_torch(target_norm.float())
    error_sq = (pred[..., :2] - target[..., :2]).pow(2).sum(dim=-1)
    log_var = out["log_var"].float()
    nll_sample = 0.5 * (torch.exp(-log_var) * error_sq + log_var).mean(dim=1)
    ade_sample = torch.sqrt(error_sq + 1e-6).mean(dim=1)
    fde_sample = torch.sqrt(error_sq[:, -1] + 1e-6)
    heading = pred[..., 2] - target[..., 2]
    heading = torch.atan2(torch.sin(heading), torch.cos(heading)).abs().mean(dim=1)
    delta_reg = out["delta_phys"].float().pow(2).flatten(1).mean(dim=1)
    base_error = torch.sqrt(
        (base[..., :2] - target[..., :2]).pow(2).sum(dim=-1) + 1e-6
    ).mean(dim=1)
    if hard_weight > 0.0:
        scale = base_error.detach().mean().clamp_min(1e-6)
        weights = 1.0 + float(hard_weight) * (base_error.detach() / scale).clamp(0.0, 3.0)
        weights = weights / weights.mean().clamp_min(1e-6)
    else:
        weights = torch.ones_like(base_error)
    loss_per_sample = (
        0.5 * nll_sample
        + ade_sample
        + 0.5 * fde_sample
        + 0.5 * heading
        + 0.01 * delta_reg
    )
    loss = (weights * loss_per_sample).mean()
    metrics = {
        "loss": float(loss.detach()),
        "nll": float(nll_sample.mean().detach()),
        "ade": float(ade_sample.mean().detach()),
        "fde": float(fde_sample.mean().detach()),
        "heading": float(heading.mean().detach()),
        "gate": float(out["gate_scene"].mean().detach() * out["gate_horizon"].mean().detach()),
    }
    return loss, metrics


def save_action_decoder(path: str, model: CrossModalActionDecoder, config: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"config": dict(config), "state_dict": model.state_dict()}, path)


def load_action_decoder(path: str, device: str = "cpu") -> tuple[CrossModalActionDecoder, dict]:
    checkpoint = torch.load(path, map_location=device)
    config = dict(checkpoint["config"])
    model = CrossModalActionDecoder(
        feature_dim=int(config.get("feature_dim", FEATURE_DIM)),
        hidden=int(config.get("hidden", 128)),
        heads=int(config.get("heads", 4)),
        horizon=int(config.get("horizon", 8)),
        action_dim=int(config.get("action_dim", 3)),
        dropout=float(config.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), config
