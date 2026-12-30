"""Pairwise PDM-delta critic comparing candidate trajectories to a base plan."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..blocks import ConditionBlock, MultiHeadAttention
from .action_prior import ActionSceneKeyEncoder


class PDMDeltaCritic(nn.Module):
    """Predict the PDM difference of each candidate relative to a base plan."""

    def __init__(
        self,
        *,
        d_model: int = 192,
        heads: int = 4,
        dropout: float = 0.15,
        visual_dim: int = 7055,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
        action_horizon: int = 8,
        action_dim: int = 3,
        num_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.scene_encoder = ActionSceneKeyEncoder(
            d_model=d_model,
            heads=heads,
            dropout=dropout,
            key_dim=d_model,
            num_blocks=num_blocks,
            visual_dim=visual_dim,
            route_in_channels=route_in_channels,
            route_patch_size=route_patch_size,
            agent_dim=agent_dim,
            proprio_dim=proprio_dim,
            context_dim=context_dim,
        )
        self.trajectory_encoder = nn.Sequential(
            nn.LayerNorm(action_dim),
            nn.Linear(action_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.position = nn.Parameter(
            torch.randn(1, 2 * action_horizon, d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(2, d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    d_model,
                    heads,
                    ffn_dim=2 * d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(num_blocks), 1))
            ]
        )
        self.pool_query = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.pool_attention = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(d_model, 1)
        self.feature_dropout = nn.Dropout(dropout)

    def encode_scene(
        self,
        *,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        scene_tokens, scene_mask, pooled = (
            self.scene_encoder.encode_tokens(
                route_bev,
                agent_features,
                agent_mask,
                proprio,
                context,
                visual_features,
            )
        )
        return {
            "tokens": self.feature_dropout(scene_tokens),
            "mask": scene_mask,
            "key": self.feature_dropout(
                self.scene_encoder.key_mlp(pooled)
            ),
            "pooled": self.feature_dropout(pooled),
        }

    def score_deltas(
        self,
        base_action: torch.Tensor,
        candidate_actions: torch.Tensor,
        scene: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        batch, count = candidate_actions.shape[:2]
        horizon = candidate_actions.shape[2]
        flat_candidates = candidate_actions.reshape(
            batch * count, horizon, -1
        )
        flat_base = (
            base_action[:, None]
            .expand(-1, count, -1, -1)
            .reshape(batch * count, horizon, -1)
        )
        base_tokens = (
            self.trajectory_encoder(flat_base.float())
            + self.position[:, :horizon]
            + self.type_embedding[0]
        )
        candidate_tokens = (
            self.trajectory_encoder(flat_candidates.float())
            + self.position[:, horizon : 2 * horizon]
            + self.type_embedding[1]
        )
        tokens = torch.cat([base_tokens, candidate_tokens], dim=1)
        scene_tokens = (
            scene["tokens"][:, None]
            .expand(-1, count, -1, -1)
            .reshape(batch * count, scene["tokens"].shape[1], -1)
        )
        scene_mask = (
            scene["mask"][:, None]
            .expand(-1, count, -1)
            .reshape(batch * count, -1)
        )
        for block in self.blocks:
            tokens = block(
                tokens,
                memory_tokens=scene_tokens,
                memory_mask=scene_mask,
            )
        query = self.pool_query.expand(tokens.shape[0], -1, -1)
        pooled = self.pool_attention(query, tokens).squeeze(1)
        scene_key = (
            scene["key"][:, None]
            .expand(-1, count, -1)
            .reshape(batch * count, -1)
        )
        scene_pooled = (
            scene["pooled"][:, None]
            .expand(-1, count, -1)
            .reshape(batch * count, -1)
        )
        hidden = self.fusion(
            torch.cat([scene_key, pooled, scene_pooled], dim=-1)
        )
        delta = self.delta_head(hidden).squeeze(-1).reshape(batch, count)
        return {"delta": delta}
