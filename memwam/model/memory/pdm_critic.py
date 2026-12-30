"""Scene-conditioned PDM utility critic for retrieved trajectory hypotheses."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..blocks import ConditionBlock, MultiHeadAttention
from .action_prior import ActionSceneKeyEncoder


class PDMUtilityCritic(nn.Module):
    """Predict PDM components of a trajectory conditioned on the scene."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        visual_dim: int = 7055,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
        action_horizon: int = 8,
        action_dim: int = 3,
        num_blocks: int = 2,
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
            torch.randn(1, action_horizon, d_model) * 0.02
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
        self.trajectory_query = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.trajectory_attention = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
        )
        self.component_head = nn.Linear(d_model, 5)
        self.utility_head = nn.Linear(d_model, 1)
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
            "key": self.feature_dropout(self.scene_encoder.key_mlp(pooled)),
            "pooled": self.feature_dropout(pooled),
        }

    def score_trajectories(
        self,
        trajectory: torch.Tensor,
        scene: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Score trajectories sharing one encoded scene bundle.

        ``trajectory`` is ``[B, H, 3]`` or ``[B, C, H, 3]``; the scene bundle
        holds a batch ``B`` and is expanded over the candidate dimension.
        """
        candidates = trajectory.ndim == 4
        if candidates:
            batch, count, horizon, dim = trajectory.shape
            flat = trajectory.reshape(batch * count, horizon, dim)
        else:
            batch = trajectory.shape[0]
            count = 1
            flat = trajectory
        tokens = (
            self.trajectory_encoder(flat.float())
            + self.position[:, : flat.shape[1]]
        )
        scene_tokens = scene["tokens"]
        scene_mask = scene["mask"]
        scene_key = scene["key"]
        pooled = scene["pooled"]
        if count > 1:
            scene_tokens = (
                scene_tokens[:, None]
                .expand(-1, count, -1, -1)
                .reshape(batch * count, scene_tokens.shape[1], -1)
            )
            scene_mask = (
                scene_mask[:, None]
                .expand(-1, count, -1)
                .reshape(batch * count, -1)
            )
            scene_key = (
                scene_key[:, None]
                .expand(-1, count, -1)
                .reshape(batch * count, -1)
            )
            pooled = (
                pooled[:, None]
                .expand(-1, count, -1)
                .reshape(batch * count, -1)
            )
        for block in self.blocks:
            tokens = block(
                tokens,
                memory_tokens=scene_tokens,
                memory_mask=scene_mask,
            )
        query = self.trajectory_query.expand(tokens.shape[0], -1, -1)
        trajectory_embedding = self.trajectory_attention(
            query, tokens
        ).squeeze(1)
        hidden = self.fusion(
            torch.cat([scene_key, trajectory_embedding, pooled], dim=-1)
        )
        logits = self.component_head(hidden)
        probabilities = torch.sigmoid(logits)
        pdms_logit = self.utility_head(hidden).squeeze(-1)
        pdms = torch.sigmoid(pdms_logit)
        if candidates:
            logits = logits.reshape(batch, count, -1)
            probabilities = probabilities.reshape(batch, count, -1)
            pdms_logit = pdms_logit.reshape(batch, count)
            pdms = pdms.reshape(batch, count)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "pdms_logit": pdms_logit,
            "pdms": pdms,
            "component_product": probabilities.prod(dim=-1),
        }

    def forward(
        self,
        *,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
        trajectory: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        scene = self.encode_scene(
            route_bev=route_bev,
            agent_features=agent_features,
            agent_mask=agent_mask,
            proprio=proprio,
            context=context,
            visual_features=visual_features,
        )
        return self.score_trajectories(trajectory, scene)
