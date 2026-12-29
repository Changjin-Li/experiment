"""Learned multimodal trajectory planner head."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultimodalPlannerHead(nn.Module):
    """Decode K learned trajectory modes from scene and memory tokens."""

    def __init__(
        self,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 2,
        modes: int = 4,
        action_horizon: int = 8,
        action_dim: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.modes = int(modes)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.mode_queries = nn.Parameter(
            torch.randn(1, self.modes, d_model) * 0.02
        )
        self.mode_position = nn.Parameter(
            torch.randn(1, self.action_horizon, d_model) * 0.02
        )
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            layer, num_layers=max(int(layers), 1)
        )
        self.norm = nn.LayerNorm(d_model)
        self.trajectory_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.action_horizon * self.action_dim),
        )
        self.mode_head = nn.Linear(d_model, 1)
        self.uncertainty_head = nn.Linear(d_model, 1)
        self.video_condition = nn.Linear(d_model, d_model)

    def forward(
        self,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
        memory_tokens: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        video_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        condition = [scene_tokens]
        mask = [scene_mask.bool()]
        if memory_tokens is not None:
            condition.append(memory_tokens)
            if memory_mask is None:
                memory_mask = torch.ones(
                    memory_tokens.shape[:2],
                    device=memory_tokens.device,
                    dtype=torch.bool,
                )
            mask.append(memory_mask.bool())
        if video_tokens is not None:
            condition.append(self.video_condition(video_tokens))
            mask.append(
                torch.ones(
                    video_tokens.shape[:2],
                    device=video_tokens.device,
                    dtype=torch.bool,
                )
            )
        condition_tokens = torch.cat(condition, dim=1)
        condition_mask = torch.cat(mask, dim=1)
        queries = self.mode_queries.expand(
            scene_tokens.shape[0], -1, -1
        )
        hidden = self.norm(
            self.decoder(
                queries,
                condition_tokens,
                memory_key_padding_mask=~condition_mask,
            )
        )
        trajectory = self.trajectory_head(hidden).reshape(
            scene_tokens.shape[0],
            self.modes,
            self.action_horizon,
            self.action_dim,
        )
        mode_logits = self.mode_head(hidden).squeeze(-1)
        uncertainty = torch.nn.functional.softplus(
            self.uncertainty_head(hidden).squeeze(-1)
        )
        return {
            "trajectories": trajectory,
            "mode_logits": mode_logits,
            "uncertainty": uncertainty,
            "features": hidden,
        }
