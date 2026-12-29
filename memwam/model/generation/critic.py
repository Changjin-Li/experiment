"""Learned world/PDM reward critic for MemWAM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WorldPDMCritic(nn.Module):
    """Predict PDM utility and safety-violation probabilities from tokens."""

    def __init__(
        self,
        d_model: int = 256,
        hidden_dim: int = 256,
        action_horizon: int = 8,
        action_dim: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.scene_pool = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.memory_pool = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(action_dim),
            nn.Linear(action_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.scene_query = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.memory_query = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.action_query = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.video_encoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        fusion_dim = 4 * d_model
        self.shared = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.pdms_head = nn.Linear(hidden_dim, 1)
        self.unsafe_head = nn.Linear(hidden_dim, 3)
        self.uncertainty_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _attention_pool(
        tokens: torch.Tensor,
        mask: torch.Tensor,
        query: torch.Tensor,
    ) -> torch.Tensor:
        logits = torch.matmul(query, tokens.transpose(1, 2)) / (
            tokens.shape[-1] ** 0.5
        )
        logits = logits.masked_fill(~mask[:, None, :], -1e9)
        weights = torch.softmax(logits, dim=-1)
        return torch.matmul(weights, tokens)[:, 0]

    def forward(
        self,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
        memory_tokens: torch.Tensor,
        video_tokens: torch.Tensor,
        action_trajectory: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = scene_tokens.shape[0]
        scene = self.scene_pool(
            self._attention_pool(
                scene_tokens,
                scene_mask.bool(),
                self.scene_query.expand(batch, -1, -1),
            )
        )
        memory_mask = torch.ones(
            memory_tokens.shape[:2],
            device=memory_tokens.device,
            dtype=torch.bool,
        )
        memory = self.memory_pool(
            self._attention_pool(
                memory_tokens,
                memory_mask,
                self.memory_query.expand(batch, -1, -1),
            )
        )
        action_tokens = self.action_encoder(action_trajectory.float())
        action_mask = torch.ones(
            action_tokens.shape[:2],
            device=action_tokens.device,
            dtype=torch.bool,
        )
        action = self._attention_pool(
            action_tokens,
            action_mask,
            self.action_query.expand(batch, -1, -1),
        )
        video_mask = torch.ones(
            video_tokens.shape[:2],
            device=video_tokens.device,
            dtype=torch.bool,
        )
        video = self.video_encoder(
            self._attention_pool(
                video_tokens,
                video_mask,
                self.scene_query.expand(batch, -1, -1),
            )
        )
        hidden = self.shared(
            torch.cat([scene, memory, action, video], dim=-1)
        )
        return {
            "pdms": self.pdms_head(hidden).squeeze(-1),
            "unsafe_logits": self.unsafe_head(hidden),
            "uncertainty": F.softplus(
                self.uncertainty_head(hidden).squeeze(-1)
            ),
            "features": hidden,
        }

    def config_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
        }
