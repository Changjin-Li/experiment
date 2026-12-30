"""Memory-conditioned residual refiner for planner action trajectories."""

from __future__ import annotations

import torch
import torch.nn as nn
from memwam.model.blocks import ConditionBlock


class ActionResidualRefiner(nn.Module):
    """Refine a planner action trajectory with retrieved memory hypotheses."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        action_horizon: int = 8,
        action_dim: int = 3,
        blocks: int = 2,
        memory_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        memory_dim = int(memory_dim) if memory_dim else self.d_model
        self.memory_projection = (
            nn.Linear(memory_dim, self.d_model)
            if memory_dim != self.d_model
            else nn.Identity()
        )
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(self.action_dim),
            nn.Linear(self.action_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.position = nn.Parameter(
            torch.randn(1, self.action_horizon, self.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    heads,
                    ffn_dim=2 * self.d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(blocks), 1))
            ]
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.action_dim),
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(
        self,
        base_action: torch.Tensor,
        memory_tokens: torch.Tensor | None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = (
            self.action_encoder(base_action.float())
            + self.position[:, : base_action.shape[1]]
        )
        if memory_tokens is not None:
            memory_tokens = self.memory_projection(
                memory_tokens.float()
            )
            for block in self.blocks:
                tokens = block(
                    tokens,
                    memory_tokens=memory_tokens,
                    memory_mask=memory_mask,
                )
        else:
            for block in self.blocks:
                tokens = block(tokens)
        return self.decoder(tokens)
