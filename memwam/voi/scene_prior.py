"""Scene-only future predictor used for conditional redundancy analysis.

The predictor receives only the current scene tokens and current dynamic-agent
features (no episodic memory) and predicts future registers, future agent
trajectories and action. It provides the conditional baseline against which
memory-conditioned world predictions are measured.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.blocks import ConditionBlock
from ..model.memory.episodic_memory import (
    AGENT_TARGET_MEAN,
    AGENT_TARGET_STD,
)


class ScenePriorPredictor(nn.Module):
    """Predict future world state and action from the current scene alone."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        blocks: int = 2,
        register_tokens: int = 16,
        planning_tokens: int = 8,
        action_horizon: int = 8,
        action_dim: int = 3,
        current_agent_dim: int = 11,
        current_agent_slots: int = 8,
        agent_steps: int = 8,
        agent_slots: int = 4,
        agent_feat: int = 6,
        agent_target_mean: list[float] | tuple[float, ...] | None = None,
        agent_target_std: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.register_tokens = int(register_tokens)
        self.planning_tokens = int(planning_tokens)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.current_agent_slots = int(current_agent_slots)
        self.agent_steps = int(agent_steps)
        self.agent_slots = int(agent_slots)
        self.agent_feat = int(agent_feat)
        mean = (
            AGENT_TARGET_MEAN
            if agent_target_mean is None
            else agent_target_mean
        )
        std = (
            AGENT_TARGET_STD
            if agent_target_std is None
            else agent_target_std
        )
        self.register_buffer(
            "target_mean", torch.tensor(mean, dtype=torch.float32)
        )
        self.register_buffer(
            "target_std",
            torch.tensor(std, dtype=torch.float32).clamp_min(1e-3),
        )
        self.scene_projection = nn.Linear(self.d_model, self.d_model)
        self.scene_type = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.current_agent_input = nn.Sequential(
            nn.LayerNorm(int(current_agent_dim)),
            nn.Linear(int(current_agent_dim), self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.current_agent_position = nn.Parameter(
            torch.randn(1, self.current_agent_slots, self.d_model) * 0.02
        )
        self.current_agent_type = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.register_queries = nn.Parameter(
            torch.randn(1, self.register_tokens, self.d_model) * 0.02
        )
        self.time_query_embedding = nn.Parameter(
            torch.randn(1, self.agent_steps, self.d_model) * 0.02
        )
        self.slot_query_embedding = nn.Parameter(
            torch.randn(1, self.agent_slots, self.d_model) * 0.02
        )
        self.query_type_embedding = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.query_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
                for _ in range(max(int(blocks), 1))
            ]
        )
        self.register_norm = nn.LayerNorm(self.d_model)
        self.register_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.agent_norm = nn.LayerNorm(self.d_model)
        self.agent_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.agent_feat),
        )
        self.planning_queries = nn.Parameter(
            torch.randn(1, self.planning_tokens, self.d_model) * 0.02
        )
        self.planning_type_embedding = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.planning_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
            ]
        )
        self.planning_norm = nn.LayerNorm(self.d_model)
        self.planning_action_head = nn.Linear(
            self.d_model, self.action_dim
        )

    def normalize_agents(self, agents: torch.Tensor) -> torch.Tensor:
        return (
            agents.float() - self.target_mean.float()
        ) / self.target_std.float()

    def denormalize_agents(self, normalized: torch.Tensor) -> torch.Tensor:
        return (
            normalized.float() * self.target_std.float()
            + self.target_mean.float()
        )

    def forward(
        self,
        *,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
        current_agents: torch.Tensor,
        current_agent_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = int(scene_tokens.shape[0])
        device = scene_tokens.device
        scene = (
            self.scene_projection(scene_tokens.float()) + self.scene_type
        )
        current_tokens = (
            self.current_agent_input(current_agents.float())
            + self.current_agent_position
            + self.current_agent_type
        ) * current_agent_mask.bool().unsqueeze(-1).float()
        context = torch.cat([scene, current_tokens], dim=1)
        context_mask = torch.cat(
            [scene_mask.bool(), current_agent_mask.bool()], dim=1
        )
        register_queries = self.register_queries.expand(batch, -1, -1)
        agent_queries = (
            self.time_query_embedding[:, :, None, :]
            + self.slot_query_embedding[:, None, :, :]
        ).reshape(
            1, self.agent_steps * self.agent_slots, self.d_model
        )
        queries = (
            torch.cat(
                [
                    register_queries,
                    agent_queries.expand(batch, -1, -1),
                ],
                dim=1,
            )
            + self.query_type_embedding
        )
        query_mask = torch.ones(
            queries.shape[:2], device=device, dtype=torch.bool
        )
        for block in self.query_blocks:
            queries = block(
                queries,
                memory_tokens=context,
                memory_mask=context_mask,
                self_mask=query_mask,
            )
        register_hidden = queries[:, : self.register_tokens]
        agent_hidden = queries[:, self.register_tokens :]
        predicted_registers = self.register_head(
            self.register_norm(register_hidden)
        )
        predicted_agents = self.agent_head(
            self.agent_norm(agent_hidden)
        ).reshape(
            batch,
            self.agent_steps,
            self.agent_slots,
            self.agent_feat,
        )
        planning_condition = torch.cat(
            [predicted_registers, context], dim=1
        )
        planning_mask = torch.cat(
            [
                torch.ones(
                    (batch, self.register_tokens),
                    device=device,
                    dtype=torch.bool,
                ),
                context_mask,
            ],
            dim=1,
        )
        planning_tokens = (
            self.planning_queries.expand(batch, -1, -1)
            + self.planning_type_embedding
        )
        planning_self_mask = torch.ones(
            planning_tokens.shape[:2], device=device, dtype=torch.bool
        )
        for block in self.planning_blocks:
            planning_tokens = block(
                planning_tokens,
                memory_tokens=planning_condition,
                memory_mask=planning_mask,
                self_mask=planning_self_mask,
            )
        planning_tokens = self.planning_norm(planning_tokens)
        predicted_action = self.planning_action_head(planning_tokens)
        return {
            "predicted_registers": predicted_registers,
            "predicted_agents": predicted_agents,
            "planning_tokens": planning_tokens,
            "predicted_action": predicted_action,
        }

    def trajectory_loss(
        self,
        prediction: torch.Tensor,
        target_agents: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        per_sample: bool = False,
    ) -> torch.Tensor:
        normalized_target = self.normalize_agents(target_agents)
        mask = target_mask.bool().unsqueeze(-1).float()
        error = (
            prediction.float() - normalized_target
        ).pow(2) * mask
        if per_sample:
            denominator = mask.sum(dim=(1, 2, 3)).clamp_min(1.0) * float(
                self.agent_feat
            )
            return error.sum(dim=(1, 2, 3)) / denominator
        denominator = mask.sum().clamp_min(1.0) * float(self.agent_feat)
        return error.sum() / denominator

    def world_loss(
        self,
        outputs: dict[str, torch.Tensor],
        target_registers: torch.Tensor,
        target_agents: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        action_target: torch.Tensor | None = None,
        action_weight: float = 0.0,
        per_sample: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        predicted = outputs["predicted_registers"].float()
        target = target_registers.float()
        if per_sample:
            register_mse = (predicted - target).pow(2).mean(dim=(1, 2))
            cosine = F.cosine_similarity(
                predicted, target, dim=-1
            ).mean(dim=1)
        else:
            register_mse = F.mse_loss(predicted, target)
            cosine = F.cosine_similarity(
                predicted, target, dim=-1
            ).mean()
        agent_loss = self.trajectory_loss(
            outputs["predicted_agents"],
            target_agents,
            target_mask,
            per_sample=per_sample,
        )
        total = register_mse + (1.0 - cosine) + agent_loss
        action_mse = None
        if action_target is not None:
            predicted_action = outputs["predicted_action"].float()
            if per_sample:
                action_mse = (
                    predicted_action - action_target.float()
                ).pow(2).mean(dim=(1, 2))
            else:
                action_mse = F.mse_loss(
                    predicted_action, action_target.float()
                )
            total = total + float(action_weight) * action_mse
        metrics = {
            "register_mse": register_mse.detach(),
            "register_cos": cosine.detach(),
            "agent_loss": agent_loss.detach(),
            "agent_nrmse": agent_loss.detach().sqrt(),
            "total": total.detach(),
        }
        if action_mse is not None:
            metrics["action_mse"] = action_mse.detach()
        return total, metrics
