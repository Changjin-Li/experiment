"""Action-conditioned future predictor for interventional memory training.

The head predicts future registers and planning tokens from the current scene,
retrieved episodic memory tokens and an explicit action hypothesis token. It
supports a no-memory path as the scene+action baseline, enabling the memory
branch to be trained against action-conditioned conditional redundancy.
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


class ActionInterventionHead(nn.Module):
    """Predict future world state given scene, memory and an action hypothesis."""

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
        action_flat = self.action_horizon * self.action_dim
        self.action_input = nn.Sequential(
            nn.LayerNorm(action_flat),
            nn.Linear(action_flat, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.action_type = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.memory_type = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.register_queries = nn.Parameter(
            torch.randn(1, self.register_tokens, self.d_model) * 0.02
        )
        self.query_type = nn.Parameter(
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
        self.planning_queries = nn.Parameter(
            torch.randn(1, self.planning_tokens, self.d_model) * 0.02
        )
        self.planning_type = nn.Parameter(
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
        self.agent_queries = nn.Parameter(
            torch.randn(
                1, self.agent_steps * self.agent_slots, self.d_model
            )
            * 0.02
        )
        self.agent_type = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.agent_block = ConditionBlock(
            self.d_model,
            int(heads),
            ffn_dim=2 * self.d_model,
            dropout=float(dropout),
        )
        self.agent_norm = nn.LayerNorm(self.d_model)
        self.agent_head = nn.Linear(self.d_model, self.agent_feat)

    def normalize_agents(self, agents: torch.Tensor) -> torch.Tensor:
        return (
            agents.float() - self.target_mean.float()
        ) / self.target_std.float()

    def forward(
        self,
        *,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
        action_tokens: torch.Tensor,
        memory_tokens: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = int(scene_tokens.shape[0])
        device = scene_tokens.device
        scene = (
            self.scene_projection(scene_tokens.float()) + self.scene_type
        )
        action_token = (
            self.action_input(
                action_tokens.float().reshape(
                    batch, self.action_horizon * self.action_dim
                )
            ).unsqueeze(1)
            + self.action_type
        )
        context_parts = [scene, action_token]
        mask_parts = [
            scene_mask.bool(),
            torch.ones((batch, 1), device=device, dtype=torch.bool),
        ]
        if memory_tokens is not None:
            context_parts.append(
                memory_tokens.float() + self.memory_type
            )
            if memory_mask is None:
                mask_parts.append(
                    torch.ones(
                        memory_tokens.shape[:2],
                        device=device,
                        dtype=torch.bool,
                    )
                )
            else:
                mask_parts.append(memory_mask.bool())
        context = torch.cat(context_parts, dim=1)
        context_mask = torch.cat(mask_parts, dim=1)
        registers = (
            self.register_queries.expand(batch, -1, -1)
            + self.query_type
        )
        self_mask = torch.ones(
            registers.shape[:2], device=device, dtype=torch.bool
        )
        for block in self.query_blocks:
            registers = block(
                registers,
                memory_tokens=context,
                memory_mask=context_mask,
                self_mask=self_mask,
            )
        predicted_registers = self.register_head(
            self.register_norm(registers)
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
        planning = (
            self.planning_queries.expand(batch, -1, -1)
            + self.planning_type
        )
        planning_self_mask = torch.ones(
            planning.shape[:2], device=device, dtype=torch.bool
        )
        for block in self.planning_blocks:
            planning = block(
                planning,
                memory_tokens=planning_condition,
                memory_mask=planning_mask,
                self_mask=planning_self_mask,
            )
        planning = self.planning_norm(planning)
        predicted_action = self.planning_action_head(planning)
        agents = (
            self.agent_queries.expand(batch, -1, -1) + self.agent_type
        )
        agent_self_mask = torch.ones(
            agents.shape[:2], device=device, dtype=torch.bool
        )
        agents = self.agent_block(
            agents,
            memory_tokens=planning_condition,
            memory_mask=planning_mask,
            self_mask=agent_self_mask,
        )
        predicted_agents = self.agent_head(
            self.agent_norm(agents)
        ).reshape(
            batch,
            self.agent_steps,
            self.agent_slots,
            self.agent_feat,
        )
        return {
            "predicted_registers": predicted_registers,
            "planning_tokens": planning,
            "predicted_action": predicted_action,
            "predicted_agents": predicted_agents,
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
        denominator = mask.sum().clamp_min(1.0) * float(
            self.agent_feat
        )
        return error.sum() / denominator

    def outcome_loss(
        self,
        outputs: dict[str, torch.Tensor],
        target_registers: torch.Tensor,
        *,
        action_target: torch.Tensor | None = None,
        action_weight: float = 0.0,
        target_agents: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        agent_weight: float = 0.0,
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
        total = register_mse + (1.0 - cosine)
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
        agent_loss = None
        if (
            target_agents is not None
            and target_mask is not None
            and "predicted_agents" in outputs
        ):
            agent_loss = self.trajectory_loss(
                outputs["predicted_agents"],
                target_agents,
                target_mask,
                per_sample=per_sample,
            )
            total = total + float(agent_weight) * agent_loss
        metrics = {
            "register_mse": register_mse.detach(),
            "register_cos": cosine.detach(),
            "total": total.detach(),
        }
        if action_mse is not None:
            metrics["action_mse"] = action_mse.detach()
        if agent_loss is not None:
            metrics["agent_nrmse"] = agent_loss.detach().sqrt()
            metrics["agent_loss"] = agent_loss.detach()
        return total, metrics
