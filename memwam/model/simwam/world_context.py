"""Slot-aligned episodic world model and action-context bridge.

Retrieved episodic memories are kept as separate hypothesis token groups
(future registers, future agent trajectories and retrieval key token); current
agent tokens align to each memory's future agent tokens via slot matching
attention. World queries attend jointly to scene and memory tokens, predict
future world registers and future agent trajectories, and decode a
memory-only readout used by an auxiliary consistency loss. No memory values
are averaged across items anywhere.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...voi.value_gate import ValueOfInformationGate
from ..blocks import ConditionBlock, MultiHeadAttention
from ..memory.episodic_memory import AGENT_TARGET_MEAN, AGENT_TARGET_STD
from .action_condition import SimWAMActionCondition


class DualAttentionBlock(nn.Module):
    """Query self-attention with separate scene and memory cross-attention."""

    def __init__(
        self,
        d_model: int,
        heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm_scene = nn.LayerNorm(d_model)
        self.scene_attn = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm_memory = nn.LayerNorm(d_model)
        self.memory_attn = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
        memory_tokens: torch.Tensor,
    ) -> torch.Tensor:
        tokens = tokens + self.dropout(
            self.self_attn(self.norm_self(tokens))
        )
        tokens = tokens + self.dropout(
            self.scene_attn(
                self.norm_scene(tokens),
                scene_tokens,
                key_mask=scene_mask,
            )
        )
        tokens = tokens + self.dropout(
            self.memory_attn(
                self.norm_memory(tokens),
                memory_tokens,
            )
        )
        tokens = tokens + self.dropout(self.ffn(self.norm_ffn(tokens)))
        return tokens


class WorldImagination(nn.Module):
    """Episodic register world model with slot-aligned memory hypotheses."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        key_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        blocks: int = 2,
        register_tokens: int = 16,
        static_tokens: int = 8,
        planning_tokens: int = 8,
        action_horizon: int = 8,
        action_dim: int = 3,
        memory_top_m: int = 4,
        fallback_tokens: int = 4,
        group_blocks: int = 1,
        decode_blocks: int = 1,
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
        self.key_dim = int(key_dim)
        self.register_tokens = int(register_tokens)
        self.static_tokens = int(static_tokens)
        self.planning_tokens = int(planning_tokens)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.memory_top_m = int(memory_top_m)
        self.fallback_tokens = int(fallback_tokens)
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
        self.current_agent_input = nn.Sequential(
            nn.LayerNorm(int(current_agent_dim)),
            nn.Linear(int(current_agent_dim), self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.current_agent_position = nn.Parameter(
            torch.randn(1, self.current_agent_slots, self.d_model) * 0.02
        )
        self.memory_register_projection = nn.Linear(
            self.d_model, self.d_model
        )
        self.memory_static_projection = nn.Linear(
            self.d_model, self.d_model
        )
        self.scene_alignment_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        memory_agent_dim = self.agent_steps * self.agent_feat + self.agent_steps
        self.memory_agent_input = nn.Sequential(
            nn.LayerNorm(memory_agent_dim),
            nn.Linear(memory_agent_dim, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.memory_agent_position = nn.Parameter(
            torch.randn(1, self.agent_slots, self.d_model) * 0.02
        )
        self.memory_key_projection = nn.Linear(self.key_dim, self.d_model)
        action_flat = self.action_horizon * self.action_dim
        self.memory_action_input = nn.Sequential(
            nn.LayerNorm(action_flat),
            nn.Linear(action_flat, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.type_embedding = nn.Parameter(
            torch.randn(10, self.d_model) * 0.02
        )
        self.rank_embedding = nn.Parameter(
            torch.randn(self.memory_top_m, self.d_model) * 0.02
        )
        self.fallback_registers = nn.Parameter(
            torch.randn(1, self.fallback_tokens, self.d_model) * 0.02
        )
        self.fallback_agents = nn.Parameter(
            torch.randn(1, self.agent_slots, self.d_model) * 0.02
        )
        self.group_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
                for _ in range(max(int(group_blocks), 1))
            ]
        )
        self.slot_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.aligned_type = nn.Parameter(
            torch.randn(1, 1, 1, self.d_model) * 0.02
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
                DualAttentionBlock(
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
        self.memory_decode_queries = nn.Parameter(
            torch.randn(1, self.register_tokens, self.d_model) * 0.02
        )
        self.memory_decode_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
                for _ in range(max(int(decode_blocks), 1))
            ]
        )
        self.memory_decode_norm = nn.LayerNorm(self.d_model)
        self.memory_decode_head = nn.Linear(self.d_model, self.d_model)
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
        action_flat = self.action_horizon * self.action_dim
        self.action_consistency_input = nn.Sequential(
            nn.LayerNorm(action_flat),
            nn.Linear(action_flat, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.action_consistency_queries = nn.Parameter(
            torch.randn(1, self.register_tokens, self.d_model) * 0.02
        )
        self.action_consistency_block = ConditionBlock(
            self.d_model,
            int(heads),
            ffn_dim=2 * self.d_model,
            dropout=float(dropout),
        )
        self.action_consistency_norm = nn.LayerNorm(self.d_model)
        self.action_consistency_head = nn.Linear(
            self.d_model, self.d_model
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

    def _encode_memory(
        self,
        memory: dict[str, torch.Tensor] | None,
        current_agent_tokens: torch.Tensor,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch = current_agent_tokens.shape[0]
        device = current_agent_tokens.device
        token_parts = []
        if memory is not None:
            registers = memory["registers"].float()
            agents = memory["agents"].float()
            future_mask = memory["future_mask"].bool()
            keys = memory["keys"].float()
            count = int(agents.shape[1])
            if count > self.memory_top_m:
                raise ValueError(
                    f"retrieved {count} items exceeds "
                    f"memory_top_m={self.memory_top_m}"
                )
            if "static_tokens" in memory:
                static = memory["static_tokens"].float()
            else:
                static = registers.new_zeros(
                    batch,
                    count,
                    self.static_tokens,
                    self.d_model,
                )
            register_tokens = (
                self.memory_register_projection(registers)
                + self.type_embedding[2]
            ).reshape(
                batch * count, self.register_tokens, self.d_model
            )
            static_tokens = (
                self.memory_static_projection(static)
                + self.type_embedding[6]
            ).reshape(
                batch * count, self.static_tokens, self.d_model
            )
            per_agent = agents.permute(0, 1, 3, 2, 4).reshape(
                batch * count,
                self.agent_slots,
                self.agent_steps * self.agent_feat,
            )
            mask_bits = (
                future_mask.float()
                .permute(0, 1, 3, 2)
                .reshape(batch * count, self.agent_slots, self.agent_steps)
            )
            agent_tokens = (
                self.memory_agent_input(
                    torch.cat([per_agent, mask_bits], dim=-1)
                )
                + self.memory_agent_position
                + self.type_embedding[3]
            )
            key_tokens = (
                self.memory_key_projection(keys).reshape(
                    batch * count, 1, self.d_model
                )
                + self.type_embedding[4]
            )
            if "actions" in memory:
                actions = memory["actions"].float()
            else:
                actions = torch.zeros(
                    batch,
                    count,
                    self.action_horizon,
                    self.action_dim,
                    device=device,
                )
            action_tokens = (
                self.memory_action_input(
                    actions.reshape(
                        batch * count,
                        self.action_horizon * self.action_dim,
                    )
                ).unsqueeze(1)
                + self.type_embedding[8]
            )
            group_tokens = torch.cat(
                [
                    register_tokens,
                    static_tokens,
                    agent_tokens,
                    key_tokens,
                    action_tokens,
                ],
                dim=1,
            )
            rank = (
                self.rank_embedding[:count]
                .view(1, count, 1, self.d_model)
                .expand(batch, count, 1, self.d_model)
                .reshape(batch * count, 1, self.d_model)
            )
            group_tokens = group_tokens + rank
            group_mask = torch.ones(
                group_tokens.shape[:2], device=device, dtype=torch.bool
            )
            for block in self.group_blocks:
                group_tokens = block(group_tokens, self_mask=group_mask)
            split_a = self.register_tokens
            split_b = split_a + self.static_tokens
            split_c = split_b + self.agent_slots
            split_d = split_c + 1
            encoded_registers = group_tokens[:, :split_a, :]
            encoded_static = group_tokens[:, split_a:split_b, :]
            encoded_agents = group_tokens[:, split_b:split_c, :]
            encoded_key = group_tokens[:, split_c:split_d, :]
            encoded_action = group_tokens[:, split_d : split_d + 1, :]
            video_tokens = torch.cat(
                [encoded_registers, encoded_static], dim=1
            )
            scene_expanded = (
                scene_tokens.unsqueeze(1)
                .expand(batch, count, -1, -1)
                .reshape(
                    batch * count,
                    scene_tokens.shape[1],
                    self.d_model,
                )
            )
            mask_expanded = (
                scene_mask.bool()
                .unsqueeze(1)
                .expand(batch, count, -1)
                .reshape(batch * count, scene_mask.shape[1])
            )
            aligned_video = self.scene_alignment_attention(
                video_tokens,
                scene_expanded,
                key_mask=mask_expanded,
            )
            aligned_video = (
                video_tokens
                + aligned_video
                + self.type_embedding[7]
            )
            current_expanded = (
                current_agent_tokens.unsqueeze(1)
                .expand(batch, count, -1, -1)
                .reshape(
                    batch * count,
                    self.current_agent_slots,
                    self.d_model,
                )
            )
            aligned = self.slot_attention(
                current_expanded, encoded_agents
            )
            aligned = (
                aligned.reshape(
                    batch,
                    count,
                    self.current_agent_slots,
                    self.d_model,
                )
                + self.aligned_type
                + self.rank_embedding[:count].view(
                    1, count, 1, self.d_model
                )
            )
            aligned_video_count = self.register_tokens + self.static_tokens
            per_item = torch.cat(
                [
                    aligned_video.reshape(
                        batch,
                        count,
                        aligned_video_count,
                        self.d_model,
                    ),
                    encoded_agents.reshape(
                        batch, count, self.agent_slots, self.d_model
                    ),
                    encoded_key.reshape(batch, count, 1, self.d_model),
                    encoded_action.reshape(batch, count, 1, self.d_model),
                    aligned,
                ],
                dim=2,
            )
            token_parts.append(
                per_item.reshape(
                    batch, count * per_item.shape[2], self.d_model
                )
            )
        fallback = (
            torch.cat(
                [
                    self.fallback_registers.expand(batch, -1, -1),
                    self.fallback_agents.expand(batch, -1, -1),
                ],
                dim=1,
            )
            + self.type_embedding[5]
        )
        token_parts.append(fallback)
        return torch.cat(token_parts, dim=1)

    def decode_memory(self, memory_tokens: torch.Tensor) -> torch.Tensor:
        batch = memory_tokens.shape[0]
        tokens = self.memory_decode_queries.expand(batch, -1, -1)
        mask = torch.ones(
            tokens.shape[:2],
            device=tokens.device,
            dtype=torch.bool,
        )
        for block in self.memory_decode_blocks:
            tokens = block(
                tokens,
                memory_tokens=memory_tokens,
                self_mask=mask,
            )
        return self.memory_decode_head(
            self.memory_decode_norm(tokens)
        )

    def forward(
        self,
        *,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
        current_agents: torch.Tensor,
        current_agent_mask: torch.Tensor,
        memory: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = scene_tokens.shape[0]
        device = scene_tokens.device
        scene = (
            self.scene_projection(scene_tokens.float())
            + self.type_embedding[0]
        )
        current_tokens = (
            self.current_agent_input(current_agents.float())
            + self.current_agent_position
            + self.type_embedding[1]
        ) * current_agent_mask.bool().unsqueeze(-1).float()
        memory_tokens = self._encode_memory(
            memory, current_tokens, scene, scene_mask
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
        for block in self.query_blocks:
            queries = block(
                queries,
                scene_tokens=scene,
                scene_mask=scene_mask.bool(),
                memory_tokens=memory_tokens,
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
        memory_readout = self.decode_memory(memory_tokens)
        planning_condition = torch.cat(
            [predicted_registers, memory_tokens], dim=1
        )
        planning_tokens = (
            self.planning_queries.expand(batch, -1, -1)
            + self.planning_type_embedding
        )
        planning_mask = torch.ones(
            planning_tokens.shape[:2],
            device=device,
            dtype=torch.bool,
        )
        for block in self.planning_blocks:
            planning_tokens = block(
                planning_tokens,
                memory_tokens=planning_condition,
                self_mask=planning_mask,
            )
        planning_tokens = self.planning_norm(planning_tokens)
        predicted_action = self.planning_action_head(planning_tokens)
        return {
            "predicted_registers": predicted_registers,
            "predicted_agents": predicted_agents,
            "memory_registers": memory_readout,
            "memory_tokens": memory_tokens,
            "planning_tokens": planning_tokens,
            "predicted_action": predicted_action,
        }

    def action_conditioned_registers(
        self,
        action_estimate: torch.Tensor,
        memory_tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch = int(action_estimate.shape[0])
        device = action_estimate.device
        action_features = self.action_consistency_input(
            action_estimate.float().reshape(batch, -1)
        ).unsqueeze(1)
        condition = torch.cat([memory_tokens, action_features], dim=1)
        queries = self.action_consistency_queries.expand(batch, -1, -1)
        mask = torch.ones(
            queries.shape[:2], device=device, dtype=torch.bool
        )
        queries = self.action_consistency_block(
            queries,
            memory_tokens=condition,
            self_mask=mask,
        )
        return self.action_consistency_head(
            self.action_consistency_norm(queries)
        )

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

    def world_loss(
        self,
        outputs: dict[str, torch.Tensor],
        target_registers: torch.Tensor,
        target_agents: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        per_sample: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        predicted = outputs["predicted_registers"].float()
        target = target_registers.float()
        if per_sample:
            register_mse = (predicted - target).pow(2).mean(
                dim=(1, 2)
            )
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
        if per_sample:
            memory_loss = (
                outputs["memory_registers"].float() - target
            ).pow(2).mean(dim=(1, 2))
        else:
            memory_loss = F.mse_loss(
                outputs["memory_registers"].float(), target
            )
        total = register_mse + (1.0 - cosine) + agent_loss
        return total, {
            "register_mse": register_mse.detach(),
            "register_cos": cosine.detach(),
            "agent_nrmse": agent_loss.detach().sqrt(),
            "agent_loss": agent_loss.detach(),
            "memory_mse": memory_loss.detach(),
        }


class WorldContextBridge(nn.Module):
    """Map predicted world registers into action-expert context tokens.

    A scene- and memory-reliability-conditioned gate scales the injected
    context tokens so that unreliable retrieved memories can be suppressed.
    The gate consumes the scene summary, a learned attention readout of the
    predicted registers, retrieval similarities and world-memory agreement.
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        blocks: int = 1,
        context_dim: int = 4096,
        hidden_dim: int = 512,
        initial_scale: float = 1.0,
        memory_top_m: int = 4,
        gate_hidden: int = 256,
        gate_init_bias: float = 1.0,
        use_value_gate: bool = False,
        voi_temperature: float = 0.05,
        value_gate_init_bias: float = 2.0,
        value_gate_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.memory_top_m = int(memory_top_m)
        self.use_value_gate = bool(use_value_gate)
        self.voi_temperature = float(voi_temperature)
        self.type_embedding = nn.Parameter(
            torch.randn(3, self.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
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
        self.norm = nn.LayerNorm(self.d_model)
        self.project = nn.Sequential(
            nn.Linear(self.d_model, int(hidden_dim)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(hidden_dim), int(context_dim)),
        )
        self.log_scale = nn.Parameter(
            torch.tensor(
                math.log(max(float(initial_scale), 1e-6)),
                dtype=torch.float32,
            )
        )
        self.gate_register_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.gate_register_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        gate_input_dim = 2 * self.d_model + self.memory_top_m + 1
        self.gate_head = nn.Sequential(
            nn.LayerNorm(gate_input_dim),
            nn.Linear(gate_input_dim, int(gate_hidden)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(gate_hidden), 1),
        )
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(
            self.gate_head[-1].bias, float(gate_init_bias)
        )
        if self.use_value_gate:
            with torch.random.fork_rng(devices=[]):
                self.value_gate = ValueOfInformationGate(
                    d_model=self.d_model,
                    heads=int(heads),
                    hidden=int(gate_hidden),
                    memory_top_m=self.memory_top_m,
                    temperature=self.voi_temperature,
                    init_bias=float(value_gate_init_bias),
                    dropout=float(value_gate_dropout),
                )

    def forward(
        self,
        *,
        world_registers: torch.Tensor,
        scene_summary: torch.Tensor,
        planning_tokens: torch.Tensor | None = None,
        scene_registers: torch.Tensor | None = None,
        retrieval_similarity: torch.Tensor | None = None,
        memory_agreement: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = int(world_registers.shape[0])
        device = world_registers.device
        registers = world_registers.float() + self.type_embedding[0]
        summary = scene_summary.float().unsqueeze(1) + self.type_embedding[1]
        token_parts = [registers]
        gate_tokens = [world_registers.float()]
        if planning_tokens is not None:
            planning = planning_tokens.float() + self.type_embedding[2]
            token_parts.append(planning)
            gate_tokens.append(planning_tokens.float())
        token_parts.append(summary)
        tokens = torch.cat(token_parts, dim=1)
        mask = torch.ones(
            tokens.shape[:2], device=device, dtype=torch.bool
        )
        for block in self.blocks:
            tokens = block(tokens, self_mask=mask)
        projected = self.project(self.norm(tokens))
        scale = torch.exp(self.log_scale.float()).clamp(0.05, 5.0)
        ungated_context_tokens = F.normalize(projected, dim=-1) * scale
        context_tokens = ungated_context_tokens
        query = self.gate_register_query.expand(batch, -1, -1)
        register_readout = self.gate_register_attention(
            query, torch.cat(gate_tokens, dim=1)
        ).squeeze(1)
        if retrieval_similarity is None:
            similarity = torch.zeros(
                (batch, self.memory_top_m), device=device
            )
        else:
            similarity = retrieval_similarity.float()
            if similarity.ndim == 1:
                similarity = similarity.unsqueeze(-1)
            if similarity.shape[1] < self.memory_top_m:
                similarity = F.pad(
                    similarity,
                    (0, self.memory_top_m - similarity.shape[1]),
                )
            elif similarity.shape[1] > self.memory_top_m:
                similarity = similarity[:, : self.memory_top_m]
        if memory_agreement is None:
            agreement = torch.zeros((batch, 1), device=device)
        else:
            agreement = memory_agreement.float().reshape(batch, -1)[
                :, :1
            ]
        reliability_logits = self.gate_head(
            torch.cat(
                [
                    scene_summary.float(),
                    register_readout,
                    similarity,
                    agreement,
                ],
                dim=-1,
            )
        )
        reliability_gate = torch.sigmoid(reliability_logits)
        if self.use_value_gate:
            gate_out = self.value_gate(
                scene_summary=scene_summary.float(),
                world_registers=world_registers.float(),
                planning_tokens=planning_tokens,
                scene_registers=scene_registers,
                retrieval_similarity=retrieval_similarity,
                memory_agreement=memory_agreement,
            )
            value_gate = gate_out["gate"]
            gate = reliability_gate * value_gate
            gate_logits = gate_out["value_logit"]
        else:
            value_gate = torch.ones_like(reliability_gate)
            gate = reliability_gate
            gate_logits = reliability_logits
        context_tokens = context_tokens * gate.unsqueeze(-1)
        return {
            "context_tokens": context_tokens,
            "ungated_context_tokens": ungated_context_tokens,
            "context_mask": mask,
            "context_scale": scale,
            "gate": gate,
            "reliability_gate": reliability_gate,
            "value_gate": value_gate,
            "value_logit": gate_logits,
        }


def attach_context_tokens(
    condition: SimWAMActionCondition,
    context_tokens: torch.Tensor,
    context_mask: torch.Tensor | None = None,
    *,
    context_gate: torch.Tensor | None = None,
) -> SimWAMActionCondition:
    """Append learned conditioning tokens to the action-expert context.

    When ``context_gate`` is provided it is applied as an additive
    attention-logit bias on the appended tokens (``log(gate)``), so a closed
    gate removes their softmax probability mass instead of only shrinking
    their values while still occupying attention slots.
    """
    tokens = context_tokens.to(
        device=condition.context.device, dtype=condition.context.dtype
    )
    batch = int(tokens.shape[0])
    base_context = condition.context
    base_mask = condition.context_mask
    base_bias = condition.context_logit_bias
    if base_context.shape[0] == 1 and batch > 1:
        base_context = base_context.expand(batch, -1, -1)
        base_mask = base_mask.expand(batch, -1)
        if base_bias is not None and base_bias.shape[0] == 1:
            base_bias = base_bias.expand(batch, -1)
    if context_mask is None:
        extra_mask = torch.ones(
            tokens.shape[:2],
            device=base_context.device,
            dtype=torch.bool,
        )
    else:
        extra_mask = context_mask.to(
            device=base_context.device, dtype=torch.bool
        )
        if extra_mask.shape[0] == 1 and batch > 1:
            extra_mask = extra_mask.expand(batch, -1)
    bias = None
    if base_bias is not None:
        bias = base_bias.to(
            device=base_context.device, dtype=torch.float32
        )
    if context_gate is not None:
        gate = context_gate.to(
            device=base_context.device, dtype=torch.float32
        )
        if gate.ndim == 1:
            gate = gate.unsqueeze(-1)
        if gate.shape[0] == 1 and batch > 1:
            gate = gate.expand(batch, -1)
        if gate.numel() != batch:
            raise ValueError(
                f"context_gate must be scalar per sample, got shape {tuple(gate.shape)}"
            )
        gate = gate.reshape(batch, 1).clamp_min(1e-6)
        token_bias = gate.log().expand(batch, tokens.shape[1])
        if bias is None:
            bias = torch.zeros(
                (batch, base_context.shape[1]),
                device=base_context.device,
                dtype=torch.float32,
            )
        bias = torch.cat([bias, token_bias], dim=1)
    elif bias is not None:
        bias = torch.cat(
            [
                bias,
                torch.zeros(
                    (batch, tokens.shape[1]),
                    device=base_context.device,
                    dtype=torch.float32,
                ),
            ],
            dim=1,
        )
    return SimWAMActionCondition(
        context=torch.cat([base_context, tokens], dim=1),
        context_mask=torch.cat([base_mask, extra_mask], dim=1),
        video_kv_cache=condition.video_kv_cache,
        attention_mask=condition.attention_mask,
        video_seq_len=condition.video_seq_len,
        action_seq_len=condition.action_seq_len,
        fuse_flag=condition.fuse_flag,
        video_tokens=condition.video_tokens,
        context_logit_bias=bias,
    )
