"""Non-parametric episodic memory encoders for MemWAM.

Two frozen encoders define the memory space:
- ``FutureRegisterEncoder`` maps ground-truth future video latents and tracked
  agent trajectories into a sparse set of future register tokens.
- ``EpisodeEncoder`` encodes the current scene into scene tokens, a retrieval
  key and an attention-pooled summary. It is pretrained with planning-relevant
  objectives (future-register prediction, action prediction and a retrieval
  contrastive loss against future-register embeddings) so that retrieval is
  task relevant rather than task agnostic.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention

AGENT_TARGET_MEAN = (
    16.3352,
    -0.6877,
    1.1652,
    0.0379,
    1.2677,
    0.0889,
)
AGENT_TARGET_STD = (
    15.8011,
    9.4946,
    3.8552,
    0.8278,
    1.1734,
    1.5642,
)


class FutureRegisterEncoder(nn.Module):
    """Encode future observations into sparse future register tokens."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        blocks: int = 2,
        register_tokens: int = 16,
        static_tokens: int = 8,
        latent_channels: int = 48,
        latent_frames: int = 2,
        latent_height: int = 24,
        latent_width: int = 42,
        patch_h: int = 4,
        patch_w: int = 7,
        agent_steps: int = 8,
        agent_slots: int = 4,
        agent_feat: int = 6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.register_tokens = int(register_tokens)
        self.static_tokens = int(static_tokens)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.agent_steps = int(agent_steps)
        self.agent_slots = int(agent_slots)
        self.agent_feat = int(agent_feat)
        if latent_height % patch_h or latent_width % patch_w:
            raise ValueError("latent size must be divisible by patch size")
        self.grid_t = self.latent_frames
        self.grid_h = latent_height // patch_h
        self.grid_w = latent_width // patch_w
        self.num_patches = self.grid_t * self.grid_h * self.grid_w
        self.patch_dim = self.latent_channels * patch_h * patch_w
        self.register_queries = nn.Parameter(
            torch.randn(1, self.register_tokens, self.d_model) * 0.02
        )
        self.patch_linear = nn.Sequential(
            nn.LayerNorm(self.patch_dim),
            nn.Linear(self.patch_dim, self.d_model),
            nn.GELU(),
        )
        self.patch_position = nn.Parameter(
            torch.randn(1, self.num_patches, self.d_model) * 0.02
        )
        agent_input_dim = agent_steps * agent_feat + agent_steps
        self.agent_input = nn.Sequential(
            nn.LayerNorm(agent_input_dim),
            nn.Linear(agent_input_dim, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.agent_position = nn.Parameter(
            torch.randn(1, self.agent_slots, self.d_model) * 0.02
        )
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
        self.register_norm = nn.LayerNorm(self.d_model)
        self.latent_head = nn.Linear(self.d_model, self.patch_dim)
        self.agent_head = nn.Linear(
            self.d_model, self.agent_steps * self.agent_feat
        )
        self.register_target_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.register_target_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.register_target_projection = nn.Linear(
            self.d_model, self.d_model
        )
        self.static_queries = nn.Parameter(
            torch.randn(1, self.static_tokens, self.d_model) * 0.02
        )
        self.static_patch_position = nn.Parameter(
            torch.randn(
                1, self.grid_h * self.grid_w, self.d_model
            )
            * 0.02
        )
        self.static_type_embedding = nn.Parameter(
            torch.randn(2, self.d_model) * 0.02
        )
        self.static_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
            ]
        )
        self.static_norm = nn.LayerNorm(self.d_model)
        self.static_recon_head = nn.Linear(
            self.d_model, self.patch_dim
        )

    def _patchify(self, latent: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = latent.shape
        folded = latent.float().permute(0, 2, 1, 3, 4).reshape(
            batch * frames, channels, height, width
        )
        unfolded = F.unfold(
            folded,
            kernel_size=(self.patch_h, self.patch_w),
            stride=(self.patch_h, self.patch_w),
        )
        return unfolded.transpose(1, 2).reshape(
            batch, frames * unfolded.shape[-1], -1
        )

    def _unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        batch = patches.shape[0]
        tensor = patches.reshape(
            batch,
            self.grid_t,
            self.grid_h,
            self.grid_w,
            self.latent_channels,
            self.patch_h,
            self.patch_w,
        )
        tensor = tensor.permute(0, 4, 1, 2, 5, 3, 6)
        return tensor.reshape(
            batch,
            self.latent_channels,
            self.latent_frames,
            self.grid_h * self.patch_h,
            self.grid_w * self.patch_w,
        )

    def _unpatchify_static(self, patches: torch.Tensor) -> torch.Tensor:
        batch = patches.shape[0]
        tensor = patches.reshape(
            batch,
            1,
            self.grid_h,
            self.grid_w,
            self.latent_channels,
            self.patch_h,
            self.patch_w,
        )
        tensor = tensor.permute(0, 4, 1, 2, 5, 3, 6)
        return tensor.reshape(
            batch,
            self.latent_channels,
            1,
            self.grid_h * self.patch_h,
            self.grid_w * self.patch_w,
        )

    def _agent_tokens(
        self,
        agents: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch = agents.shape[0]
        valid = mask.bool()
        per_agent = agents.float().permute(0, 2, 1, 3).reshape(
            batch, self.agent_slots, self.agent_steps * self.agent_feat
        )
        mask_bits = valid.float().permute(0, 2, 1).reshape(
            batch, self.agent_slots, self.agent_steps
        )
        tokens = self.agent_input(
            torch.cat([per_agent, mask_bits], dim=-1)
        )
        return tokens + self.agent_position

    def forward(
        self,
        *,
        future_latent: torch.Tensor,
        future_agents: torch.Tensor,
        future_mask: torch.Tensor,
        first_latent: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = future_latent.shape[0]
        device = future_latent.device
        patches = self.patch_linear(self._patchify(future_latent))
        patch_tokens = (
            patches + self.patch_position + self.type_embedding[1]
        )
        agent_tokens = (
            self._agent_tokens(future_agents, future_mask)
            + self.type_embedding[2]
        )
        queries = (
            self.register_queries.expand(batch, -1, -1)
            + self.type_embedding[0]
        )
        tokens = torch.cat([queries, patch_tokens, agent_tokens], dim=1)
        mask = torch.ones(
            tokens.shape[:2], device=device, dtype=torch.bool
        )
        for block in self.blocks:
            tokens = block(tokens, self_mask=mask)
        registers_hidden = tokens[:, : self.register_tokens]
        patch_hidden = tokens[
            :, self.register_tokens : self.register_tokens + self.num_patches
        ]
        agent_hidden = tokens[:, self.register_tokens + self.num_patches :]
        registers = self.register_norm(registers_hidden)
        recon_patches = self.latent_head(patch_hidden)
        recon_latent = self._unpatchify(recon_patches)
        recon_agents = self.agent_head(agent_hidden).reshape(
            batch,
            self.agent_slots,
            self.agent_steps,
            self.agent_feat,
        ).permute(0, 2, 1, 3)
        static_recon_latent = None
        if first_latent is not None:
            first_patches = self.patch_linear(
                self._patchify(first_latent.float())
            )
            static_patch_tokens = (
                first_patches
                + self.static_patch_position
                + self.type_embedding[1]
            )
            static_queries = (
                self.static_queries.expand(batch, -1, -1)
                + self.static_type_embedding[0]
            )
            static_seq = torch.cat(
                [static_queries, static_patch_tokens], dim=1
            )
            static_mask = torch.ones(
                static_seq.shape[:2], device=device, dtype=torch.bool
            )
            for block in self.static_blocks:
                static_seq = block(static_seq, self_mask=static_mask)
            static_tokens = self.static_norm(
                static_seq[:, : self.static_tokens]
            )
            static_recon_latent = self._unpatchify_static(
                self.static_recon_head(
                    static_seq[:, self.static_tokens :]
                )
            )
        else:
            static_tokens = self.static_queries.expand(
                batch, -1, -1
            ).clone()
            static_tokens = static_tokens * 0.0
        return {
            "registers": registers,
            "static_tokens": static_tokens,
            "recon_latent": recon_latent,
            "recon_agents": recon_agents,
            "static_recon_latent": static_recon_latent,
        }

    def target_embedding(
        self, registers: torch.Tensor
    ) -> torch.Tensor:
        """Attend over future registers into a retrieval target embedding."""
        batch = registers.shape[0]
        query = self.register_target_query.expand(batch, -1, -1)
        pooled = self.register_target_attention(query, registers)
        return F.normalize(
            self.register_target_projection(pooled.squeeze(1).float()),
            dim=-1,
        )


class EpisodeEncoder(nn.Module):
    """Encode a current scene into tokens, a retrieval key and a summary."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        blocks: int = 2,
        visual_dim: int = 7055,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        max_agents: int = 8,
        proprio_dim: int = 8,
        context_dim: int = 9,
        register_tokens: int = 16,
        action_horizon: int = 8,
        action_dim: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
        self.register_tokens = int(register_tokens)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.route_projection = nn.Conv2d(
            int(route_in_channels),
            self.d_model,
            kernel_size=int(route_patch_size),
            stride=int(route_patch_size),
        )
        self.route_position = nn.Parameter(
            torch.randn(1, 16, self.d_model) * 0.02
        )
        self.agent_input = nn.Sequential(
            nn.Linear(int(agent_dim), self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.agent_position = nn.Parameter(
            torch.randn(1, int(max_agents), self.d_model) * 0.02
        )
        self.proprio_input = nn.Sequential(
            nn.LayerNorm(int(proprio_dim)),
            nn.Linear(int(proprio_dim), self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.context_input = nn.Sequential(
            nn.LayerNorm(int(context_dim)),
            nn.Linear(int(context_dim), self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.visual_input = nn.Sequential(
            nn.LayerNorm(int(visual_dim)),
            nn.Linear(int(visual_dim), 2 * self.d_model),
            nn.GELU(),
            nn.Linear(2 * self.d_model, self.d_model),
        )
        self.type_embedding = nn.Parameter(
            torch.randn(5, self.d_model) * 0.02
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
        self.pool_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.pool_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.key_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.key_dim),
        )
        self.action_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.d_model, action_horizon * action_dim),
        )
        self.register_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 4 * self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * self.d_model, register_tokens * self.d_model),
        )

    def forward(
        self,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = route_bev.shape[0]
        route = self.route_projection(route_bev.float())
        route_tokens = route.flatten(2).transpose(1, 2)
        route_tokens = (
            route_tokens
            + self.route_position[:, : route_tokens.shape[1]]
            + self.type_embedding[0]
        )
        route_mask = torch.ones(
            route_tokens.shape[:2],
            device=route_tokens.device,
            dtype=torch.bool,
        )
        agent_tokens = self.agent_input(agent_features.float())
        agent_tokens = (
            agent_tokens
            + self.agent_position[:, : agent_tokens.shape[1]]
            + self.type_embedding[1]
        )
        mask = agent_mask.bool()
        proprio_token = (
            self.proprio_input(proprio.float()).unsqueeze(1)
            + self.type_embedding[2]
        )
        context_token = (
            self.context_input(context.float()).unsqueeze(1)
            + self.type_embedding[3]
        )
        visual_token = (
            self.visual_input(visual_features.float()).unsqueeze(1)
            + self.type_embedding[4]
        )
        tokens = torch.cat(
            [
                route_tokens,
                agent_tokens,
                proprio_token,
                context_token,
                visual_token,
            ],
            dim=1,
        )
        ego_mask = torch.ones(
            (batch, 3), device=tokens.device, dtype=torch.bool
        )
        token_mask = torch.cat([route_mask, mask, ego_mask], dim=1)
        for block in self.blocks:
            tokens = block(tokens, self_mask=token_mask)
        query = self.pool_query.expand(batch, -1, -1)
        pooled = self.pool_attention(
            query, tokens, key_mask=token_mask
        ).squeeze(1)
        keys = F.normalize(self.key_head(pooled).float(), dim=-1)
        return {
            "tokens": tokens,
            "token_mask": token_mask,
            "pooled": pooled,
            "keys": keys,
        }

    def auxiliary_outputs(
        self, encoded: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        pooled = encoded["pooled"]
        action = self.action_head(pooled).reshape(
            -1, self.action_horizon, self.action_dim
        )
        registers = self.register_head(pooled).reshape(
            -1, self.register_tokens, self.d_model
        )
        return {"action": action, "registers": registers}


def episodic_retrieval_loss(
    keys: torch.Tensor,
    target_embedding: torch.Tensor,
    temperature: float = 0.07,
    hard_negative_weight: float = 0.0,
    hard_negative_k: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contrastive alignment between scene retrieval keys and future intent."""
    logits = F.normalize(keys.float(), dim=-1) @ F.normalize(
        target_embedding.float(), dim=-1
    ).T / float(temperature)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss = F.cross_entropy(logits, labels)
    if hard_negative_weight > 0.0 and logits.shape[0] > 1:
        masked = logits.clone()
        masked[labels, labels] = -1.0e4
        k = min(int(hard_negative_k), logits.shape[0] - 1)
        hard_scores = masked.topk(k, dim=-1).values
        positive = logits[labels, labels].unsqueeze(-1)
        hard_logits = torch.cat([positive, hard_scores], dim=-1)
        hard_labels = torch.zeros(
            logits.shape[0], dtype=torch.long, device=logits.device
        )
        loss = loss + float(hard_negative_weight) * F.cross_entropy(
            hard_logits, hard_labels
        )
    accuracy = (logits.argmax(dim=-1) == labels).float().mean()
    return loss, accuracy


def future_register_reconstruction_loss(
    outputs: dict[str, torch.Tensor],
    future_latent: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    first_latent: torch.Tensor | None = None,
    static_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    latent_loss = F.mse_loss(
        outputs["recon_latent"].float(), future_latent.float()
    )
    static_loss = torch.zeros(
        (), device=future_latent.device, dtype=torch.float32
    )
    if (
        first_latent is not None
        and outputs.get("static_recon_latent") is not None
    ):
        static_loss = F.mse_loss(
            outputs["static_recon_latent"].float(),
            first_latent.float(),
        )
    mean = torch.tensor(
        AGENT_TARGET_MEAN, device=future_agents.device, dtype=torch.float32
    )
    std = torch.tensor(
        AGENT_TARGET_STD, device=future_agents.device, dtype=torch.float32
    )
    target = (future_agents.float() - mean) / std
    mask = future_mask.bool().unsqueeze(-1).float()
    error = (outputs["recon_agents"].float() - target).pow(2) * mask
    agent_loss = error.sum() / (
        mask.sum().clamp_min(1.0) * float(future_agents.shape[-1])
    )
    return {
        "latent": latent_loss,
        "static": static_loss,
        "agent": agent_loss,
        "total": latent_loss
        + agent_loss
        + float(static_weight) * static_loss,
    }
