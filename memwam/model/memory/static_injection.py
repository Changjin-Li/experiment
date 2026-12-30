"""Pose-conditioned structural slot fusion for video rollout injection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention
from .prototype_retrieval import (
    PrototypeLogIndex,
    retrieve_top_prototypes,
)
from .slot_fusion import CompetitiveSlotAttention
from .static_structure import (
    RouteTokenEncoder,
    StaticLatentDecoder,
)


class VideoSceneTokenEncoder(nn.Module):
    """Tokenize route, agents, ego state and visual features for rollout."""

    def __init__(
        self,
        *,
        d_model: int = 96,
        heads: int = 4,
        dropout: float = 0.05,
        visual_dim: int = 7055,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
    ) -> None:
        super().__init__()
        self.route_encoder = RouteTokenEncoder(
            d_model,
            in_channels=route_in_channels,
            patch_size=route_patch_size,
        )
        self.agent_input = nn.Sequential(
            nn.Linear(int(agent_dim), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.agent_position = nn.Parameter(
            torch.randn(1, 8, d_model) * 0.02
        )
        self.proprio_input = nn.Sequential(
            nn.Linear(int(proprio_dim), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.context_input = nn.Sequential(
            nn.Linear(int(context_dim), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.visual_input = nn.Sequential(
            nn.LayerNorm(int(visual_dim)),
            nn.Linear(int(visual_dim), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.type_embedding = nn.Parameter(
            torch.randn(5, d_model) * 0.02
        )
        self.fuse = ConditionBlock(
            d_model,
            heads,
            ffn_dim=2 * d_model,
            dropout=dropout,
        )

    def forward(
        self,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = route_bev.shape[0]
        route_tokens = self.route_encoder(route_bev)
        route_mask = torch.ones(
            route_tokens.shape[:2],
            device=route_tokens.device,
            dtype=torch.bool,
        )
        agent_tokens = self.agent_input(agent_features.float())
        agent_tokens = (
            agent_tokens
            + self.agent_position[:, : agent_tokens.shape[1]]
        )
        mask = agent_mask.bool()
        proprio_token = self.proprio_input(proprio.float()).unsqueeze(1)
        context_token = self.context_input(context.float()).unsqueeze(1)
        visual_token = self.visual_input(
            visual_features.float()
        ).unsqueeze(1)
        ego_visual_mask = torch.ones(
            (batch, 3),
            device=route_tokens.device,
            dtype=torch.bool,
        )
        tokens = torch.cat(
            [
                route_tokens + self.type_embedding[0],
                agent_tokens + self.type_embedding[1],
                proprio_token + self.type_embedding[2],
                context_token + self.type_embedding[3],
                visual_token + self.type_embedding[4],
            ],
            dim=1,
        )
        token_mask = torch.cat(
            [route_mask, mask, ego_visual_mask], dim=1
        )
        return self.fuse(tokens, self_mask=token_mask), token_mask


class PrototypeFiLMAligner(nn.Module):
    """Condition each retrieved prototype with query/prototype geometry."""

    def __init__(self, d_model: int, key_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * int(key_dim)),
            nn.Linear(2 * int(key_dim), 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, 2 * d_model),
        )

    def forward(
        self,
        prototype_tokens: torch.Tensor,
        query_keys: torch.Tensor,
        prototype_keys: torch.Tensor,
    ) -> torch.Tensor:
        count = prototype_tokens.shape[1]
        query = query_keys[:, None, :].expand(-1, count, -1)
        coefficients = self.net(
            torch.cat([query, prototype_keys], dim=-1).float()
        )
        gamma, beta = coefficients.chunk(2, dim=-1)
        if prototype_tokens.ndim == 4:
            return prototype_tokens * (1.0 + gamma[:, :, None, :]) + beta[
                :, :, None, :
            ]
        return prototype_tokens * (1.0 + gamma) + beta


class PSSFVideoMemoryRollout(nn.Module):
    """Non-averaging PSSF retrieval and memory-initialized video rollout."""

    def __init__(
        self,
        *,
        query_encoder: nn.Module,
        bank_keys: torch.Tensor,
        bank_tokens: torch.Tensor,
        log_index: PrototypeLogIndex,
        d_model: int = 96,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        visual_dim: int = 7055,
        retrieval_top_m: int = 4,
        num_slots: int = 108,
        slot_rounds: int = 2,
        rollout_steps: int = 3,
        latent_channels: int = 48,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
        self.retrieval_top_m = int(retrieval_top_m)
        self.rollout_steps = int(rollout_steps)
        self.log_index = log_index
        self.query_encoder = query_encoder
        for parameter in self.query_encoder.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "bank_keys", bank_keys.detach().float().clone()
        )
        self.register_buffer(
            "bank_tokens", bank_tokens.detach().float().clone()
        )
        self.scene_encoder = VideoSceneTokenEncoder(
            d_model=d_model,
            heads=heads,
            dropout=dropout,
            visual_dim=visual_dim,
            route_in_channels=route_in_channels,
            route_patch_size=route_patch_size,
            agent_dim=agent_dim,
            proprio_dim=proprio_dim,
            context_dim=context_dim,
        )
        self.aligner = PrototypeFiLMAligner(d_model, key_dim)
        self.slot_attention = CompetitiveSlotAttention(
            d_model=d_model,
            heads=heads,
            num_slots=num_slots,
            rounds=slot_rounds,
            dropout=dropout,
        )
        self.decoder = StaticLatentDecoder(
            d_model=d_model,
            latent_channels=latent_channels,
            patch_t=patch_t,
            patch_h=patch_h,
            patch_w=patch_w,
            latent_frames=latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
        )

    def retrieve(
        self,
        query_keys: torch.Tensor,
        logs: list[str],
        memory_mode: str,
        shuffle_seed: int = 0,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        prototypes = self.bank_keys.shape[0]
        if memory_mode == "shuffled":
            generator = torch.Generator(
                device=device or query_keys.device
            )
            generator.manual_seed(int(shuffle_seed))
            return torch.randint(
                0,
                prototypes,
                (query_keys.shape[0], self.retrieval_top_m),
                generator=generator,
                device=query_keys.device,
            )
        allowed = self.log_index.allowed_mask(
            logs, query_keys.device
        )
        indices, _ = retrieve_top_prototypes(
            query_keys,
            self.bank_keys,
            allowed,
            self.retrieval_top_m,
        )
        return indices

    def forward(
        self,
        *,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
        static_latent: torch.Tensor,
        logs: list[str],
        memory_mode: str = "on",
        rollout_steps: int | None = None,
        shuffle_seed: int = 0,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        scene_tokens, scene_mask = self.scene_encoder(
            route_bev,
            agent_features,
            agent_mask,
            proprio,
            context,
            visual_features,
        )
        batch = scene_tokens.shape[0]
        device = scene_tokens.device
        if memory_mode == "off":
            tokens = scene_tokens
            token_mask = scene_mask
        else:
            with torch.no_grad():
                _, query_keys = self.query_encoder(
                    static_latent.float(), route_bev.float()
                )
            query_keys = F.normalize(query_keys.float(), dim=-1)
            indices = self.retrieve(
                query_keys,
                logs,
                memory_mode,
                shuffle_seed=shuffle_seed,
                device=device,
            )
            prototype_tokens = self.bank_tokens[indices]
            prototype_keys = self.bank_keys[indices]
            aligned = self.aligner(
                prototype_tokens, query_keys, prototype_keys
            )
            aligned = aligned.reshape(batch, -1, self.d_model)
            memory_mask = torch.ones(
                aligned.shape[:2], device=device, dtype=torch.bool
            )
            tokens = torch.cat([aligned, scene_tokens], dim=1)
            token_mask = torch.cat([memory_mask, scene_mask], dim=1)
        steps = (
            self.rollout_steps
            if rollout_steps is None
            else int(rollout_steps)
        )
        slots = None
        latents = []
        for _ in range(max(steps, 1)):
            slots = self.slot_attention(
                tokens, token_mask=token_mask, slots=slots
            )
            latents.append(self.decoder(slots))
        return {
            "latents": latents,
            "final_latent": latents[-1],
            "query_indices": indices
            if memory_mode != "off"
            else torch.empty((batch, 0), device=device, dtype=torch.long),
        }
