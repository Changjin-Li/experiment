"""Human-strategy hypothesis slot fusion for action memory injection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prototype_retrieval import (
    PrototypeLogIndex,
    retrieve_top_prototypes,
)
from .slot_fusion import CompetitiveSlotAttention
from .static_injection import VideoSceneTokenEncoder


class HSHFStrategyMemoryInjection(nn.Module):
    """Non-averaging strategy retrieval, slot fusion and candidate decoding."""

    def __init__(
        self,
        *,
        key_encoder: nn.Module,
        bank_keys: torch.Tensor,
        strategy_probs: torch.Tensor,
        strategy_trajectories: torch.Tensor,
        log_index: PrototypeLogIndex,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        visual_dim: int = 7055,
        retrieval_top_m: int = 4,
        num_slots: int = 8,
        slot_rounds: int = 2,
        action_horizon: int = 8,
        action_dim: int = 3,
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
        self.num_slots = int(num_slots)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.log_index = log_index
        self.key_encoder = key_encoder
        for parameter in self.key_encoder.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "bank_keys", bank_keys.detach().float().clone()
        )
        self.register_buffer(
            "strategy_probs", strategy_probs.detach().float().clone()
        )
        self.register_buffer(
            "strategy_trajectories",
            strategy_trajectories.detach().float().clone(),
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
        action_dim_flat = self.action_horizon * self.action_dim
        self.mode_encoder = nn.Sequential(
            nn.LayerNorm(action_dim_flat),
            nn.Linear(action_dim_flat, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.prototype_projection = nn.Linear(self.key_dim, d_model)
        self.probability_projection = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.type_embedding = nn.Parameter(
            torch.randn(2, d_model) * 0.02
        )
        self.slot_attention = CompetitiveSlotAttention(
            d_model=d_model,
            heads=heads,
            num_slots=num_slots,
            rounds=slot_rounds,
            dropout=dropout,
        )
        self.trajectory_decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, action_dim_flat),
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def retrieve(
        self,
        query_keys: torch.Tensor,
        logs: list[str],
        memory_mode: str,
        shuffle_seed: int = 0,
    ) -> torch.Tensor:
        prototypes = self.bank_keys.shape[0]
        if memory_mode == "shuffled":
            generator = torch.Generator(device=query_keys.device)
            generator.manual_seed(int(shuffle_seed))
            return torch.randint(
                0,
                prototypes,
                (query_keys.shape[0], self.retrieval_top_m),
                generator=generator,
                device=query_keys.device,
            )
        allowed = self.log_index.allowed_mask(logs, query_keys.device)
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
        logs: list[str],
        memory_mode: str = "on",
        shuffle_seed: int = 0,
    ) -> dict[str, torch.Tensor]:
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
        indices = None
        if memory_mode == "off":
            tokens = scene_tokens + self.type_embedding[1]
            token_mask = scene_mask
        else:
            with torch.no_grad():
                query_keys = self.key_encoder(
                    route_bev,
                    agent_features,
                    agent_mask,
                    proprio,
                    context,
                )
            query_keys = F.normalize(query_keys.float(), dim=-1)
            indices = self.retrieve(
                query_keys,
                logs,
                memory_mode,
                shuffle_seed=shuffle_seed,
            )
            prototype_keys = self.bank_keys[indices]
            prototype_probs = self.strategy_probs[indices]
            mode_tokens = self.mode_encoder(
                self.strategy_trajectories.reshape(
                    self.strategy_trajectories.shape[0], -1
                ).float()
            )
            strategy_tokens = (
                mode_tokens[None, None, :, :]
                + self.prototype_projection(prototype_keys)[:, :, None, :]
                + self.probability_projection(
                    prototype_probs.unsqueeze(-1)
                )
                + self.type_embedding[0]
            ).reshape(batch, -1, self.d_model)
            memory_mask = torch.ones(
                strategy_tokens.shape[:2],
                device=device,
                dtype=torch.bool,
            )
            tokens = torch.cat([strategy_tokens, scene_tokens], dim=1)
            token_mask = torch.cat([memory_mask, scene_mask], dim=1)
        slots = self.slot_attention(tokens, token_mask=token_mask)
        candidates = self.trajectory_decoder(slots).reshape(
            batch, self.num_slots, self.action_horizon, self.action_dim
        )
        scores = self.score_head(slots).squeeze(-1)
        return {
            "candidates": candidates,
            "scores": scores,
            "slots": slots,
            "query_indices": indices
            if indices is not None
            else torch.empty((batch, 0), device=device, dtype=torch.long),
        }
