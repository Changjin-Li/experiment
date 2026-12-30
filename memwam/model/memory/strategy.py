"""Human strategy tokenizer and scenario-strategy prototype memory."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention
from .assignment import sinkhorn_assign
from .static_structure import RouteTokenEncoder


class TrajectoryStrategyTokenizer(nn.Module):
    """Vector-quantize human trajectories into learned strategy codes."""

    def __init__(
        self,
        *,
        action_horizon: int = 8,
        action_dim: int = 3,
        d_model: int = 128,
        num_codes: int = 64,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.num_codes = int(num_codes)
        self.temperature = float(temperature)
        input_dim = self.action_horizon * self.action_dim
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.codebook = nn.Parameter(
            torch.randn(self.num_codes, d_model) * 0.02
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, input_dim),
        )

    def decode(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.decoder(embeddings).reshape(
            embeddings.shape[0], self.action_horizon, self.action_dim
        )

    def decode_codes(self) -> torch.Tensor:
        return self.decode(self.codebook)

    def forward(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = actions.shape[0]
        flat = actions.float().reshape(batch, -1)
        embeddings = self.encoder(flat)
        distances = (
            embeddings[:, None, :] - self.codebook[None, :, :]
        ).pow(2).sum(dim=-1)
        logits = -distances / max(self.temperature, 1e-4)
        soft = torch.softmax(logits, dim=-1)
        indices = distances.argmin(dim=-1)
        quantized = F.embedding(indices, self.codebook)
        straight_through = embeddings + (
            quantized - embeddings
        ).detach()
        reconstructed = self.decode(straight_through)
        return {
            "embeddings": embeddings,
            "quantized": quantized,
            "code_logits": logits,
            "code_soft": soft,
            "code_indices": indices,
            "reconstructed": reconstructed,
        }


class BehaviorKeyEncoder(nn.Module):
    """Encode route/ego/agent behavior context into a retrieval key."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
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
        self.type_embedding = nn.Parameter(
            torch.randn(4, d_model) * 0.02
        )
        self.fuse = ConditionBlock(
            d_model,
            heads,
            ffn_dim=2 * d_model,
            dropout=dropout,
        )
        self.pool_query = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.pool_attend = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.key_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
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
        ego_mask = torch.ones(
            (batch, 2), device=route_tokens.device, dtype=torch.bool
        )
        tokens = torch.cat(
            [
                route_tokens + self.type_embedding[0],
                agent_tokens + self.type_embedding[1],
                proprio_token + self.type_embedding[2],
                context_token + self.type_embedding[3],
            ],
            dim=1,
        )
        token_mask = torch.cat([route_mask, mask, ego_mask], dim=1)
        tokens = self.fuse(tokens, self_mask=token_mask)
        query = self.pool_query.expand(batch, -1, -1)
        pooled = self.pool_attend(
            query, tokens, key_mask=token_mask
        ).squeeze(1)
        return F.normalize(self.key_mlp(pooled), dim=-1)


class StrategyPrototypeMemory(nn.Module):
    """Map behavior keys to learned scenario prototypes with strategy priors."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        num_prototypes: int = 256,
        num_codes: int = 64,
        sinkhorn_iterations: int = 3,
        temperature: float = 0.1,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
    ) -> None:
        super().__init__()
        self.key_dim = int(key_dim)
        self.num_prototypes = int(num_prototypes)
        self.num_codes = int(num_codes)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.key_encoder = BehaviorKeyEncoder(
            d_model=d_model,
            heads=heads,
            dropout=dropout,
            route_in_channels=route_in_channels,
            route_patch_size=route_patch_size,
            agent_dim=agent_dim,
            proprio_dim=proprio_dim,
            context_dim=context_dim,
        )
        self.prototype_keys = nn.Parameter(
            F.normalize(
                torch.randn(self.num_prototypes, self.key_dim), dim=-1
            )
        )
        self.prototype_strategy_logits = nn.Parameter(
            torch.randn(self.num_prototypes, self.num_codes) * 0.02
        )
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(max(float(temperature), 1e-4)))
        )

    def assign(self, keys: torch.Tensor) -> torch.Tensor:
        prototypes = F.normalize(self.prototype_keys.float(), dim=-1)
        temperature = torch.exp(self.log_temperature).clamp_min(0.01)
        logits = keys.float() @ prototypes.T / temperature
        return sinkhorn_assign(logits, self.sinkhorn_iterations)

    def forward(
        self,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        keys = self.key_encoder(
            route_bev, agent_features, agent_mask, proprio, context
        )
        assignment = self.assign(keys)
        prototype_probs = torch.softmax(
            self.prototype_strategy_logits.float(), dim=-1
        )
        record_probs = torch.einsum(
            "bp,pm->bm", assignment, prototype_probs
        ).clamp_min(1e-8)
        return {
            "keys": keys,
            "assignment": assignment,
            "prototype_strategy_probs": prototype_probs,
            "record_strategy_log_probs": record_probs.log(),
            "usage": assignment.mean(dim=0),
        }
