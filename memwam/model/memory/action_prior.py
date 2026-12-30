"""Action-prior prototype memory with local multimodal trajectory modes."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention
from .assignment import diversity_loss, sinkhorn_assign
from .static_structure import RouteTokenEncoder


class ActionSceneKeyEncoder(nn.Module):
    """Encode visual, route, agent and ego observations into a scene key."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        num_blocks: int = 2,
        visual_dim: int = 7055,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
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
            nn.Linear(int(visual_dim), 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.type_embedding = nn.Parameter(
            torch.randn(5, d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    d_model,
                    heads,
                    ffn_dim=2 * d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(num_blocks), 1))
            ]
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
            nn.Linear(d_model, key_dim),
        )

    def encode_tokens(
        self,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = route_bev.shape[0]
        route_tokens = self.route_encoder(route_bev)
        route_mask = torch.ones(
            route_tokens.shape[:2],
            device=route_tokens.device,
            dtype=torch.bool,
        )
        agent_tokens = self.agent_input(agent_features.float())
        agent_tokens = (
            agent_tokens + self.agent_position[:, : agent_tokens.shape[1]]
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
        for block in self.blocks:
            tokens = block(tokens, self_mask=token_mask)
        query = self.pool_query.expand(batch, -1, -1)
        pooled = self.pool_attend(
            query, tokens, key_mask=token_mask
        ).squeeze(1)
        return tokens, token_mask, pooled

    def forward(
        self,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> torch.Tensor:
        _, _, pooled = self.encode_tokens(
            route_bev,
            agent_features,
            agent_mask,
            proprio,
            context,
            visual_features,
        )
        return F.normalize(self.key_mlp(pooled), dim=-1)


class ActionPriorPrototypeMemory(nn.Module):
    """Prototype bank storing local multimodal action modes and weights.

    Each prototype owns a small mixture of trajectory modes. A scene key is
    assigned to prototypes through a temperature-scaled posterior; the action
    likelihood is a mixture over (prototype, local mode) pairs, so prototypes
    specialize to scene clusters and preserve multimodal behaviors inside each
    cluster instead of averaging member trajectories.
    """

    def __init__(
        self,
        *,
        key_encoder: ActionSceneKeyEncoder | None = None,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        num_blocks: int = 2,
        num_prototypes: int = 256,
        num_modes: int = 8,
        action_horizon: int = 8,
        action_dim: int = 3,
        visual_dim: int = 7055,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
        sinkhorn_iterations: int = 3,
        temperature: float = 0.1,
        bandwidth: float = 0.12,
    ) -> None:
        super().__init__()
        self.key_dim = int(key_dim)
        self.num_prototypes = int(num_prototypes)
        self.num_modes = int(num_modes)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.action_flat = self.action_horizon * self.action_dim
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.register_buffer(
            "bandwidth", torch.tensor(float(bandwidth))
        )
        if key_encoder is None:
            key_encoder = ActionSceneKeyEncoder(
                d_model=d_model,
                heads=heads,
                dropout=dropout,
                key_dim=key_dim,
                num_blocks=num_blocks,
                visual_dim=visual_dim,
                route_in_channels=route_in_channels,
                route_patch_size=route_patch_size,
                agent_dim=agent_dim,
                proprio_dim=proprio_dim,
                context_dim=context_dim,
            )
        self.key_encoder = key_encoder
        self.prototype_keys = nn.Parameter(
            F.normalize(
                torch.randn(self.num_prototypes, self.key_dim), dim=-1
            )
        )
        self.mode_trajectories = nn.Parameter(
            torch.randn(
                self.num_prototypes, self.num_modes, self.action_flat
            )
            * 0.1
        )
        self.mode_logits = nn.Parameter(
            torch.zeros(self.num_prototypes, self.num_modes)
        )
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(max(float(temperature), 1e-3)))
        )

    @property
    def modes(self) -> torch.Tensor:
        return self.mode_trajectories.reshape(
            self.num_prototypes,
            self.num_modes,
            self.action_horizon,
            self.action_dim,
        )

    def mode_probs(self) -> torch.Tensor:
        return torch.softmax(self.mode_logits.float(), dim=-1)

    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature.float()).clamp(0.05, 1.0)

    def similarity(self, keys: torch.Tensor) -> torch.Tensor:
        vocab = F.normalize(self.prototype_keys.float(), dim=-1)
        query = F.normalize(keys.float(), dim=-1)
        return query @ vocab.T / self.temperature()

    def assign(self, keys: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.similarity(keys)
        posterior = torch.softmax(logits, dim=-1)
        sinkhorn = sinkhorn_assign(logits, self.sinkhorn_iterations)
        return {
            "logits": logits,
            "posterior": posterior,
            "sinkhorn": sinkhorn,
        }

    def forward(
        self,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        tokens, token_mask, pooled = self.key_encoder.encode_tokens(
            route_bev,
            agent_features,
            agent_mask,
            proprio,
            context,
            visual_features,
        )
        keys = F.normalize(
            self.key_encoder.key_mlp(pooled).float(), dim=-1
        )
        assignment = self.assign(keys)
        return {
            "keys": keys,
            "scene_tokens": tokens,
            "scene_token_mask": token_mask,
            "logits": assignment["logits"],
            "posterior": assignment["posterior"],
            "sinkhorn": assignment["sinkhorn"],
            "mode_probs": self.mode_probs(),
            "usage": assignment["posterior"].mean(dim=0),
        }

    def mixture_negative_log_likelihood(
        self,
        actions: torch.Tensor,
        prototype_posterior: torch.Tensor,
    ) -> torch.Tensor:
        batch = actions.shape[0]
        target = actions.float().reshape(batch, 1, 1, -1)
        modes = self.mode_trajectories.float()[None]
        bandwidth = self.bandwidth.float().clamp_min(1e-3)
        squared = (target - modes).pow(2).sum(dim=-1)
        log_norm = (
            -0.5 * squared / bandwidth.pow(2)
            - float(self.action_flat) * torch.log(bandwidth)
            - 0.5 * float(self.action_flat) * math.log(2.0 * math.pi)
        )
        log_pi = F.log_softmax(self.mode_logits.float(), dim=-1)[None]
        log_weight = (
            torch.log(prototype_posterior.float().clamp_min(1e-8))[
                :, :, None
            ]
            + log_pi
        )
        log_prob = torch.logsumexp(
            log_weight + log_norm, dim=(1, 2)
        )
        return -log_prob.mean()

    def adaptation_kl(
        self,
        sinkhorn: torch.Tensor,
        posterior: torch.Tensor,
    ) -> torch.Tensor:
        target = sinkhorn.detach().float().clamp_min(1e-8)
        log_posterior = posterior.float().clamp_min(1e-8).log()
        return (
            target * (target.log() - log_posterior)
        ).sum(dim=-1).mean()

    def mode_diversity_loss(self) -> torch.Tensor:
        modes = self.mode_trajectories.float()
        normalized = F.normalize(modes, dim=-1)
        similarity = normalized @ normalized.transpose(1, 2)
        count = self.num_modes
        if count <= 1:
            return similarity.new_zeros(())
        mask = ~torch.eye(
            count, device=similarity.device, dtype=torch.bool
        )
        return (similarity[:, mask] ** 2).mean()

    def prototype_diversity_loss(self) -> torch.Tensor:
        return diversity_loss(self.prototype_keys)

    def candidate_scores(
        self,
        keys: torch.Tensor,
        top_m: int,
        allowed_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Select separate prototype hypotheses and expose their local modes."""
        logits = self.similarity(keys)
        if allowed_mask is not None:
            logits = logits.masked_fill(~allowed_mask.bool(), -1e9)
        posterior = torch.softmax(logits, dim=-1)
        values, indices = logits.topk(
            min(int(top_m), logits.shape[-1]), dim=-1
        )
        selected_log_probs = torch.log_softmax(logits, dim=-1).gather(
            1, indices
        )
        selected_mode_probs = self.mode_probs()[indices]
        return {
            "indices": indices,
            "similarity": values,
            "posterior": posterior,
            "prototype_log_probs": selected_log_probs,
            "mode_probs": selected_mode_probs,
            "candidate_trajectories": self.modes[indices],
        }
