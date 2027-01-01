"""Familiarity-aware route memory reader for frozen SimWAM KV injection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention


class RouteKeyEncoder(nn.Module):
    """Encode an egocentric route polyline and speed profile into a key."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        blocks: int = 2,
        route_points: int = 81,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.route_points = int(route_points)
        self.geometry_projection = nn.Sequential(
            nn.Linear(2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.speed_projection = nn.Sequential(
            nn.Linear(1, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.position = nn.Parameter(
            torch.randn(1, self.route_points, self.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(blocks), 1))
            ]
        )
        self.pool_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.pool_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=dropout
        )
        self.key_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, int(key_dim)),
        )

    def forward(
        self,
        route_points: torch.Tensor,
        route_speeds: torch.Tensor,
    ) -> torch.Tensor:
        points = route_points.float()
        speeds = route_speeds.float()
        if points.ndim != 3 or points.shape[-1] != 2:
            raise ValueError(
                f"route_points must be [B, L, 2], got {tuple(points.shape)}"
            )
        tokens = (
            self.geometry_projection(points)
            + self.speed_projection(speeds.unsqueeze(-1))
            + self.position[:, : points.shape[1]]
        )
        mask = torch.ones(
            points.shape[:2], device=points.device, dtype=torch.bool
        )
        for block in self.blocks:
            tokens = block(tokens, self_mask=mask)
        query = self.pool_query.expand(points.shape[0], -1, -1)
        pooled = self.pool_attention(
            query, tokens, key_mask=mask
        ).squeeze(1)
        return F.normalize(self.key_head(pooled), dim=-1)


class RouteSequenceTokenizer(nn.Module):
    """Tokenize an egocentric route polyline with its speed profile."""

    def __init__(
        self,
        d_model: int,
        *,
        route_points: int = 81,
        stride: int = 3,
    ) -> None:
        super().__init__()
        self.stride = max(int(stride), 1)
        count = (int(route_points) - 1) // self.stride + 1
        self.geometry_projection = nn.Linear(2, d_model)
        self.speed_projection = nn.Linear(1, d_model)
        self.position = nn.Parameter(
            torch.randn(1, count, d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(1, d_model) * 0.02
        )

    def forward(
        self,
        route_points: torch.Tensor,
        route_speeds: torch.Tensor,
    ) -> torch.Tensor:
        points = route_points.float()[:, :: self.stride]
        speeds = route_speeds.float()[:, :: self.stride]
        tokens = (
            self.geometry_projection(points)
            + self.speed_projection(speeds.unsqueeze(-1))
            + self.position[:, : points.shape[1]]
            + self.type_embedding
        )
        return tokens


class RouteBeVTokenizer(nn.Module):
    """Patchify the route BEV raster into a few spatial tokens."""

    def __init__(
        self,
        d_model: int,
        *,
        in_channels: int = 8,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        self.projection = nn.Conv2d(
            int(in_channels),
            d_model,
            kernel_size=int(patch_size),
            stride=int(patch_size),
        )
        self.norm = nn.LayerNorm(d_model)
        self.position = nn.Parameter(
            torch.randn(1, 64, d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(1, d_model) * 0.02
        )

    def forward(self, route_bev: torch.Tensor) -> torch.Tensor:
        features = self.projection(route_bev.float())
        tokens = features.flatten(2).transpose(1, 2)
        return (
            self.norm(tokens)
            + self.position[:, : tokens.shape[1]]
            + self.type_embedding
        )


class AgentTokenizer(nn.Module):
    """Tokenize dynamic agent states with their validity mask."""

    def __init__(
        self,
        d_model: int,
        *,
        agent_dim: int = 11,
        max_agents: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(int(agent_dim), d_model),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(d_model, d_model),
        )
        self.position = nn.Parameter(
            torch.randn(1, int(max_agents), d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(1, d_model) * 0.02
        )

    def forward(
        self,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = agent_features.float()
        tokens = (
            self.input(features)
            + self.position[:, : features.shape[1]]
            + self.type_embedding
        )
        return tokens, agent_mask.bool()


class EgoTokenizer(nn.Module):
    """Tokenize ego state, navigation context and frozen visual features."""

    def __init__(
        self,
        d_model: int,
        *,
        proprio_dim: int = 8,
        context_dim: int = 9,
        visual_dim: int = 7055,
        use_visual: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_visual = bool(use_visual)

        def _branch(dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(int(dim)),
                nn.Linear(int(dim), d_model),
                nn.GELU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(d_model, d_model),
            )

        self.proprio_input = _branch(proprio_dim)
        self.context_input = _branch(context_dim)
        self.visual_input = _branch(visual_dim) if self.use_visual else None
        self.type_embedding = nn.Parameter(
            torch.randn(1, 3 if self.use_visual else 2, d_model) * 0.02
        )

    def forward(
        self,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor | None,
    ) -> torch.Tensor:
        pieces = [
            self.proprio_input(proprio.float()).unsqueeze(1),
            self.context_input(context.float()).unsqueeze(1),
        ]
        if self.use_visual:
            if visual_features is None:
                raise ValueError("visual_features required")
            pieces.append(
                self.visual_input(visual_features.float()).unsqueeze(1)
            )
        tokens = torch.cat(pieces, dim=1)
        return tokens + self.type_embedding


class RouteFamiliarityReader(nn.Module):
    """Retrieve familiar-route visits and build memory tokens for MemKV.

    The query scene is encoded from its current route, dynamic agents, ego
    state and visual features. A frozen route-key encoder addresses a bank of
    training-split traversals; each retrieved visit contributes separate
    trajectory, Frenet-strategy, static-structure and route tokens (no value
    averaging). Visit tokens keep their identity through a self-attention
    stack and are conditioned on the query scene by FiLM modulation, so the
    retrieved content is not overwritten by scene tokens. A learned utility
    gate conditions every memory token on the query scene and its retrieval
    familiarity before direct token-level KV injection.
    """

    def __init__(
        self,
        *,
        bank: dict[str, torch.Tensor],
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        retrieval_top_m: int = 8,
        retrieval_temperature: float = 0.07,
        route_points: int = 81,
        route_stride: int = 3,
        route_bev_channels: int = 8,
        route_bev_patch: int = 8,
        agent_dim: int = 11,
        max_agents: int = 8,
        proprio_dim: int = 8,
        context_dim: int = 9,
        visual_dim: int = 7055,
        use_visual: bool = True,
        scene_blocks: int = 2,
        visit_blocks: int = 1,
        action_horizon: int = 8,
        action_dim: int = 3,
        token_gate_bias: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
        self.retrieval_top_m = int(retrieval_top_m)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.use_visual = bool(use_visual)

        for name in (
            "bank_traj",
            "bank_frenet",
            "bank_static",
            "bank_route_points",
            "bank_route_speeds",
        ):
            tensor = torch.as_tensor(bank[name]).float()
            self.register_buffer(name, tensor, persistent=False)
        self.register_buffer(
            "bank_keys",
            F.normalize(torch.as_tensor(bank["bank_keys"]).float(), dim=-1),
            persistent=False,
        )
        self.register_buffer(
            "bank_log_ids",
            torch.as_tensor(bank["bank_log_ids"]).long(),
            persistent=False,
        )
        self.retrieval_temperature = nn.Parameter(
            torch.tensor(float(retrieval_temperature))
        )

        self.route_tokenizer = RouteSequenceTokenizer(
            self.d_model,
            route_points=int(route_points),
            stride=int(route_stride),
        )
        self.route_bev_tokenizer = RouteBeVTokenizer(
            self.d_model,
            in_channels=int(route_bev_channels),
            patch_size=int(route_bev_patch),
        )
        self.agent_tokenizer = AgentTokenizer(
            self.d_model,
            agent_dim=int(agent_dim),
            max_agents=int(max_agents),
            dropout=float(dropout),
        )
        self.ego_tokenizer = EgoTokenizer(
            self.d_model,
            proprio_dim=int(proprio_dim),
            context_dim=int(context_dim),
            visual_dim=int(visual_dim),
            use_visual=self.use_visual,
            dropout=float(dropout),
        )
        self.scene_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
                for _ in range(max(int(scene_blocks), 1))
            ]
        )
        self.scene_pool_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.scene_pool_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )

        samples = int(bank["bank_route_points"].shape[1])
        self.visit_traj_encoder = self._group_encoder(
            self.action_horizon * self.action_dim
        )
        self.visit_frenet_encoder = self._group_encoder(
            self.action_horizon * self.action_dim
        )
        self.visit_static_encoder = self._group_encoder(
            int(bank["bank_static"].shape[-1])
        )
        self.visit_route_geometry = nn.Linear(2 * samples, self.d_model)
        self.visit_route_speed = nn.Linear(samples, self.d_model)
        self.visit_similarity_projection = nn.Sequential(
            nn.Linear(1, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.visit_type_embedding = nn.Parameter(
            torch.randn(1, 4, self.d_model) * 0.02
        )
        self.visit_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
                for _ in range(max(int(visit_blocks), 1))
            ]
        )
        self.scene_film = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, 2 * self.d_model),
        )
        nn.init.zeros_(self.scene_film[-1].weight)
        nn.init.zeros_(self.scene_film[-1].bias)
        self.familiarity_pool_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.familiarity_pool_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.familiarity_encoder = nn.Sequential(
            nn.Linear(2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.familiarity_token_gate = nn.Sequential(
            nn.LayerNorm(2 * self.d_model),
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, 1),
        )
        self.familiarity_sample_gate = nn.Sequential(
            nn.LayerNorm(3 * self.d_model),
            nn.Linear(3 * self.d_model, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, 1),
        )
        nn.init.zeros_(self.familiarity_token_gate[-1].weight)
        nn.init.constant_(
            self.familiarity_token_gate[-1].bias,
            float(token_gate_bias),
        )
        nn.init.zeros_(self.familiarity_sample_gate[-1].weight)
        nn.init.zeros_(self.familiarity_sample_gate[-1].bias)
        self.strategy_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.strategy_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.strategy_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(
                self.d_model, self.action_horizon * self.action_dim
            ),
        )

    def _group_encoder(self, dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(int(dim)),
            nn.Linear(int(dim), self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def retrieve(
        self,
        route_key: torch.Tensor,
        log_ids: torch.Tensor,
        *,
        memory_mode: str,
        shuffle_seed: int = 0,
        top_m: int | None = None,
    ) -> dict[str, torch.Tensor]:
        query = F.normalize(route_key.float(), dim=-1)
        bank_keys = self.bank_keys
        count = min(
            int(top_m) if top_m is not None else self.retrieval_top_m,
            bank_keys.shape[0],
        )
        cosine = query @ bank_keys.T
        logits = cosine / self.retrieval_temperature.float().clamp_min(0.01)
        batch = query.shape[0]
        if memory_mode == "shuffled":
            generator = torch.Generator(device=query.device)
            generator.manual_seed(int(shuffle_seed))
            indices = torch.randint(
                0,
                bank_keys.shape[0],
                (batch, count),
                generator=generator,
                device=query.device,
            )
            selected_cosine = cosine.gather(1, indices)
            log_probs = F.log_softmax(logits, dim=-1).gather(1, indices)
        else:
            allowed = torch.ones_like(logits, dtype=torch.bool)
            known = log_ids >= 0
            if bool(known.any()):
                same_log = (
                    self.bank_log_ids[None, :] == log_ids[:, None]
                )
                allowed = ~same_log | ~known[:, None]
            masked = logits.masked_fill(~allowed, -1e9)
            top = masked.topk(count, dim=-1)
            indices = top.indices
            selected_cosine = cosine.gather(1, indices)
            log_probs = F.log_softmax(masked, dim=-1).gather(1, indices)
        return {
            "indices": indices,
            "cosine": selected_cosine,
            "log_probs": log_probs,
            "familiarity": selected_cosine[:, 0],
            "mean_cosine": selected_cosine.mean(dim=1),
        }

    def forward(
        self,
        *,
        route_points: torch.Tensor,
        route_speeds: torch.Tensor,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor | None,
        route_key: torch.Tensor,
        log_ids: torch.Tensor,
        memory_mode: str = "on",
        shuffle_seed: int = 0,
        top_m: int | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = route_points.shape[0]
        device = route_points.device
        route_tokens = self.route_tokenizer(route_points, route_speeds)
        bev_tokens = self.route_bev_tokenizer(route_bev)
        agent_tokens, agent_valid = self.agent_tokenizer(
            agent_features, agent_mask
        )
        ego_tokens = self.ego_tokenizer(
            proprio, context, visual_features
        )
        scene_tokens = torch.cat(
            [route_tokens, bev_tokens, agent_tokens, ego_tokens], dim=1
        )
        scene_mask = torch.cat(
            [
                torch.ones(
                    (
                        batch,
                        route_tokens.shape[1] + bev_tokens.shape[1],
                    ),
                    device=device,
                    dtype=torch.bool,
                ),
                agent_valid,
                torch.ones(
                    (batch, ego_tokens.shape[1]),
                    device=device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )
        for block in self.scene_blocks:
            scene_tokens = block(scene_tokens, self_mask=scene_mask)
        scene_summary = self.scene_pool_attention(
            self.scene_pool_query.expand(batch, -1, -1),
            scene_tokens,
            key_mask=scene_mask,
        ).squeeze(1)

        retrieved = self.retrieve(
            route_key,
            log_ids,
            memory_mode=memory_mode,
            shuffle_seed=shuffle_seed,
            top_m=top_m,
        )
        indices = retrieved["indices"]
        count = indices.shape[1]
        cosine = retrieved["cosine"]
        similarity = self.visit_similarity_projection(
            cosine.unsqueeze(-1)
        )
        traj = self.visit_traj_encoder(
            self.bank_traj[indices].reshape(batch, count, -1)
        )
        frenet = self.visit_frenet_encoder(
            self.bank_frenet[indices].reshape(batch, count, -1)
        )
        static = self.visit_static_encoder(self.bank_static[indices])
        route_points_sampled = self.bank_route_points[indices]
        route_speeds_sampled = self.bank_route_speeds[indices]
        route_tokens_visit = (
            self.visit_route_geometry(
                route_points_sampled.reshape(batch, count, -1)
            )
            + self.visit_route_speed(
                route_speeds_sampled.reshape(batch, count, -1)
            )
        )
        visit_tokens = torch.stack(
            [traj, frenet, static, route_tokens_visit], dim=2
        )
        visit_tokens = (
            visit_tokens
            + self.visit_type_embedding[:, None, :, :]
            + similarity[:, :, None, :]
        )
        visit_tokens = visit_tokens.reshape(batch, count * 4, self.d_model)
        visit_mask = torch.ones(
            (batch, count * 4), device=device, dtype=torch.bool
        )
        for block in self.visit_blocks:
            visit_tokens = block(visit_tokens, self_mask=visit_mask)
        film = self.scene_film(scene_summary)
        scale, shift = film.chunk(2, dim=-1)
        visit_tokens = visit_tokens * (1.0 + scale[:, None, :]) + shift[
            :, None, :
        ]
        familiarity_summary = self.familiarity_pool_attention(
            self.familiarity_pool_query.expand(batch, -1, -1),
            visit_tokens,
            key_mask=visit_mask,
        ).squeeze(1)
        familiarity = self.familiarity_encoder(
            torch.stack(
                [retrieved["familiarity"], retrieved["mean_cosine"]],
                dim=-1,
            )
        )
        sample_gate_logit = self.familiarity_sample_gate(
            torch.cat(
                [scene_summary, familiarity_summary, familiarity],
                dim=-1,
            )
        ).squeeze(-1)
        familiarity_gate = torch.sigmoid(
            self.familiarity_token_gate(
                torch.cat(
                    [
                        visit_tokens,
                        scene_summary[:, None, :].expand(
                            -1, visit_tokens.shape[1], -1
                        ),
                    ],
                    dim=-1,
                )
            ).squeeze(-1)
            + sample_gate_logit[:, None]
        )
        familiarity_memory_tokens = visit_tokens
        strategy_token = self.strategy_attention(
            self.strategy_query.expand(batch, -1, -1),
            visit_tokens,
            key_mask=visit_mask,
        ).squeeze(1)
        strategy_prediction = self.strategy_head(strategy_token).reshape(
            batch, self.action_horizon, self.action_dim
        )
        return {
            "familiarity_memory_tokens": familiarity_memory_tokens,
            "familiarity_token_mask": visit_mask,
            "familiarity_gate": familiarity_gate,
            "familiarity_gate_mean": familiarity_gate.mean(dim=1),
            "strategy_prediction": strategy_prediction,
            "retrieved_indices": indices,
            "retrieval_cosine": cosine,
            "familiarity": retrieved["familiarity"],
            "mean_cosine": retrieved["mean_cosine"],
        }
