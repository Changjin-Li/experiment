"""Multi-modal scene tokenizers and scene encoder for MemWAM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock


class RouteBEVEncoder(nn.Module):
    """Patchify route BEV into tokens."""

    def __init__(
        self,
        d_model: int,
        in_channels: int = 8,
        patch_size: int = 8,
        grid_size: int = 32,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )
        grid = grid_size // patch_size
        self.num_tokens = grid * grid
        self.position = nn.Parameter(
            torch.randn(1, self.num_tokens, d_model) * 0.02
        )

    def forward(self, route_bev: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(route_bev.float())
        tokens = tokens.flatten(2).transpose(1, 2)
        return tokens + self.position


class AgentTokenEncoder(nn.Module):
    """Project raw current-agent features into tokens."""

    def __init__(self, d_model: int, agent_dim: int = 11) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(agent_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.position = nn.Parameter(
            torch.randn(1, 8, d_model) * 0.02
        )

    def forward(self, agent_features: torch.Tensor) -> torch.Tensor:
        tokens = self.input(agent_features.float())
        agents = tokens.shape[1]
        return tokens + self.position[:, :agents]


class EgoContextEncoder(nn.Module):
    """Project ego proprioception and route/command context."""

    def __init__(
        self, d_model: int, proprio_dim: int = 8, context_dim: int = 9
    ) -> None:
        super().__init__()
        self.proprio = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.context = nn.Sequential(
            nn.Linear(context_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        proprio: torch.Tensor | None,
        context: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        tokens = []
        if proprio is not None:
            tokens.append(self.proprio(proprio.float()).unsqueeze(1))
        if context is not None:
            tokens.append(self.context(context.float()).unsqueeze(1))
        return tokens


class VisualTokenEncoder(nn.Module):
    """Project frozen SimWAM visual features into tokens."""

    def __init__(self, d_model: int, input_dim: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, visual_features: torch.Tensor) -> torch.Tensor:
        features = visual_features.float()
        if features.ndim == 2:
            features = features.unsqueeze(1)
        return self.projection(features)


class SceneEncoder(nn.Module):
    """Fuse available modality tokens into unified scene tokens."""

    def __init__(
        self,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        agent_dim: int = 11,
        proprio_dim: int = 8,
        context_dim: int = 9,
        visual_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.route_encoder = RouteBEVEncoder(
            d_model,
            in_channels=route_in_channels,
            patch_size=route_patch_size,
        )
        self.agent_encoder = AgentTokenEncoder(d_model, agent_dim=agent_dim)
        self.ego_encoder = EgoContextEncoder(
            d_model, proprio_dim=proprio_dim, context_dim=context_dim
        )
        self.visual_encoder = (
            VisualTokenEncoder(d_model, visual_dim)
            if visual_dim is not None and int(visual_dim) > 0
            else None
        )
        self.modality_embedding = nn.Parameter(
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
                for _ in range(int(layers))
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.pool_score = nn.Linear(d_model, 1)

    def forward(
        self,
        *,
        route_bev: torch.Tensor | None = None,
        agent_features: torch.Tensor | None = None,
        agent_mask: torch.Tensor | None = None,
        proprio: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        visual_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        token_chunks = []
        mask_chunks = []
        source_tokens: dict[str, torch.Tensor] = {}
        batch = None
        for value in (
            route_bev,
            agent_features,
            proprio,
            context,
            visual_features,
        ):
            if value is not None:
                batch = value.shape[0]
                break
        if batch is None:
            raise ValueError("at least one scene modality is required")
        if route_bev is not None:
            tokens = self.route_encoder(route_bev)
            route_tokens = tokens + self.modality_embedding[0]
            token_chunks.append(route_tokens)
            source_tokens["route"] = route_tokens
            mask_chunks.append(
                torch.ones(
                    tokens.shape[:2], device=tokens.device, dtype=torch.bool
                )
            )
        if agent_features is not None:
            tokens = self.agent_encoder(agent_features)
            if agent_mask is None:
                agent_mask = torch.ones(
                    tokens.shape[:2],
                    device=tokens.device,
                    dtype=torch.bool,
                )
            token_chunks.append(
                tokens + self.modality_embedding[1]
            )
            mask_chunks.append(agent_mask.bool())
        if proprio is not None or context is not None:
            ego_tokens = self.ego_encoder(proprio, context)
            tokens = torch.cat(ego_tokens, dim=1) if ego_tokens else torch.zeros(
                batch, 0, self.d_model, device=self.pool_score.weight.device
            )
            if tokens.shape[1] > 0:
                token_chunks.append(
                    tokens + self.modality_embedding[2]
                )
                mask_chunks.append(
                    torch.ones(
                        tokens.shape[:2],
                        device=tokens.device,
                        dtype=torch.bool,
                    )
                )
        if (
            visual_features is not None
            and self.visual_encoder is not None
        ):
            tokens = self.visual_encoder(visual_features)
            appearance_tokens = tokens + self.modality_embedding[3]
            token_chunks.append(appearance_tokens)
            source_tokens["appearance"] = appearance_tokens
            mask_chunks.append(
                torch.ones(
                    tokens.shape[:2], device=tokens.device, dtype=torch.bool
                )
            )
        if not token_chunks:
            device = self.final_norm.weight.device
            tokens = torch.zeros(batch, 1, self.d_model, device=device)
            mask = torch.ones(batch, 1, device=device, dtype=torch.bool)
        else:
            tokens = torch.cat(token_chunks, dim=1)
            mask = torch.cat(mask_chunks, dim=1)
        for block in self.blocks:
            tokens = block(tokens, self_mask=mask)
        tokens = self.final_norm(tokens)
        logits = self.pool_score(tokens).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=-1)
        pooled = (weights.unsqueeze(-1) * tokens).sum(dim=1)
        return {
            "tokens": tokens,
            "token_mask": mask,
            "pooled": pooled,
            "pool_weights": weights,
            "source_tokens": source_tokens,
        }
