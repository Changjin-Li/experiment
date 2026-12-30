"""Static structure prototype memory for fast video rollout."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention
from .assignment import sinkhorn_assign


class StaticPatchEncoder(nn.Module):
    """Encode a static multi-frame latent into structured spatial tokens."""

    def __init__(
        self,
        d_model: int = 128,
        latent_channels: int = 48,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
    ) -> None:
        super().__init__()
        self.patch_t = int(patch_t)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.grid_t = int(latent_frames) // self.patch_t
        self.grid_h = int(latent_height) // self.patch_h
        self.grid_w = int(latent_width) // self.patch_w
        self.num_tokens = self.grid_t * self.grid_h * self.grid_w
        self.stem = nn.Conv3d(
            int(latent_channels),
            d_model,
            kernel_size=(self.patch_t, self.patch_h, self.patch_w),
            stride=(self.patch_t, self.patch_h, self.patch_w),
        )
        self.position = nn.Parameter(
            torch.randn(1, self.num_tokens, d_model) * 0.02
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, static_latent: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(static_latent.float())
        tokens = tokens.flatten(2).transpose(1, 2)
        return self.norm(tokens + self.position)


class RouteTokenEncoder(nn.Module):
    """Encode route BEV into route geometry tokens."""

    def __init__(
        self,
        d_model: int = 128,
        in_channels: int = 8,
        patch_size: int = 8,
        grid_size: int = 32,
    ) -> None:
        super().__init__()
        self.patch = nn.Conv2d(
            int(in_channels),
            d_model,
            kernel_size=int(patch_size),
            stride=int(patch_size),
        )
        grid = int(grid_size) // int(patch_size)
        self.num_tokens = grid * grid
        self.position = nn.Parameter(
            torch.randn(1, self.num_tokens, d_model) * 0.02
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, route_bev: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(route_bev.float())
        tokens = tokens.flatten(2).transpose(1, 2)
        return self.norm(tokens + self.position)


class StaticStructureEncoder(nn.Module):
    """Produce structured static tokens and a behavior-oriented query key."""

    def __init__(
        self,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        latent_channels: int = 48,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        key_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim or d_model)
        self.static_encoder = StaticPatchEncoder(
            d_model,
            latent_channels=latent_channels,
            patch_t=patch_t,
            patch_h=patch_h,
            patch_w=patch_w,
            latent_frames=latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
        )
        self.route_encoder = RouteTokenEncoder(
            d_model,
            in_channels=route_in_channels,
            patch_size=route_patch_size,
        )
        self.num_tokens = self.static_encoder.num_tokens
        self.type_embedding = nn.Parameter(
            torch.randn(2, d_model) * 0.02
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
            nn.Linear(d_model, self.key_dim),
        )

    def forward(
        self,
        static_latent: torch.Tensor,
        route_bev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        static_tokens = self.static_encoder(static_latent)
        route_tokens = self.route_encoder(route_bev)
        tokens = torch.cat(
            [
                static_tokens + self.type_embedding[0],
                route_tokens + self.type_embedding[1],
            ],
            dim=1,
        )
        tokens = self.fuse(tokens)
        query = self.pool_query.expand(tokens.shape[0], -1, -1)
        pooled = self.pool_attend(query, tokens).squeeze(1)
        key = F.normalize(self.key_mlp(pooled), dim=-1)
        return static_tokens, key


class StaticLatentDecoder(nn.Module):
    """Decode structured static tokens back to a canonical static latent."""

    def __init__(
        self,
        d_model: int = 128,
        latent_channels: int = 48,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.patch_t = int(patch_t)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.grid_t = int(latent_frames) // self.patch_t
        self.grid_h = int(latent_height) // self.patch_h
        self.grid_w = int(latent_width) // self.patch_w
        self.hidden = max(int(d_model) // 2, 32)
        self.deconv = nn.ConvTranspose3d(
            int(d_model),
            self.hidden,
            kernel_size=(self.patch_t, self.patch_h, self.patch_w),
            stride=(self.patch_t, self.patch_h, self.patch_w),
        )
        self.head = nn.Sequential(
            nn.Conv3d(self.hidden, self.hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(self.hidden, self.latent_channels, 3, padding=1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, count, d_model = tokens.shape
        grid = (
            tokens.transpose(1, 2)
            .reshape(
                batch,
                d_model,
                self.grid_t,
                self.grid_h,
                self.grid_w,
            )
        )
        return self.head(self.deconv(grid))


class StaticStructurePrototypeMemory(nn.Module):
    """Learn compact route/static prototypes and balanced assignments."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        num_prototypes: int = 256,
        sinkhorn_iterations: int = 3,
        temperature: float = 0.1,
        latent_channels: int = 48,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
        self.num_prototypes = int(num_prototypes)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.encoder = StaticStructureEncoder(
            d_model=d_model,
            heads=heads,
            dropout=dropout,
            latent_channels=latent_channels,
            patch_t=patch_t,
            patch_h=patch_h,
            patch_w=patch_w,
            latent_frames=latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            route_in_channels=route_in_channels,
            route_patch_size=route_patch_size,
            key_dim=key_dim,
        )
        self.num_static_tokens = self.encoder.num_tokens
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
        self.prototype_tokens = nn.Parameter(
            torch.randn(
                self.num_prototypes,
                self.num_static_tokens,
                self.d_model,
            )
            * 0.02
        )
        self.prototype_keys = nn.Parameter(
            F.normalize(
                torch.randn(self.num_prototypes, self.key_dim), dim=-1
            )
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
        static_latent: torch.Tensor,
        route_bev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        tokens, keys = self.encoder(static_latent, route_bev)
        assignment = self.assign(keys)
        reconstructed_tokens = torch.einsum(
            "bp,pnd->bnd", assignment, self.prototype_tokens
        )
        reconstructed_latent = self.decoder(reconstructed_tokens)
        return {
            "tokens": tokens,
            "keys": keys,
            "assignment": assignment,
            "reconstructed_tokens": reconstructed_tokens,
            "reconstructed_latent": reconstructed_latent,
            "usage": assignment.mean(dim=0),
        }

    @torch.no_grad()
    def prototype_latents(self) -> torch.Tensor:
        return self.decoder(self.prototype_tokens)
