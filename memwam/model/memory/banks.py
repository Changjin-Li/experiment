from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import MultiHeadAttention


class StaticMemoryEncoder(nn.Module):
    """Encode a static route/scene memory latent into tokens."""

    def __init__(
        self,
        d_model: int,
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
            latent_channels,
            d_model,
            kernel_size=(self.patch_t, self.patch_h, self.patch_w),
            stride=(self.patch_t, self.patch_h, self.patch_w),
        )
        self.position = nn.Parameter(
            torch.randn(1, self.num_tokens, d_model) * 0.02
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, memory_latent: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(memory_latent.float())
        tokens = tokens.flatten(2).transpose(1, 2)
        return self.norm(tokens + self.position)


class StaticMetaEncoder(nn.Module):
    """Encode static memory reliability, variance and band fields."""

    def __init__(
        self,
        d_model: int,
        heads: int = 4,
        num_tokens: int = 4,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        band_features: int = 12,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.patch_t = int(patch_t)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.grid_t = int(latent_frames) // self.patch_t
        self.grid_h = int(latent_height) // self.patch_h
        self.grid_w = int(latent_width) // self.patch_w
        num_map_tokens = self.grid_t * self.grid_h * self.grid_w
        self.stem = nn.Conv3d(
            2,
            d_model,
            kernel_size=(self.patch_t, self.patch_h, self.patch_w),
            stride=(self.patch_t, self.patch_h, self.patch_w),
        )
        self.position = nn.Parameter(
            torch.randn(1, num_map_tokens, d_model) * 0.02
        )
        self.band_proj = nn.Sequential(
            nn.LayerNorm(int(band_features)),
            nn.Linear(int(band_features), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.queries = nn.Parameter(
            torch.randn(1, int(num_tokens), d_model) * 0.02
        )
        self.attention = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        reliability: torch.Tensor,
        variance: torch.Tensor,
        band_precision: torch.Tensor,
    ) -> torch.Tensor:
        maps = torch.cat(
            [
                reliability.float().unsqueeze(1),
                variance.float().unsqueeze(1),
            ],
            dim=1,
        )
        tokens = self.stem(maps).flatten(2).transpose(1, 2)
        tokens = tokens + self.position
        band = self.band_proj(
            band_precision.float().reshape(
                band_precision.shape[0], -1
            )
        ).unsqueeze(1)
        tokens = torch.cat([tokens, band], dim=1)
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        pooled = self.attention(queries, tokens)
        return self.norm(queries + pooled)


class MemoryKeyEncoder(nn.Module):
    """Produce normalized scene keys for episodic memory lookup."""

    def __init__(self, d_model: int, key_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, key_dim),
        )

    def forward(self, pooled_scene: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(pooled_scene), dim=-1)


class MemoryValueEncoder(nn.Module):
    """Compress target world/action latent into a memory value vector."""

    def __init__(
        self,
        d_model: int,
        latent_channels: int = 48,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
    ) -> None:
        super().__init__()
        self.video_stem = nn.Conv3d(
            latent_channels,
            d_model,
            kernel_size=(patch_t, patch_h, patch_w),
            stride=(patch_t, patch_h, patch_w),
        )
        self.video_pool = nn.Linear(d_model, 1)
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.action_pool = nn.Linear(d_model, 1)
        self.fuse = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self, video_target: torch.Tensor, action_target: torch.Tensor
    ) -> torch.Tensor:
        video_tokens = self.video_stem(video_target.float())
        video_tokens = video_tokens.flatten(2).transpose(1, 2)
        video_weights = torch.softmax(
            self.video_pool(video_tokens).squeeze(-1), dim=-1
        )
        video_value = (video_weights.unsqueeze(-1) * video_tokens).sum(dim=1)
        action_tokens = self.action_encoder(action_target.float())
        action_weights = torch.softmax(
            self.action_pool(action_tokens).squeeze(-1), dim=-1
        )
        action_value = (
            action_weights.unsqueeze(-1) * action_tokens
        ).sum(dim=1)
        return self.fuse(torch.cat([video_value, action_value], dim=-1))


class PrototypeMemory(nn.Module):
    """Trainable prototype/schema memory with learned slot queries."""

    def __init__(
        self,
        d_model: int,
        count: int = 32,
        heads: int = 4,
        dropout: float = 0.05,
        slots: int = 8,
    ) -> None:
        super().__init__()
        self.count = int(count)
        self.d_model = int(d_model)
        self.slots = int(slots)
        self.prototypes = nn.Parameter(
            torch.randn(self.count, d_model) * 0.02
        )
        self.query_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.scene_pool = nn.Linear(d_model, 1)
        self.slot_queries = nn.Parameter(
            torch.randn(1, self.slots, d_model) * 0.02
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        projected = self.query_proj(scene_tokens)
        pool_logits = self.scene_pool(projected).squeeze(-1)
        if scene_mask is not None:
            pool_logits = pool_logits.masked_fill(
                ~scene_mask.bool(), float("-inf")
            )
        pool_weights = torch.softmax(pool_logits, dim=-1)
        context = (pool_weights.unsqueeze(-1) * projected).sum(dim=1)
        queries = (
            self.slot_queries.expand(scene_tokens.shape[0], -1, -1)
            + context.unsqueeze(1)
        )
        prototypes = F.normalize(self.prototypes, dim=-1)
        logits = queries @ prototypes.T / math.sqrt(float(self.d_model))
        weights = torch.softmax(logits, dim=-1)
        read = weights @ self.prototypes
        read = self.out_norm(read)
        usage = weights.mean(dim=(0, 1))
        uniform = 1.0 / float(self.count)
        balance = (
            usage
            * (usage.clamp_min(1e-8).log() - math.log(uniform))
        ).sum()
        return {
            "tokens": read,
            "weights": weights,
            "assignment": usage,
            "balance_loss": balance,
        }


class EpisodicMemoryBank(nn.Module):
    """Runtime episodic key/value memory bank.

    Keys/values are injectable buffers so the same model can run with a
    prebuilt train-only bank, refreshed keys, or an empty bank for ablations.
    """

    def __init__(self, key_dim: int, value_dim: int) -> None:
        super().__init__()
        self.register_buffer("keys", torch.zeros(0, key_dim), persistent=False)
        self.register_buffer("values", torch.zeros(0, value_dim), persistent=False)
        self.register_buffer(
            "tokens", torch.zeros(0, dtype=torch.long), persistent=False
        )

    def __len__(self) -> int:
        return int(self.keys.shape[0])

    @torch.no_grad()
    def update(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        tokens: torch.Tensor | None = None,
    ) -> None:
        self.keys = keys.detach().float().to(self.keys.device)
        self.values = values.detach().float().to(self.values.device)
        if tokens is None:
            tokens = torch.zeros(
                len(keys), dtype=torch.long, device=self.keys.device
            )
        self.tokens = tokens.detach().long().to(self.keys.device)

    def forward(self, *args, **kwargs):  # pragma: no cover - convenience
        return self.keys, self.values
