"""Memory bank, prototype memory, reader and fusion modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from memwam.arch.blocks import ConditionBlock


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
    """Trainable prototype/schema memory with soft slot assignment."""

    def __init__(
        self,
        d_model: int,
        count: int = 32,
        heads: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.count = int(count)
        self.d_model = int(d_model)
        self.prototypes = nn.Parameter(
            torch.randn(self.count, d_model) * 0.02
        )
        self.query_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self, scene_tokens: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        query = self.query_proj(scene_tokens)
        prototypes = F.normalize(self.prototypes, dim=-1)
        logits = query @ prototypes.T / math.sqrt(float(self.d_model))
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


class MemoryReader(nn.Module):
    """Cross-attend scene tokens to an episodic memory bank."""

    def __init__(
        self, d_model: int, key_dim: int, dropout: float = 0.05
    ) -> None:
        super().__init__()
        self.query_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.temperature = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        scene_tokens: torch.Tensor,
        bank_keys: torch.Tensor | None,
        bank_values: torch.Tensor | None,
        bank_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if bank_keys is None or bank_values is None or bank_keys.numel() == 0:
            zeros = torch.zeros_like(scene_tokens)
            return {
                "tokens": zeros,
                "weights": None,
                "active": torch.zeros(
                    scene_tokens.shape[0],
                    device=scene_tokens.device,
                    dtype=torch.bool,
                ),
            }
        query = self.query_proj(scene_tokens)
        keys = F.normalize(bank_keys.to(query.device), dim=-1)
        values = bank_values.to(query.device)
        temperature = F.softplus(self.temperature).clamp_min(0.01)
        logits = (query @ keys.T) / temperature
        batch = scene_tokens.shape[0]
        mask = torch.ones(
            batch,
            keys.shape[0],
            device=query.device,
            dtype=torch.bool,
        )
        if bank_mask is not None:
            mask = bank_mask.to(query.device).bool()
            if mask.ndim == 1:
                mask = mask[None, :].expand(batch, -1)
            elif mask.shape[0] == 1 and batch > 1:
                mask = mask.expand(batch, -1)
        valid_any = mask.any(dim=-1)
        logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
        has_valid = valid_any[:, None, None]
        safe_logits = torch.where(
            valid_any[:, None, None],
            logits,
            torch.zeros_like(logits),
        )
        weights = torch.softmax(safe_logits, dim=-1)
        weights = weights * has_valid
        read = weights @ values
        return {
            "tokens": read,
            "weights": weights,
            "active": valid_any,
        }


class MemoryFusionTransformer(nn.Module):
    """Fuse scene, episodic, prototype and static tokens into memory tokens."""

    def __init__(
        self,
        d_model: int,
        heads: int = 4,
        layers: int = 2,
        num_memory_tokens: int = 8,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_memory_tokens = int(num_memory_tokens)
        self.type_embedding = nn.Parameter(
            torch.randn(4, d_model) * 0.02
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
        self.memory_queries = nn.Parameter(
            torch.randn(1, self.num_memory_tokens, d_model) * 0.02
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.memory_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=max(int(layers), 1)
        )
        self.memory_norm = nn.LayerNorm(d_model)
        self.scene_update = ConditionBlock(
            d_model, heads, ffn_dim=2 * d_model, dropout=dropout
        )

    def forward(
        self,
        scene_tokens: torch.Tensor,
        scene_mask: torch.Tensor,
        episodic_tokens: torch.Tensor | None = None,
        prototype_tokens: torch.Tensor | None = None,
        static_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = scene_tokens.shape[0]
        chunks = [scene_tokens + self.type_embedding[0]]
        masks = [scene_mask.bool()]
        if episodic_tokens is not None:
            chunks.append(episodic_tokens + self.type_embedding[1])
            masks.append(
                torch.ones(
                    episodic_tokens.shape[:2],
                    device=scene_tokens.device,
                    dtype=torch.bool,
                )
            )
        if prototype_tokens is not None:
            chunks.append(prototype_tokens + self.type_embedding[2])
            masks.append(
                torch.ones(
                    prototype_tokens.shape[:2],
                    device=scene_tokens.device,
                    dtype=torch.bool,
                )
            )
        if static_tokens is not None:
            chunks.append(static_tokens + self.type_embedding[3])
            masks.append(
                torch.ones(
                    static_tokens.shape[:2],
                    device=scene_tokens.device,
                    dtype=torch.bool,
                )
            )
        fused = torch.cat(chunks, dim=1)
        fused_mask = torch.cat(masks, dim=1)
        for block in self.blocks:
            fused = block(fused, self_mask=fused_mask)
        queries = self.memory_queries.expand(batch, -1, -1)
        memory = self.memory_decoder(
            queries,
            fused,
            memory_key_padding_mask=~fused_mask,
        )
        memory = self.memory_norm(memory)
        updated_scene = self.scene_update(
            scene_tokens,
            memory_tokens=memory,
            memory_mask=torch.ones(
                memory.shape[:2],
                device=scene_tokens.device,
                dtype=torch.bool,
            ),
        )
        return {
            "scene_tokens": updated_scene,
            "memory_tokens": memory,
            "fused_tokens": fused,
            "fused_mask": fused_mask,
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
