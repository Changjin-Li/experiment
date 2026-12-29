from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock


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


