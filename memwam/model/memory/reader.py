from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock


class MemoryReader(nn.Module):
    """Retrieve and gate top-k historical memory slots for a scene."""

    def __init__(
        self,
        d_model: int,
        key_dim: int,
        top_k: int = 8,
        heads: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.key_dim = int(key_dim)
        self.top_k = int(top_k)
        self.value_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.similarity_proj = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Linear(2 * d_model, 1)
        self.null_logit = nn.Parameter(torch.zeros(1))
        self.slot_position = nn.Parameter(
            torch.randn(1, self.top_k, d_model) * 0.02
        )
        self.slot_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    d_model,
                    heads,
                    ffn_dim=2 * d_model,
                    dropout=dropout,
                )
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query_keys: torch.Tensor,
        bank_keys: torch.Tensor | None,
        bank_values: torch.Tensor | None,
        bank_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        query = F.normalize(query_keys.float(), dim=-1)
        batch = query.shape[0]
        device = query.device
        if bank_keys is None or bank_values is None or bank_keys.numel() == 0:
            zeros = torch.zeros(
                batch,
                self.top_k,
                query.shape[-1],
                device=device,
                dtype=query.dtype,
            )
            return {
                "tokens": zeros,
                "weights": None,
                "similarities": None,
                "slot_mask": torch.zeros(
                    batch, self.top_k, device=device, dtype=torch.bool
                ),
                "active": torch.zeros(
                    batch, device=device, dtype=torch.bool
                ),
            }
        keys = F.normalize(bank_keys.to(device).float(), dim=-1)
        values = bank_values.to(device).float()
        slots = min(self.top_k, keys.shape[0])
        mask = torch.ones(
            batch,
            keys.shape[0],
            device=device,
            dtype=torch.bool,
        )
        if bank_mask is not None:
            mask = bank_mask.to(device).bool()
            if mask.ndim == 1:
                mask = mask[None, :].expand(batch, -1)
            elif mask.shape[0] == 1 and batch > 1:
                mask = mask.expand(batch, -1)
        similarity = query @ keys.T
        similarity = similarity.masked_fill(~mask, float("-inf"))
        top_similarity, top_index = similarity.topk(slots, dim=-1)
        slot_mask = torch.isfinite(top_similarity)
        gather_index = top_index.clamp_min(0)[:, :, None].expand(
            batch, slots, values.shape[-1]
        )
        slot_values = torch.gather(
            values.unsqueeze(0).expand(batch, -1, -1),
            1,
            gather_index,
        )
        value_norm = slot_values.norm(dim=-1, keepdim=True)
        reliability_features = torch.cat(
            [
                top_similarity.masked_fill(~slot_mask, 0.0).unsqueeze(-1),
                value_norm,
            ],
            dim=-1,
        )
        value_embedding = self.value_proj(slot_values)
        similarity_embedding = self.similarity_proj(
            reliability_features
        )
        tokens = (
            value_embedding
            + similarity_embedding
            + self.slot_position[:, :slots]
        )
        block_mask = slot_mask.clone()
        empty_rows = ~slot_mask.any(dim=-1)
        if bool(empty_rows.any()):
            block_mask[empty_rows] = True
        tokens = self.slot_blocks[0](tokens, self_mask=block_mask)
        tokens = self.out_norm(tokens)
        gate_logits = self.gate(
            torch.cat([tokens, similarity_embedding], dim=-1)
        ).squeeze(-1)
        gate_logits = gate_logits.masked_fill(~slot_mask, float("-inf"))
        null_logit = self.null_logit.expand(batch, 1)
        weights = torch.softmax(
            torch.cat([gate_logits, null_logit], dim=-1), dim=-1
        )[:, :slots]
        reliability = torch.sigmoid(
            gate_logits.masked_fill(~slot_mask, -1e4)
        ) * slot_mask.to(tokens.dtype)
        tokens = tokens * reliability.unsqueeze(-1)
        return {
            "tokens": tokens,
            "weights": weights,
            "similarities": top_similarity.masked_fill(
                ~slot_mask, 0.0
            ),
            "slot_mask": slot_mask,
            "active": slot_mask.any(dim=-1),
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
        self.source_order = ("route", "appearance", "static_meta")
        self.source_embedding = nn.Parameter(
            torch.randn(
                len(self.source_order), d_model
            ) * 0.02
        )
        self.source_gate = nn.Parameter(
            torch.zeros(len(self.source_order))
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
        episodic_mask: torch.Tensor | None = None,
        prototype_tokens: torch.Tensor | None = None,
        static_tokens: torch.Tensor | None = None,
        source_tokens: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = scene_tokens.shape[0]
        chunks = [scene_tokens + self.type_embedding[0]]
        masks = [scene_mask.bool()]
        if episodic_tokens is not None:
            chunks.append(episodic_tokens + self.type_embedding[1])
            if episodic_mask is None:
                episodic_mask = torch.ones(
                    episodic_tokens.shape[:2],
                    device=scene_tokens.device,
                    dtype=torch.bool,
                )
            masks.append(episodic_mask.bool())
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
        if source_tokens:
            for index, name in enumerate(self.source_order):
                tokens = source_tokens.get(name)
                if tokens is None:
                    continue
                gate = torch.sigmoid(self.source_gate[index])
                chunks.append(
                    tokens * gate + self.source_embedding[index]
                )
                masks.append(
                    torch.ones(
                        tokens.shape[:2],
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
            "source_gates": torch.sigmoid(self.source_gate),
        }


