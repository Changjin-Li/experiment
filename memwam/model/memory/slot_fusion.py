"""Competitive slot-attention fusion preserving structured memory slots."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import MultiHeadAttention


class CompetitiveSlotAttention(nn.Module):
    """Iterative slot attention over structured tokens without entry pooling."""

    def __init__(
        self,
        d_model: int = 96,
        heads: int = 4,
        num_slots: int = 108,
        rounds: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.num_slots = int(num_slots)
        self.rounds = int(rounds)
        self.slot_init = nn.Parameter(
            torch.randn(1, self.num_slots, self.d_model) * 0.02
        )
        self.query = nn.Linear(self.d_model, self.d_model)
        self.key = nn.Linear(self.d_model, self.d_model)
        self.value = nn.Linear(self.d_model, self.d_model)
        self.gru = nn.GRUCell(self.d_model, self.d_model)
        self.norm = nn.LayerNorm(self.d_model)
        self.mlp = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_model, self.d_model),
        )
        self.self_attention = MultiHeadAttention(
            self.d_model, self.heads, dropout=dropout
        )

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, token_count, d_model = tokens.shape
        if slots is None:
            slots = self.slot_init.expand(batch, -1, -1)
        head_dim = self.d_model // self.heads
        mask = token_mask.bool() if token_mask is not None else None
        for _ in range(max(self.rounds, 1)):
            q = self.query(slots).view(
                batch, -1, self.heads, head_dim
            ).permute(0, 2, 1, 3)
            k = self.key(tokens).view(
                batch, token_count, self.heads, head_dim
            ).permute(0, 2, 1, 3)
            v = self.value(tokens).view(
                batch, token_count, self.heads, head_dim
            ).permute(0, 2, 1, 3)
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
            logits = torch.einsum("bhld,bhtd->bhlt", q, k)
            logits = logits * (head_dim ** -0.5)
            attention = torch.softmax(logits, dim=2)
            if mask is not None:
                attention = attention * mask[:, None, None, :].to(
                    attention.dtype
                )
            attention = attention / attention.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-6)
            updates = torch.einsum(
                "bhlt,bhtd->bhld", attention, v
            )
            updates = updates.permute(0, 2, 1, 3).reshape(
                batch, self.num_slots if slots is None else slots.shape[1], d_model
            )
            slots = self.gru(
                updates.reshape(-1, d_model),
                slots.reshape(-1, d_model),
            ).reshape(batch, -1, d_model)
            slots = slots + self.mlp(self.norm(slots))
            slots = slots + self.self_attention(self.norm(slots))
        return slots
