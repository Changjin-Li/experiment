"""Generic neural building blocks for MemWAM."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding followed by an MLP."""

    def __init__(self, d_model: int, frequency_dim: int = 256) -> None:
        super().__init__()
        self.frequency_dim = int(frequency_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.frequency_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        t = timesteps.float().reshape(-1)
        half = self.frequency_dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half, device=t.device, dtype=torch.float32
            )
            / max(half - 1, 1)
        )
        arguments = t[:, None] * frequencies[None]
        embedding = torch.cat(
            [torch.cos(arguments), torch.sin(arguments)], dim=-1
        )
        return self.mlp(embedding)


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention with optional cross key/value tokens."""

    def __init__(
        self, d_model: int, heads: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(
                f"d_model={d_model} not divisible by heads={heads}"
            )
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = self.d_model // self.heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(
            self.d_model, 2 * self.d_model, bias=False
        )
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source = query if key_value is None else key_value
        batch, query_len, _ = query.shape
        key_len = source.shape[1]
        q = (
            self.q_proj(query)
            .view(batch, query_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv = self.kv_proj(source).view(
            batch, key_len, 2, self.heads, self.head_dim
        )
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        mask = None
        if key_mask is not None:
            mask = key_mask.bool()
            if mask.ndim == 2:
                mask = mask[:, None, None, :].expand(
                    batch, self.heads, query_len, key_len
                )
            elif mask.ndim == 3:
                mask = mask[:, None, :, :].expand(
                    batch, self.heads, query_len, key_len
                )
            mask = torch.zeros_like(
                mask, dtype=q.dtype
            ).masked_fill(~mask, float("-inf"))
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(
            batch, query_len, self.d_model
        )
        return self.out_proj(attended)


class ConditionBlock(nn.Module):
    """Transformer block for condition and scene token fusion."""

    def __init__(
        self, d_model: int, heads: int, ffn_dim: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        tokens: torch.Tensor,
        memory_tokens: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        self_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = tokens + self.dropout(
            self.self_attn(
                self.norm_self(tokens),
                key_mask=self_mask,
            )
        )
        if memory_tokens is not None:
            tokens = tokens + self.dropout(
                self.cross_attn(
                    self.norm_cross(tokens),
                    memory_tokens,
                    key_mask=memory_mask,
                )
            )
        tokens = tokens + self.dropout(self.ffn(self.norm_ffn(tokens)))
        return tokens


class AdaLNModulation(nn.Module):
    """Modality-specific adaptive normalization parameters."""

    def __init__(self, d_model: int, hidden: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 9 * d_model),
        )
        nn.init.xavier_uniform_(self.mlp[-1].weight)
        self.mlp[-1].weight.data.mul_(0.05)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self, time_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        values = self.mlp(time_embedding).chunk(9, dim=-1)
        return tuple(value.unsqueeze(1) for value in values)


def _modulate(
    tokens: torch.Tensor,
    norm: nn.LayerNorm,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    return norm(tokens) * (1.0 + scale) + shift


class CoupledFlowBlock(nn.Module):
    """Coupled video/action flow block with memory-conditioned cross-attention."""

    def __init__(
        self,
        d_model: int,
        heads: int,
        ffn_dim: int,
        modulation_hidden: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_sa_video = nn.LayerNorm(d_model)
        self.norm_sa_action = nn.LayerNorm(d_model)
        self.self_attention = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm_ca_video = nn.LayerNorm(d_model)
        self.norm_ca_action = nn.LayerNorm(d_model)
        self.cross_video = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.cross_action = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.norm_ffn_video = nn.LayerNorm(d_model)
        self.norm_ffn_action = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.ada_video = AdaLNModulation(
            d_model, hidden=modulation_hidden
        )
        self.ada_action = AdaLNModulation(
            d_model, hidden=modulation_hidden
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        condition_tokens: torch.Tensor,
        static_condition_tokens: torch.Tensor,
        time_embedding: torch.Tensor,
        condition_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (
            shift_sa_v,
            scale_sa_v,
            gate_sa_v,
            shift_ca_v,
            scale_ca_v,
            gate_ca_v,
            shift_ff_v,
            scale_ff_v,
            gate_ff_v,
        ) = self.ada_video(time_embedding)
        (
            shift_sa_a,
            scale_sa_a,
            gate_sa_a,
            shift_ca_a,
            scale_ca_a,
            gate_ca_a,
            shift_ff_a,
            scale_ff_a,
            gate_ff_a,
        ) = self.ada_action(time_embedding)
        video_len = video_tokens.shape[1]
        video_norm = _modulate(
            video_tokens, self.norm_sa_video, shift_sa_v, scale_sa_v
        )
        action_norm = _modulate(
            action_tokens, self.norm_sa_action, shift_sa_a, scale_sa_a
        )
        joint = torch.cat([video_norm, action_norm], dim=1)
        attended = self.self_attention(joint)
        attended_video, attended_action = attended.split(
            [video_len, action_tokens.shape[1]], dim=1
        )
        video_tokens = video_tokens + gate_sa_v * self.dropout(
            attended_video
        )
        action_tokens = action_tokens + gate_sa_a * self.dropout(
            attended_action
        )
        video_cross = self.cross_video(
            _modulate(
                video_tokens, self.norm_ca_video, shift_ca_v, scale_ca_v
            ),
            static_condition_tokens,
            key_mask=condition_mask,
        )
        action_cross = self.cross_action(
            _modulate(
                action_tokens, self.norm_ca_action, shift_ca_a, scale_ca_a
            ),
            condition_tokens,
            key_mask=condition_mask,
        )
        video_tokens = video_tokens + gate_ca_v * self.dropout(video_cross)
        action_tokens = action_tokens + gate_ca_a * self.dropout(
            action_cross
        )
        video_ff = _modulate(
            video_tokens, self.norm_ffn_video, shift_ff_v, scale_ff_v
        )
        action_ff = _modulate(
            action_tokens, self.norm_ffn_action, shift_ff_a, scale_ff_a
        )
        ffn_tokens = self.ffn(torch.cat([video_ff, action_ff], dim=1))
        ffn_video, ffn_action = ffn_tokens.split(
            [video_len, action_tokens.shape[1]], dim=1
        )
        video_tokens = video_tokens + gate_ff_v * self.dropout(ffn_video)
        action_tokens = action_tokens + gate_ff_a * self.dropout(ffn_action)
        return video_tokens, action_tokens
