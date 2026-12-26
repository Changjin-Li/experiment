"""Building blocks for the MAC-Flow coupled video-action flow prior."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class TimestepEmbedder(nn.Module):
    """Sinusoidal flow-time embedding followed by a two-layer MLP."""

    def __init__(self, d_model: int, frequency_dim: int = 256) -> None:
        super().__init__()
        self.frequency_dim = int(frequency_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.frequency_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        t = timesteps.float().view(-1)
        half = self.frequency_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = (t * 1000.0)[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding)


class _Attention(nn.Module):
    """Multi-head scaled dot-product attention with optional cross KV."""

    def __init__(self, d_model: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by heads={heads}")
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = self.d_model // self.heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kv_source = query if key_value is None else key_value
        batch, seq_q, _ = query.shape
        seq_k = kv_source.shape[1]
        q = (
            self.q_proj(query)
            .view(batch, seq_q, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv = self.kv_proj(kv_source).view(
            batch, seq_k, 2, self.heads, self.head_dim
        )
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        mask = None
        if attention_mask is not None:
            mask = attention_mask.to(device=q.device)
            if mask.dtype == torch.bool:
                mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(
                    ~mask, float("-inf")
                )
            else:
                mask = mask.to(dtype=q.dtype)
            if mask.ndim == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.ndim == 3:
                mask = mask.unsqueeze(1)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, seq_q, self.d_model)
        return self.out_proj(attended)


class AdaLNModulation(nn.Module):
    """Per-modality AdaLN parameters for self-attn, cross-attn and FFN."""

    def __init__(self, d_model: int, hidden: int = 256) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 9 * self.d_model),
        )
        nn.init.xavier_uniform_(self.mlp[-1].weight)
        self.mlp[-1].weight.data.mul_(0.05)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, time_embedding: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outputs = self.mlp(time_embedding).chunk(9, dim=-1)
        shift_sa, scale_sa, gate_sa = outputs[0:3]
        shift_ca, scale_ca, gate_ca = outputs[3:6]
        shift_ff, scale_ff, gate_ff = outputs[6:9]
        return (
            shift_sa.unsqueeze(1),
            scale_sa.unsqueeze(1),
            gate_sa.unsqueeze(1),
            shift_ca.unsqueeze(1),
            scale_ca.unsqueeze(1),
            gate_ca.unsqueeze(1),
            shift_ff.unsqueeze(1),
            scale_ff.unsqueeze(1),
            gate_ff.unsqueeze(1),
        )


def _modulate(
    tokens: torch.Tensor, norm: nn.LayerNorm, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return norm(tokens) * (1.0 + scale) + shift


class ConditionBlock(nn.Module):
    """Self-attention transformer block for memory/geometry condition tokens."""

    def __init__(
        self, d_model: int, heads: int, ffn_dim: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(d_model)
        self.attention = _Attention(d_model, heads, dropout=dropout)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self, tokens: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        tokens = tokens + self.dropout(
            self.attention(self.norm_attention(tokens), attention_mask=attention_mask)
        )
        tokens = tokens + self.dropout(self.ffn(self.norm_ffn(tokens)))
        return tokens


class CoupledFlowBlock(nn.Module):
    """Joint video/action flow block with isolated conditional attention.

    Joint latent self-attention still couples video and action tokens, while
    conditional cross-attention is modality-isolated: video queries attend only
    to the static condition bank (memory, current frame, reliability bands) and
    action queries attend to the full bank including trajectory/dynamic tokens.
    """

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
        self.self_attention = _Attention(d_model, heads, dropout=dropout)
        self.norm_ca_video = nn.LayerNorm(d_model)
        self.norm_ca_action = nn.LayerNorm(d_model)
        self.cross_attention_video = _Attention(d_model, heads, dropout=dropout)
        self.cross_attention_action = _Attention(d_model, heads, dropout=dropout)
        self.norm_ffn_video = nn.LayerNorm(d_model)
        self.norm_ffn_action = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.ada_video = AdaLNModulation(d_model, hidden=modulation_hidden)
        self.ada_action = AdaLNModulation(d_model, hidden=modulation_hidden)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        condition_tokens: torch.Tensor,
        static_condition_tokens: torch.Tensor,
        time_embedding: torch.Tensor,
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
        video_tokens = video_tokens + gate_sa_v * self.dropout(attended_video)
        action_tokens = action_tokens + gate_sa_a * self.dropout(attended_action)

        video_cross_q = _modulate(
            video_tokens, self.norm_ca_video, shift_ca_v, scale_ca_v
        )
        action_cross_q = _modulate(
            action_tokens, self.norm_ca_action, shift_ca_a, scale_ca_a
        )
        cross_video = self.cross_attention_video(
            video_cross_q, static_condition_tokens
        )
        cross_action = self.cross_attention_action(action_cross_q, condition_tokens)
        video_tokens = video_tokens + gate_ca_v * self.dropout(cross_video)
        action_tokens = action_tokens + gate_ca_a * self.dropout(cross_action)

        video_ff = _modulate(
            video_tokens, self.norm_ffn_video, shift_ff_v, scale_ff_v
        )
        action_ff = _modulate(
            action_tokens, self.norm_ffn_action, shift_ff_a, scale_ff_a
        )
        ffn_out = self.ffn(torch.cat([video_ff, action_ff], dim=1))
        ffn_video, ffn_action = ffn_out.split(
            [video_len, action_tokens.shape[1]], dim=1
        )
        video_tokens = video_tokens + gate_ff_v * self.dropout(ffn_video)
        action_tokens = action_tokens + gate_ff_a * self.dropout(ffn_action)
        return video_tokens, action_tokens
