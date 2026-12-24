"""Memory-conditioned multi-hypothesis trajectory transformer."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attended = attended.transpose(1, 2).reshape(batch, seq_len, self.hidden_dim)
        return self.out(attended)


class CrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.kv_proj = nn.Linear(hidden_dim, 2 * hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch, seq_q, _ = query.shape
        seq_k = context.shape[1]
        q = (
            self.q_proj(query)
            .view(batch, seq_q, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        kv = self.kv_proj(context).view(batch, seq_k, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attended = attended.transpose(1, 2).reshape(batch, seq_q, self.hidden_dim)
        return self.out(attended)


class EncoderBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.attn = SelfAttention(hidden_dim, num_heads)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.self_attn = SelfAttention(hidden_dim, num_heads)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.cross_attn = CrossAttention(hidden_dim, num_heads)
        self.norm3 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        x = x + self.cross_attn(self.norm2(x), memory)
        x = x + self.ffn(self.norm3(x))
        return x


class MemoryTrajectoryTransformer(nn.Module):
    """Structured video-memory encoder + multi-hypothesis trajectory decoder."""

    def __init__(
        self,
        *,
        hidden_dim: int = 1024,
        encoder_blocks: int = 8,
        decoder_blocks: int = 2,
        num_heads: int = 16,
        ffn_dim: int = 4096,
        num_modes: int = 4,
        num_waypoints: int = 8,
        num_grid_tokens: int = 72,
        num_prior_tokens: int = 8,
        max_dx: float = 3.0,
        max_dy: float = 1.0,
        max_dyaw: float = 0.2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.encoder_blocks = int(encoder_blocks)
        self.decoder_blocks = int(decoder_blocks)
        self.num_heads = int(num_heads)
        self.ffn_dim = int(ffn_dim)
        self.num_modes = int(num_modes)
        self.num_waypoints = int(num_waypoints)
        self.num_grid_tokens = int(num_grid_tokens)
        self.num_prior_tokens = int(num_prior_tokens)
        self.max_dx = float(max_dx)
        self.max_dy = float(max_dy)
        self.max_dyaw = float(max_dyaw)
        self.dropout = float(dropout)

        self.video_in = nn.Sequential(
            nn.Linear(97, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.video_pos = nn.Parameter(
            torch.randn(1, self.num_grid_tokens, hidden_dim) * 0.02
        )
        self.meta_in = nn.Linear(71, hidden_dim)
        self.meta_pos = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.prior_in = nn.Sequential(
            nn.Linear(4, 256),
            nn.GELU(approximate="tanh"),
            nn.Linear(256, hidden_dim),
        )
        self.prior_pos = nn.Parameter(
            torch.randn(1, self.num_prior_tokens, hidden_dim) * 0.02
        )
        self.reliability_in = nn.Sequential(
            nn.Linear(5, 128),
            nn.GELU(approximate="tanh"),
            nn.Linear(128, hidden_dim),
        )
        self.reliability_pos = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.type_embedding = nn.Parameter(torch.randn(6, hidden_dim) * 0.02)
        self.base_in = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(approximate="tanh"),
            nn.Linear(128, hidden_dim),
        )
        self.base_pos = nn.Parameter(
            torch.randn(1, self.num_waypoints, hidden_dim) * 0.02
        )
        self.mode_queries = nn.Parameter(
            torch.randn(1, self.num_modes, hidden_dim) * 0.02
        )
        self.memory_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.encoder = nn.ModuleList(
            [
                EncoderBlock(hidden_dim, num_heads, ffn_dim)
                for _ in range(self.encoder_blocks)
            ]
        )
        self.memory_final_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.decoder = nn.ModuleList(
            [
                DecoderBlock(hidden_dim, num_heads, ffn_dim)
                for _ in range(self.decoder_blocks)
            ]
        )
        self.decoder_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.delta_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, self.num_waypoints * 3),
        )
        self.logvar_head = nn.Linear(hidden_dim, self.num_waypoints)
        self.score_head = nn.Linear(hidden_dim, 1)
        self.gate_head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.delta_head[2].weight)
        self.delta_head[2].weight.data.mul_(0.01)
        nn.init.zeros_(self.delta_head[2].bias)
        for module in (
            self.video_in[0],
            self.video_in[2],
            self.meta_in,
            self.prior_in[0],
            self.prior_in[2],
            self.reliability_in[0],
            self.reliability_in[2],
            self.base_in[0],
            self.base_in[2],
            self.delta_head[0],
            self.score_head,
            self.gate_head,
        ):
            if hasattr(module, "weight"):
                nn.init.xavier_uniform_(module.weight)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)
        self._memory_tokens = 0

    def config(self) -> Dict[str, object]:
        return {
            "hidden_dim": self.hidden_dim,
            "encoder_blocks": self.encoder_blocks,
            "decoder_blocks": self.decoder_blocks,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "num_modes": self.num_modes,
            "num_waypoints": self.num_waypoints,
            "num_grid_tokens": self.num_grid_tokens,
            "num_prior_tokens": self.num_prior_tokens,
            "max_dx": self.max_dx,
            "max_dy": self.max_dy,
            "max_dyaw": self.max_dyaw,
            "dropout": self.dropout,
        }

    def memory_tokens_from_inputs(
        self,
        video_tokens: torch.Tensor,
        meta_features: torch.Tensor,
        prior_tokens: torch.Tensor,
        reliability_stats: torch.Tensor,
    ) -> torch.Tensor:
        dtype = self.video_in[0].weight.dtype
        batch = video_tokens.shape[0]
        video = self.video_in(video_tokens.to(dtype=dtype))
        video = video + self.video_pos.to(dtype=video.dtype)
        video = video + self.type_embedding[0].to(dtype=video.dtype)
        meta = self.meta_in(meta_features.to(dtype=dtype)).unsqueeze(1)
        meta = (
            meta
            + self.meta_pos.to(dtype=meta.dtype)
            + self.type_embedding[1].to(dtype=meta.dtype)
        )
        prior = self.prior_in(prior_tokens.to(dtype=dtype))
        prior = prior + self.prior_pos.to(dtype=prior.dtype)
        prior = prior + self.type_embedding[2].to(dtype=prior.dtype)
        reliability = self.reliability_in(reliability_stats.to(dtype=dtype)).unsqueeze(
            1
        )
        reliability = (
            reliability
            + self.reliability_pos.to(dtype=reliability.dtype)
            + self.type_embedding[3].to(dtype=reliability.dtype)
        )
        memory = torch.cat([video, meta, prior, reliability], dim=1)
        memory = self.memory_norm(memory)
        for block in self.encoder:
            memory = block(memory)
        memory = self.memory_final_norm(memory)
        self._memory_tokens = int(memory.shape[1])
        return memory

    def forward(
        self,
        video_tokens: torch.Tensor,
        meta_features: torch.Tensor,
        prior_tokens: torch.Tensor,
        reliability_stats: torch.Tensor,
        base_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        memory = self.memory_tokens_from_inputs(
            video_tokens, meta_features, prior_tokens, reliability_stats
        )
        dtype = memory.dtype
        batch = memory.shape[0]
        base = self.base_in(base_norm.to(dtype=dtype))
        base = (
            base
            + self.base_pos.to(dtype=base.dtype)
            + self.type_embedding[4].to(dtype=base.dtype)
        )
        queries = self.mode_queries.to(dtype=dtype).expand(batch, -1, -1)
        queries = queries + self.type_embedding[5].to(dtype=queries.dtype)
        tokens = torch.cat([base, queries], dim=1)
        for block in self.decoder:
            tokens = block(tokens, memory)
        tokens = self.decoder_norm(tokens)
        mode_tokens = tokens[:, self.num_waypoints :, :]
        raw_delta = self.delta_head(mode_tokens).view(
            batch, self.num_modes, self.num_waypoints, 3
        )
        delta = torch.stack(
            [
                self.max_dx * torch.tanh(raw_delta[..., 0]),
                self.max_dy * torch.tanh(raw_delta[..., 1]),
                self.max_dyaw * torch.tanh(raw_delta[..., 2]),
            ],
            dim=-1,
        )
        logvar = self.logvar_head(mode_tokens).clamp(-8.0, 4.0)
        mode_logits = self.score_head(mode_tokens).squeeze(-1)
        gate_logits = self.gate_head(mode_tokens).squeeze(-1)
        reliability_gate = torch.sigmoid(gate_logits)
        return {
            "delta_phys": delta,
            "logvar": logvar,
            "mode_logits": mode_logits,
            "gate_logits": gate_logits,
            "reliability_gate": reliability_gate,
            "memory_summary": memory.float().mean(dim=1),
            "memory_tokens": memory.float(),
        }


def trajectory_loss(
    outputs: Dict[str, torch.Tensor],
    *,
    base_phys: torch.Tensor,
    target_phys: torch.Tensor,
    logvar_weight: float = 0.1,
    anchor_weight: float = 0.002,
) -> Dict[str, torch.Tensor]:
    delta = outputs["delta_phys"].float()
    logvar = outputs["logvar"].float()
    mode_logits = outputs["mode_logits"].float()
    base_phys = base_phys.float()
    target_phys = target_phys.float()
    batch = delta.shape[0]
    candidates = base_phys.unsqueeze(1) + delta
    xy_error = (candidates[..., :2] - target_phys.unsqueeze(1)[..., :2]).norm(dim=-1)
    heading_error = (candidates[..., 2] - target_phys.unsqueeze(1)[..., 2]).abs()
    ade = xy_error.mean(dim=-1)
    fde = xy_error[..., -1]
    heading_mean = heading_error.mean(dim=-1)
    best = ade.argmin(dim=-1)
    row = torch.arange(batch, device=ade.device)
    best_ade = ade[row, best]
    best_fde = fde[row, best]
    best_heading = heading_mean[row, best]
    loss_best = best_ade + 0.5 * best_fde + 0.5 * best_heading
    loss_mode = F.cross_entropy(mode_logits, best.detach())
    best_xy = xy_error[row, best]
    best_logvar = logvar[row, best]
    loss_nll = 0.5 * (best_logvar + best_xy.pow(2) * torch.exp(-best_logvar)).mean()
    loss_anchor = delta.pow(2).mean()
    base_ade = (base_phys[..., :2] - target_phys[..., :2]).norm(dim=-1).mean(-1)
    gate_logits = outputs["gate_logits"].float()
    gate_target = (ade < base_ade[:, None]).float()
    loss_gate = F.binary_cross_entropy_with_logits(gate_logits, gate_target)
    total = (
        loss_best.mean()
        + 0.05 * loss_mode
        + 0.05 * loss_gate
        + logvar_weight * loss_nll
        + anchor_weight * loss_anchor
    )
    return {
        "loss": total,
        "best_ade": best_ade.mean().detach(),
        "best_fde": best_fde.mean().detach(),
        "heading": best_heading.mean().detach(),
        "mode_loss": loss_mode.detach(),
        "gate_loss": loss_gate.detach(),
        "base_ade": base_ade.mean(),
    }
