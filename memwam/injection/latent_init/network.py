"""Coupled video/action memory latent initializer.

The initializer replaces the independent scalar-beta heuristics on the two
SimWAM branches with a shared posterior-driven initialization module:

1. the video posterior encoder anchors the retimed, reliability- and
   precision-weighted memory clip on the current frame, predicts a bounded
   low-rank correction and Wiener-style per-band gains, and applies a spectral
   residual update around the current-frame anchor;
2. the action posterior encoder fuses the route prior with a current-ego
   kinematic anchor according to per-step precision;
3. a bidirectional token fusion stack lets video memory tokens and action
   horizon tokens exchange information (video <-> action), then predicts
   coupled corrections, branch gates and a shared joint memory confidence;
4. both branches start rectified flow at ``sigma0 = 1 - beta`` with
   ``x_sigma0 = (1 - sigma0) * prior + sigma0 * noise`` and share the joint
   confidence in their branch-wise memory weights.  With ``active = 0`` the
   initializer reproduces pure-noise initialization exactly.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from memwam.injection.adapter import retime_latent
from memwam.injection.spectral import (
    apply_band_filter,
    band_relative_mse,
    radial_band_masks,
)

DEFAULT_VIDEO_STATS_DIM = 8
DEFAULT_ACTION_STATS_DIM = 6


def _expand_batch_map(
    value: Optional[torch.Tensor],
    batch: int,
    shape: Tuple[int, ...],
    device: torch.device,
    default: float,
) -> torch.Tensor:
    if value is None:
        return torch.full((batch,) + shape, float(default), device=device, dtype=torch.float32)
    tensor = value.float().to(device=device)
    if tensor.ndim == len(shape):
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != len(shape) + 1 or tuple(tensor.shape[1:]) != shape:
        raise ValueError(
            f"map shape {tuple(tensor.shape)} incompatible with expected "
            f"{(batch,) + shape}"
        )
    if tensor.shape[0] == 1 and batch > 1:
        tensor = tensor.expand(batch, *([-1] * len(shape)))
    if tensor.shape[0] != batch:
        raise ValueError(f"map batch {tensor.shape[0]} != batch {batch}")
    return torch.nan_to_num(
        tensor, nan=float(default), posinf=float(default), neginf=0.0
    )


def spectral_band_support(
    latent: torch.Tensor,
    reliability: torch.Tensor,
    bands: int,
    masks: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch counterpart of the NumPy per-band reliability summary."""
    batch, _, frames, height, width = latent.shape
    if masks is None:
        masks = radial_band_masks(height, width, int(bands), latent.device)
    spectrum = torch.fft.rfft2(latent.float(), dim=(-2, -1), norm="ortho")
    rel = reliability.float()
    support_values = []
    energy_values = []
    for band in range(int(bands)):
        band_image = torch.fft.irfft2(
            spectrum * masks[band],
            s=(height, width),
            dim=(-2, -1),
            norm="ortho",
        )
        power = band_image.pow(2).mean(dim=1)
        total = power.sum(dim=(-2, -1)).clamp_min(1e-6)
        support = (power * rel).sum(dim=(-2, -1)) / total
        support_values.append(support)
        energy_values.append(power.mean(dim=(-2, -1)))
    return torch.stack(support_values, dim=1), torch.stack(energy_values, dim=1)


class VideoPosteriorEncoder(nn.Module):
    """Encode the video memory posterior into a prior and structured tokens."""

    def __init__(
        self,
        *,
        context_dim: int = 9,
        latent_channels: int = 48,
        latent_frames: int = 3,
        bands: int = 4,
        inner_hidden: int = 128,
        token_dim: int = 256,
        rank: int = 8,
        grid: Tuple[int, int] = (4, 6),
        spatial_gains: int = 1,
        dropout: float = 0.0,
        band_prior_end: float = 1.5,
        context_scale_values: Optional[Tuple[float, ...]] = None,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.bands = int(bands)
        self.inner_hidden = int(inner_hidden)
        self.token_dim = int(token_dim)
        self.rank = int(rank)
        self.grid = (int(grid[0]), int(grid[1]))
        self.spatial_gains = int(spatial_gains)
        self.dropout_rate = float(dropout)
        if context_scale_values is None and self.context_dim == 9:
            context_scale = torch.tensor(
                [0.5, 0.8, 0.6, 0.7, 12.0, 0.9, 0.5, 0.02, 1.0],
                dtype=torch.float32,
            )
        else:
            context_scale = torch.ones(self.context_dim, dtype=torch.float32)
        self.register_buffer("context_scale", context_scale, persistent=False)
        self.context_net = nn.Sequential(
            nn.Linear(self.context_dim, self.inner_hidden),
            nn.GELU(),
            nn.Linear(self.inner_hidden, self.inner_hidden),
            nn.GELU(),
        )
        self.reliability_proj = nn.Linear(6, self.inner_hidden)
        self.frame_proj = nn.Linear(4, self.inner_hidden)
        self.gain_head = nn.Linear(self.inner_hidden, self.bands)
        self.spatial_gain_head = (
            nn.Linear(
                self.inner_hidden,
                self.bands * self.grid[0] * self.grid[1],
            )
            if self.spatial_gains
            else None
        )
        if self.spatial_gain_head is not None:
            nn.init.zeros_(self.spatial_gain_head.weight)
            nn.init.zeros_(self.spatial_gain_head.bias)
        self.band_physics_scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer(
            "band_prior",
            torch.linspace(float(band_prior_end), -float(band_prior_end), self.bands),
        )
        pooled_dim = (
            self.latent_channels
            * self.latent_frames
            * self.grid[0]
            * self.grid[1]
        )
        self.residual_fc1 = nn.Linear(pooled_dim + self.inner_hidden, self.inner_hidden)
        self.residual_fc2 = nn.Linear(
            self.inner_hidden, self.rank * self.latent_frames * self.grid[0] * self.grid[1]
        )
        self.to_channels = nn.Conv3d(self.rank, self.latent_channels, kernel_size=1)
        self.residual_scale = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.to_channels.weight)
        nn.init.zeros_(self.to_channels.bias)
        nn.init.zeros_(self.residual_fc2.weight)
        nn.init.zeros_(self.residual_fc2.bias)

        self.grid_token_proj = nn.Linear(
            self.latent_channels + 2, self.token_dim
        )
        self.grid_pos_embedding = nn.Parameter(
            torch.randn(
                1,
                self.latent_frames * self.grid[0] * self.grid[1],
                self.token_dim,
            )
            * 0.02
        )
        self.band_token_proj = nn.Sequential(
            nn.Linear(4, self.inner_hidden),
            nn.GELU(),
            nn.Linear(self.inner_hidden, self.token_dim),
        )
        self.band_pos_embedding = nn.Parameter(
            torch.randn(1, self.bands * self.latent_frames, self.token_dim) * 0.02
        )
        self.register_buffer(
            "band_token_ids",
            torch.arange(self.bands, dtype=torch.float32).repeat(self.latent_frames)
            / max(self.bands, 1),
            persistent=False,
        )
        self.token_norm = nn.LayerNorm(self.token_dim, eps=1e-6)
        self.dropout = nn.Dropout(self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()

    def refine(
        self,
        estimate: torch.Tensor,
        hidden_context: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, frames, height, width = estimate.shape
        pooled = F.adaptive_avg_pool3d(
            estimate,
            (self.latent_frames, self.grid[0], self.grid[1]),
        )
        pooled = pooled.reshape(batch, -1)
        code = self.residual_fc2(
            F.gelu(
                self.residual_fc1(
                    torch.cat([pooled, hidden_context], dim=-1)
                )
            )
        )
        code = code.view(
            batch,
            self.rank,
            self.latent_frames,
            self.grid[0],
            self.grid[1],
        )
        code = F.interpolate(
            code,
            size=(frames, height, width),
            mode="trilinear",
            align_corners=False,
        )
        return self.to_channels(code) * self.residual_scale

    def forward(
        self,
        memory: torch.Tensor,
        current: torch.Tensor,
        context: torch.Tensor,
        reliability: Optional[torch.Tensor] = None,
        variance: Optional[torch.Tensor] = None,
        band_precision: Optional[torch.Tensor] = None,
        retime: Optional[torch.Tensor] = None,
        retime_frames: int = 9,
        frame_confidence: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        if memory.ndim != 5:
            raise ValueError(f"memory must be 5-D, got {tuple(memory.shape)}")
        batch, channels, frames, height, width = memory.shape
        if channels != self.latent_channels or frames != self.latent_frames:
            raise ValueError(
                f"expected latent shape ({self.latent_channels}, {self.latent_frames}), "
                f"got ({channels}, {frames})"
            )
        device = memory.device
        memory_f = memory.float()
        current_f = current.float()
        if current_f.ndim == 4:
            current_f = current_f.unsqueeze(0)
        if current_f.shape[0] == 1 and batch > 1:
            current_f = current_f.expand(batch, -1, -1, -1, -1)
        context_f = context.float()
        if context_f.ndim == 1:
            context_f = context_f.unsqueeze(0)
        if context_f.shape[0] == 1 and batch > 1:
            context_f = context_f.expand(batch, -1)
        if context_f.shape != (batch, self.context_dim):
            raise ValueError(
                f"context shape {tuple(context_f.shape)} != {(batch, self.context_dim)}"
            )
        rel_map = _expand_batch_map(
            reliability, batch, (frames, height, width), device, 1.0
        )
        variance_map = _expand_batch_map(
            variance, batch, (frames, height, width), device, 0.0
        )
        if variance is None:
            precision_weight = torch.ones_like(rel_map)
        else:
            precision_weight = 1.0 / (1.0 + variance_map.clamp_min(0.0))
        if retime is not None:
            memory_f = retime_latent(memory_f, retime, int(retime_frames))
            rel_map = retime_latent(rel_map.unsqueeze(1), retime, int(retime_frames)).squeeze(1)
            precision_weight = retime_latent(
                precision_weight.unsqueeze(1), retime, int(retime_frames)
            ).squeeze(1)
            variance_map = retime_latent(
                variance_map.unsqueeze(1), retime, int(retime_frames)
            ).squeeze(1)
        confidence_map = (rel_map.clamp(0.0, 1.0) * precision_weight.clamp(0.0, 1.0))
        memory_first = memory_f[:, :, 0:1]
        anchored = memory_f + (current_f - memory_first)
        anchored = torch.cat([current_f, anchored[:, :, 1:]], dim=2)
        base = current_f.expand_as(memory_f)
        confidence_view = confidence_map[:, None]
        estimate = base + confidence_view * (anchored - base)

        hidden_context = self.context_net(context_f / self.context_scale)
        reliability_summary = torch.stack(
            [
                confidence_map.mean(dim=(1, 2, 3)),
                confidence_map.std(dim=(1, 2, 3), unbiased=False),
                (confidence_map > 0.05).float().mean(dim=(1, 2, 3)),
                confidence_map.flatten(1).amin(dim=1),
                rel_map.mean(dim=(1, 2, 3)),
                torch.log1p(variance_map.clamp_min(0.0)).mean(dim=(1, 2, 3)),
            ],
            dim=-1,
        )
        hidden_context = hidden_context + self.reliability_proj(reliability_summary)
        if frame_confidence is None:
            frame_confidence = torch.ones(
                batch, frames, device=device, dtype=torch.float32
            )
        else:
            frame_confidence = _expand_batch_map(
                frame_confidence, batch, (frames,), device, 1.0
            )
        frame_stats = torch.stack(
            [
                estimate.mean(dim=(1, 3, 4)),
                estimate.std(dim=(1, 3, 4), unbiased=False),
                frame_confidence.clamp(0.0, 1.0),
                confidence_map.mean(dim=(2, 3)),
            ],
            dim=-1,
        )
        hidden_frames = hidden_context.unsqueeze(1) + self.frame_proj(frame_stats)

        delta = self.refine(estimate, hidden_context) * confidence_view
        processed = estimate + delta
        update = processed - base
        masks = radial_band_masks(height, width, self.bands, device)
        if band_precision is None:
            physics_precision, band_energy = spectral_band_support(
                update, confidence_map, self.bands, masks=masks
            )
        else:
            physics_precision, band_energy = spectral_band_support(
                update, confidence_map, self.bands, masks=masks
            )
            provided = _expand_batch_map(
                band_precision, batch, (self.bands, frames), device, 1.0
            ).clamp(0.01, 0.99)
            physics_precision = provided
        physics_precision = physics_precision.clamp(0.0, 1.0)
        physics_logit = torch.logit(
            physics_precision.clamp(0.01, 0.99), eps=1e-4
        ).clamp(-3.0, 3.0)
        gain_logits = (
            self.gain_head(hidden_frames)
            + self.band_prior[None, None, :]
            + self.band_physics_scale * physics_logit.permute(0, 2, 1)
        )
        gains = torch.sigmoid(gain_logits).permute(0, 2, 1)
        gain_map = None
        if self.spatial_gain_head is not None:
            spatial_logits = self.spatial_gain_head(hidden_frames).view(
                batch,
                frames,
                self.bands,
                self.grid[0],
                self.grid[1],
            )
            spatial_logits = spatial_logits.permute(0, 2, 1, 3, 4)
            spatial_logits = F.interpolate(
                spatial_logits.reshape(
                    batch * self.bands * frames,
                    1,
                    self.grid[0],
                    self.grid[1],
                ),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch, self.bands, frames, height, width)
            spatial_logits = spatial_logits + gain_logits.permute(0, 2, 1)[
                :, :, :, None, None
            ]
            gain_map = torch.sigmoid(spatial_logits)
        prior = base + apply_band_filter(
            update,
            gain_map if gain_map is not None else gains,
            masks=masks,
        )
        prior = torch.cat([current_f, prior[:, :, 1:]], dim=2)

        grid_prior = F.adaptive_avg_pool3d(
            prior, (frames, self.grid[0], self.grid[1])
        )
        grid_conf = F.adaptive_avg_pool3d(
            confidence_map.unsqueeze(1), (frames, self.grid[0], self.grid[1])
        )
        grid_update = F.adaptive_avg_pool3d(
            (prior - base).abs().mean(dim=1, keepdim=True),
            (frames, self.grid[0], self.grid[1]),
        )
        grid_features = torch.cat([grid_prior, grid_conf, grid_update], dim=1)
        grid_features = grid_features.permute(0, 2, 3, 4, 1).reshape(
            batch, frames * self.grid[0] * self.grid[1], channels + 2
        )
        grid_tokens = self.grid_token_proj(grid_features)
        grid_tokens = grid_tokens + self.grid_pos_embedding
        gains_sequence = gains.permute(0, 2, 1).reshape(batch, -1)
        precision_sequence = physics_precision.permute(0, 2, 1).reshape(batch, -1)
        energy_sequence = torch.log1p(band_energy.clamp_min(0.0)).permute(
            0, 2, 1
        ).reshape(batch, -1)
        band_ids = self.band_token_ids.view(1, -1).expand(batch, -1)
        band_features = torch.stack(
            [gains_sequence, precision_sequence, energy_sequence, band_ids], dim=-1
        )
        band_tokens = self.band_token_proj(band_features)
        band_tokens = band_tokens + self.band_pos_embedding
        tokens = self.token_norm(
            self.dropout(torch.cat([grid_tokens, band_tokens], dim=1))
        )
        video_stats = torch.stack(
            [
                confidence_map.mean(dim=(1, 2, 3)),
                confidence_map.std(dim=(1, 2, 3), unbiased=False),
                (confidence_map > 0.05).float().mean(dim=(1, 2, 3)),
                confidence_map.flatten(1).amin(dim=1),
                torch.log1p(variance_map.clamp_min(0.0)).mean(dim=(1, 2, 3)),
                gains.mean(dim=(1, 2)),
                (prior - base).abs().mean(dim=(1, 2, 3, 4)),
                delta.abs().mean(dim=(1, 2, 3, 4)),
            ],
            dim=-1,
        )
        return {
            "video_prior": prior,
            "video_base": base,
            "video_update": update,
            "video_anchored": anchored,
            "video_delta": delta,
            "video_reliability": confidence_map.clamp(0.0, 1.0),
            "video_band_gains": gains,
            "video_gain_map": gain_map,
            "video_band_precision": physics_precision,
            "video_band_energy": band_energy,
            "video_tokens": tokens,
            "video_stats": video_stats,
            "video_num_grid_tokens": frames * self.grid[0] * self.grid[1],
            "video_num_band_tokens": self.bands * frames,
            "video_masks": masks,
            "video_context_hidden": hidden_context,
        }


class ActionPosteriorEncoder(nn.Module):
    """Encode a route/action posterior into horizon tokens and an anchor blend."""

    def __init__(
        self,
        *,
        context_dim: int = 9,
        behavior_dim: int = 20,
        action_dim: int = 3,
        max_horizon: int = 16,
        inner_hidden: int = 128,
        token_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.behavior_dim = int(behavior_dim)
        self.action_dim = int(action_dim)
        self.max_horizon = int(max_horizon)
        self.inner_hidden = int(inner_hidden)
        self.token_dim = int(token_dim)
        self.dropout_rate = float(dropout)
        point_dim = 3 * self.action_dim + 2
        self.point_proj = nn.Linear(point_dim, self.inner_hidden)
        global_dim = (
            self.context_dim
            + self.behavior_dim
            + 3 * self.action_dim
            + 3
        )
        self.global_proj = nn.Linear(global_dim, self.inner_hidden)
        self.inner_norm = nn.LayerNorm(self.inner_hidden, eps=1e-6)
        self.token_proj = nn.Linear(self.inner_hidden, self.token_dim)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.max_horizon + 1, self.token_dim) * 0.02
        )
        self.token_norm = nn.LayerNorm(self.token_dim, eps=1e-6)
        self.dropout = nn.Dropout(self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()

    def forward(
        self,
        prior_norm: torch.Tensor,
        anchor_norm: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        precision: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        behavior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if prior_norm.ndim != 3 or prior_norm.shape[-1] != self.action_dim:
            raise ValueError(
                f"prior_norm must be [B,H,{self.action_dim}], got {tuple(prior_norm.shape)}"
            )
        batch, horizon, _ = prior_norm.shape
        if horizon > self.max_horizon:
            raise ValueError(
                f"horizon {horizon} exceeds max_horizon {self.max_horizon}"
            )
        device = prior_norm.device
        prior = prior_norm.float()
        anchor = anchor_norm.float()
        if anchor.shape != prior.shape:
            raise ValueError(
                f"anchor_norm shape {tuple(anchor.shape)} != prior shape {tuple(prior.shape)}"
            )
        if weights is None:
            gate = torch.ones((batch, horizon), device=device, dtype=torch.float32)
        else:
            gate = _expand_batch_map(weights, batch, (horizon,), device, 1.0).clamp(0.0, 1.0)
        if precision is None:
            precision_feature = torch.ones(
                (batch, horizon, self.action_dim), device=device, dtype=torch.float32
            )
            precision_map = torch.ones(
                (batch, horizon, self.action_dim), device=device, dtype=torch.float32
            )
        else:
            if precision.ndim == 2:
                precision_map = _expand_batch_map(
                    precision, batch, (horizon,), device, 1.0
                ).unsqueeze(-1).expand(batch, horizon, self.action_dim)
            else:
                precision_map = _expand_batch_map(
                    precision,
                    batch,
                    (horizon, self.action_dim),
                    device,
                    1.0,
                )
            precision_feature = (
                torch.log1p(precision_map.clamp_min(0.0)) / math.log(10.0)
            ).clamp(0.0, 1.0)
        gate_effective = gate * (0.5 + 0.5 * precision_feature.mean(dim=-1))
        gate_effective = gate_effective.clamp(0.0, 1.0)
        estimate = anchor + gate_effective.unsqueeze(-1) * (prior - anchor)
        horizon_feature = torch.linspace(0.0, 1.0, horizon, device=device)
        horizon_feature = horizon_feature.view(1, horizon, 1).expand(batch, -1, -1)
        point_features = torch.cat(
            [
                prior,
                anchor,
                precision_feature,
                gate_effective.unsqueeze(-1),
                horizon_feature,
            ],
            dim=-1,
        )
        if context is None:
            context_f = torch.zeros(
                (batch, self.context_dim), device=device, dtype=torch.float32
            )
        else:
            context_f = context.float()
            if context_f.ndim == 1:
                context_f = context_f.unsqueeze(0)
            if context_f.shape[0] == 1 and batch > 1:
                context_f = context_f.expand(batch, -1)
        if behavior is None:
            behavior_f = torch.zeros(
                (batch, self.behavior_dim), device=device, dtype=torch.float32
            )
        else:
            behavior_f = behavior.float()
            if behavior_f.ndim == 1:
                behavior_f = behavior_f.unsqueeze(0)
            if behavior_f.shape[0] == 1 and batch > 1:
                behavior_f = behavior_f.expand(batch, -1)
        global_features = torch.cat(
            [
                context_f,
                behavior_f,
                prior.mean(dim=1),
                prior.std(dim=1, unbiased=False),
                anchor.mean(dim=1),
                gate_effective.mean(dim=1, keepdim=True),
                gate_effective.std(dim=1, unbiased=False, keepdim=True),
                precision_feature.mean(dim=(1, 2), keepdim=False).unsqueeze(1),
            ],
            dim=-1,
        )
        point_hidden = self.point_proj(point_features)
        global_hidden = self.global_proj(global_features).unsqueeze(1)
        hidden = self.inner_norm(torch.cat([point_hidden, global_hidden], dim=1))
        tokens = self.token_proj(hidden) + self.pos_embedding[:, : horizon + 1, :]
        tokens = self.token_norm(self.dropout(tokens))
        action_stats = torch.stack(
            [
                gate_effective.mean(dim=1),
                gate_effective.std(dim=1, unbiased=False),
                gate_effective.amin(dim=1),
                precision_feature.mean(dim=(1, 2)),
                (estimate - anchor).abs().mean(dim=(1, 2)),
                (prior - anchor).abs().mean(dim=(1, 2)),
            ],
            dim=-1,
        )
        return {
            "action_tokens": tokens,
            "action_prior_norm": prior,
            "action_anchor_norm": anchor,
            "action_estimate": estimate,
            "action_gate": gate_effective,
            "action_precision": precision_map,
            "action_stats": action_stats,
            "action_context": context_f,
            "action_behavior": behavior_f,
        }


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.out = nn.Linear(self.dim, self.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, seq_len, self.dim)
        return self.out(attended)


class _CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.kv_proj = nn.Linear(self.dim, 2 * self.dim, bias=False)
        self.out = nn.Linear(self.dim, self.dim, bias=False)

    def forward(self, query: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        batch, seq_q, _ = query.shape
        seq_k = kv.shape[1]
        q = (
            self.q_proj(query)
            .view(batch, seq_q, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_tensor = self.kv_proj(kv).view(batch, seq_k, 2, self.heads, self.head_dim)
        k, v = kv_tensor.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, seq_q, self.dim)
        return self.out(attended)


class CoupledMemoryFusionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_v1 = nn.LayerNorm(dim, eps=1e-6)
        self.cross_video_to_action = _CrossAttention(dim, heads)
        self.norm_a1 = nn.LayerNorm(dim, eps=1e-6)
        self.cross_action_to_video = _CrossAttention(dim, heads)
        self.norm_v2 = nn.LayerNorm(dim, eps=1e-6)
        self.self_video = _SelfAttention(dim, heads)
        self.norm_a2 = nn.LayerNorm(dim, eps=1e-6)
        self.self_action = _SelfAttention(dim, heads)
        self.norm_v3 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn_video = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.norm_a3 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn_action = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._initialize_residual_heads()

    def _initialize_residual_heads(self) -> None:
        for module in (
            self.cross_video_to_action,
            self.cross_action_to_video,
            self.self_video,
            self.self_action,
        ):
            if hasattr(module, "out"):
                nn.init.xavier_uniform_(module.out.weight)
                module.out.weight.data.mul_(0.1)
        for ffn in (self.ffn_video, self.ffn_action):
            nn.init.xavier_uniform_(ffn[3].weight)
            ffn[3].weight.data.mul_(0.1)
            nn.init.zeros_(ffn[3].bias)

    def forward(
        self, video_tokens: torch.Tensor, action_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        video_tokens = video_tokens + self.dropout(
            self.cross_video_to_action(self.norm_v1(video_tokens), action_tokens)
        )
        action_tokens = action_tokens + self.dropout(
            self.cross_action_to_video(self.norm_a1(action_tokens), video_tokens)
        )
        video_tokens = video_tokens + self.dropout(
            self.self_video(self.norm_v2(video_tokens))
        )
        action_tokens = action_tokens + self.dropout(
            self.self_action(self.norm_a2(action_tokens))
        )
        video_tokens = video_tokens + self.ffn_video(self.norm_v3(video_tokens))
        action_tokens = action_tokens + self.ffn_action(self.norm_a3(action_tokens))
        return video_tokens, action_tokens


class CoupledLatentInitializer(nn.Module):
    """Joint posterior encoder and coupled video/action latent initializer."""

    def __init__(
        self,
        *,
        context_dim: int = 9,
        behavior_dim: int = 20,
        latent_channels: int = 48,
        latent_frames: int = 3,
        bands: int = 4,
        action_horizon: int = 8,
        action_dim: int = 3,
        hidden_dim: int = 256,
        video_hidden: int = 128,
        action_hidden: int = 128,
        rank: int = 8,
        grid: Tuple[int, int] = (4, 6),
        fusion_layers: int = 2,
        fusion_heads: int = 8,
        fusion_ffn: int = 512,
        spatial_gains: int = 1,
        dropout: float = 0.0,
        beta_min: float = 0.0,
        beta_max: float = 0.8,
        action_beta_min: float = 0.0,
        action_beta_max: float = 0.8,
        max_video_correction: float = 0.25,
        max_action_correction: Tuple[float, float, float] = (0.03, 0.015, 0.02),
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.behavior_dim = int(behavior_dim)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.bands = int(bands)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.video_hidden = int(video_hidden)
        self.action_hidden = int(action_hidden)
        self.rank = int(rank)
        self.grid = (int(grid[0]), int(grid[1]))
        self.fusion_layers = int(fusion_layers)
        self.fusion_heads = int(fusion_heads)
        self.fusion_ffn = int(fusion_ffn)
        self.spatial_gains = int(spatial_gains)
        self.dropout = float(dropout)
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.action_beta_min = float(action_beta_min)
        self.action_beta_max = float(action_beta_max)
        self.max_video_correction = float(max_video_correction)
        self.max_action_correction = tuple(float(value) for value in max_action_correction)
        if len(self.max_action_correction) != self.action_dim:
            raise ValueError(
                "max_action_correction must match action_dim: "
                f"{self.max_action_correction} vs {self.action_dim}"
            )
        self.video_encoder = VideoPosteriorEncoder(
            context_dim=self.context_dim,
            latent_channels=self.latent_channels,
            latent_frames=self.latent_frames,
            bands=self.bands,
            inner_hidden=self.video_hidden,
            token_dim=self.hidden_dim,
            rank=self.rank,
            grid=self.grid,
            spatial_gains=self.spatial_gains,
            dropout=self.dropout,
        )
        self.action_encoder = ActionPosteriorEncoder(
            context_dim=self.context_dim,
            behavior_dim=self.behavior_dim,
            action_dim=self.action_dim,
            max_horizon=max(self.action_horizon, 16),
            inner_hidden=self.action_hidden,
            token_dim=self.hidden_dim,
            dropout=self.dropout,
        )
        self.fusion_blocks = nn.ModuleList(
            [
                CoupledMemoryFusionBlock(
                    self.hidden_dim,
                    self.fusion_heads,
                    self.fusion_ffn,
                    dropout=self.dropout,
                )
                for _ in range(self.fusion_layers)
            ]
        )
        self.fusion_norm_video = nn.LayerNorm(self.hidden_dim, eps=1e-6)
        self.fusion_norm_action = nn.LayerNorm(self.hidden_dim, eps=1e-6)
        self.video_token_to_rank = nn.Linear(self.hidden_dim, self.rank)
        self.video_correction_decode = nn.Conv3d(
            self.rank, self.latent_channels, kernel_size=1
        )
        nn.init.xavier_uniform_(self.video_token_to_rank.weight)
        self.video_token_to_rank.weight.data.mul_(0.05)
        nn.init.zeros_(self.video_token_to_rank.bias)
        nn.init.xavier_uniform_(self.video_correction_decode.weight)
        self.video_correction_decode.weight.data.mul_(0.05)
        nn.init.zeros_(self.video_correction_decode.bias)
        self.video_band_head = nn.Linear(self.hidden_dim, 1)
        nn.init.xavier_uniform_(self.video_band_head.weight)
        self.video_band_head.weight.data.mul_(0.05)
        nn.init.zeros_(self.video_band_head.bias)
        self.action_correction_head = nn.Linear(self.hidden_dim, self.action_dim)
        nn.init.xavier_uniform_(self.action_correction_head.weight)
        self.action_correction_head.weight.data.mul_(0.05)
        nn.init.zeros_(self.action_correction_head.bias)
        self.action_gate_head = nn.Linear(self.hidden_dim, 1)
        nn.init.xavier_uniform_(self.action_gate_head.weight)
        self.action_gate_head.weight.data.mul_(0.05)
        nn.init.zeros_(self.action_gate_head.bias)
        self.joint_head = nn.Linear(2 * self.hidden_dim, 1)
        self.video_beta_head = nn.Linear(
            2 * self.hidden_dim + DEFAULT_VIDEO_STATS_DIM, 1
        )
        self.action_beta_head = nn.Linear(
            2 * self.hidden_dim + DEFAULT_ACTION_STATS_DIM, 1
        )
        self.video_var_head = nn.Linear(self.hidden_dim, 1)
        self.action_var_head = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.video_beta_head.bias)
        nn.init.zeros_(self.action_beta_head.bias)
        nn.init.zeros_(self.joint_head.bias)
        nn.init.zeros_(self.video_var_head.bias)
        nn.init.zeros_(self.action_var_head.bias)
        self.register_buffer(
            "action_correction_bound",
            torch.tensor(self.max_action_correction, dtype=torch.float32).view(
                1, 1, self.action_dim
            ),
        )

    def config(self) -> Dict[str, object]:
        return {
            "context_dim": self.context_dim,
            "behavior_dim": self.behavior_dim,
            "latent_channels": self.latent_channels,
            "latent_frames": self.latent_frames,
            "bands": self.bands,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "video_hidden": self.video_hidden,
            "action_hidden": self.action_hidden,
            "rank": self.rank,
            "grid": list(self.grid),
            "fusion_layers": self.fusion_layers,
            "fusion_heads": self.fusion_heads,
            "fusion_ffn": self.fusion_ffn,
            "spatial_gains": self.spatial_gains,
            "dropout": self.dropout,
            "beta_min": self.beta_min,
            "beta_max": self.beta_max,
            "action_beta_min": self.action_beta_min,
            "action_beta_max": self.action_beta_max,
            "max_video_correction": self.max_video_correction,
            "max_action_correction": list(self.max_action_correction),
        }

    def _video_correction(
        self,
        fused_video_tokens: torch.Tensor,
        video_num_grid_tokens: int,
        frames: int,
        height: int,
        width: int,
        reliability: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        batch = fused_video_tokens.shape[0]
        grid_tokens = fused_video_tokens[:, :video_num_grid_tokens, :]
        rank_map = self.video_token_to_rank(grid_tokens).view(
            batch,
            self.latent_frames,
            self.grid[0],
            self.grid[1],
            self.rank,
        )
        rank_map = rank_map.permute(0, 4, 1, 2, 3)
        rank_map = F.interpolate(
            rank_map,
            size=(frames, height, width),
            mode="trilinear",
            align_corners=False,
        )
        raw = self.video_correction_decode(rank_map)
        correction = self.max_video_correction * torch.tanh(
            raw / max(self.max_video_correction, 1e-6)
        )
        correction = correction * reliability[:, None]
        return correction * active.view(batch, 1, 1, 1, 1)

    def forward(
        self,
        *,
        video_memory: torch.Tensor,
        current_latent: torch.Tensor,
        context: torch.Tensor,
        action_prior_norm: torch.Tensor,
        action_anchor_norm: torch.Tensor,
        video_reliability: Optional[torch.Tensor] = None,
        video_variance: Optional[torch.Tensor] = None,
        video_band_precision: Optional[torch.Tensor] = None,
        retime: Optional[torch.Tensor] = None,
        retime_frames: int = 9,
        frame_confidence: Optional[torch.Tensor] = None,
        action_weights: Optional[torch.Tensor] = None,
        action_precision: Optional[torch.Tensor] = None,
        behavior: Optional[torch.Tensor] = None,
        active: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if active is None:
            active = torch.ones(
                (video_memory.shape[0],), device=video_memory.device, dtype=torch.float32
            )
        else:
            active = active.float().to(device=video_memory.device).view(-1)
        video = self.video_encoder(
            video_memory,
            current_latent,
            context,
            reliability=video_reliability,
            variance=video_variance,
            band_precision=video_band_precision,
            retime=retime,
            retime_frames=retime_frames,
            frame_confidence=frame_confidence,
        )
        action = self.action_encoder(
            action_prior_norm,
            action_anchor_norm,
            weights=action_weights,
            precision=action_precision,
            context=context,
            behavior=behavior,
        )
        video_tokens = video["video_tokens"]
        action_tokens = action["action_tokens"]
        for block in self.fusion_blocks:
            video_tokens, action_tokens = block(video_tokens, action_tokens)
        video_tokens = self.fusion_norm_video(video_tokens)
        action_tokens = self.fusion_norm_action(action_tokens)

        batch, channels, frames, height, width = video["video_prior"].shape
        active_video = active.view(batch, 1, 1, 1, 1)
        reliability = video["video_reliability"]
        video_correction = self._video_correction(
            video_tokens,
            int(video["video_num_grid_tokens"]),
            frames,
            height,
            width,
            reliability,
            active,
        )
        num_grid = int(video["video_num_grid_tokens"])
        band_tokens = video_tokens[:, num_grid:, :]
        band_delta = (
            self.video_band_head(band_tokens)
            .squeeze(-1)
            .view(batch, frames, self.bands)
            .permute(0, 2, 1)
        )
        initial_gains = video["video_band_gains"].clamp(1e-4, 1.0 - 1e-4)
        coupled_gains = torch.sigmoid(torch.logit(initial_gains) + band_delta)
        initial_map = video["video_gain_map"]
        if initial_map is not None:
            ratio = (coupled_gains / initial_gains).clamp(0.25, 4.0)
            coupled_gain_map = (initial_map * ratio[:, :, :, None, None]).clamp(0.0, 1.0)
        else:
            coupled_gain_map = None
        base = video["video_base"]
        update = video["video_update"]
        refined_prior = base + apply_band_filter(
            update,
            coupled_gain_map if coupled_gain_map is not None else coupled_gains,
            masks=video["video_masks"],
        )
        refined_prior = refined_prior + video_correction
        current_f = current_latent.float()
        if current_f.ndim == 4:
            current_f = current_f.unsqueeze(0)
        if current_f.shape[0] == 1 and batch > 1:
            current_f = current_f.expand(batch, -1, -1, -1, -1)
        refined_prior = torch.cat([current_f, refined_prior[:, :, 1:]], dim=2)
        refined_prior = torch.where(active_video > 0.0, refined_prior, base)

        action_horizon = action_tokens.shape[1] - 1
        fused_action_horizon = action_tokens[:, :action_horizon, :]
        bound = self.action_correction_bound
        raw_action_delta = self.action_correction_head(fused_action_horizon)
        action_delta = bound * torch.tanh(raw_action_delta / bound.clamp_min(1e-6))
        raw_prior = action["action_prior_norm"] + action_delta
        learned_gate = torch.sigmoid(
            self.action_gate_head(fused_action_horizon).squeeze(-1)
        )
        action_weights = (
            action["action_gate"] * learned_gate * active.view(batch, 1)
        ).clamp(0.0, 1.0)
        anchor = action["action_anchor_norm"]
        action_prior = anchor + action_weights.unsqueeze(-1) * (raw_prior - anchor)
        action_prior = action_prior.clamp(-1.0, 1.0)
        action_prior = torch.where(
            active.view(batch, 1, 1) > 0.0,
            action_prior,
            anchor,
        )
        action_correction = action_delta * action["action_gate"].unsqueeze(-1)

        video_pool = video_tokens.mean(dim=1)
        action_pool = action_tokens.mean(dim=1)
        joint_logit = self.joint_head(torch.cat([video_pool, action_pool], dim=-1)).squeeze(-1)
        joint_confidence = torch.sigmoid(joint_logit)
        video_beta_logit = self.video_beta_head(
            torch.cat([video_pool, action_pool, video["video_stats"]], dim=-1)
        ).squeeze(-1)
        action_beta_logit = self.action_beta_head(
            torch.cat([action_pool, video_pool, action["action_stats"]], dim=-1)
        ).squeeze(-1)
        video_beta = (
            self.beta_min
            + (self.beta_max - self.beta_min)
            * torch.sigmoid(video_beta_logit)
            * joint_confidence
        ) * active
        action_beta = (
            self.action_beta_min
            + (self.action_beta_max - self.action_beta_min)
            * torch.sigmoid(action_beta_logit)
            * joint_confidence
        ) * active
        video_beta = video_beta.clamp(0.0, 1.0)
        action_beta = action_beta.clamp(0.0, 1.0)
        video_logvar = self.video_var_head(video_pool).squeeze(-1).clamp(-6.0, 4.0)
        action_logvar = self.action_var_head(fused_action_horizon).squeeze(-1).clamp(
            -6.0, 4.0
        )
        return {
            "video_prior": refined_prior,
            "video_base": base,
            "video_update": update,
            "video_adaptive_prior": video["video_prior"],
            "video_delta": video["video_delta"],
            "video_correction": video_correction,
            "video_reliability": reliability,
            "video_band_gains": coupled_gains,
            "video_initial_band_gains": initial_gains,
            "video_gain_map": coupled_gain_map,
            "video_band_precision": video["video_band_precision"],
            "video_band_energy": video["video_band_energy"],
            "video_stats": video["video_stats"],
            "video_logvar": video_logvar,
            "action_prior_norm": action_prior,
            "action_raw_prior_norm": raw_prior,
            "action_anchor_norm": anchor,
            "action_weights": action_weights,
            "action_gate": learned_gate,
            "action_correction": action_correction,
            "action_logvar": action_logvar,
            "action_stats": action["action_stats"],
            "joint_logit": joint_logit,
            "joint_confidence": joint_confidence,
            "video_beta": video_beta,
            "video_sigma0": 1.0 - video_beta,
            "action_beta": action_beta,
            "action_sigma0": 1.0 - action_beta,
            "video_tokens": video_tokens,
            "action_tokens": action_tokens,
            "active": active,
        }

    def make_video_initial_state(
        self,
        outputs: Dict[str, torch.Tensor],
        noise: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        prior = outputs["video_prior"].float()
        beta = outputs["video_beta"].float().view(-1, 1, 1, 1, 1)
        state = beta * prior + (1.0 - beta) * noise.float()
        current_f = current.float()
        if current_f.ndim == 4:
            current_f = current_f.unsqueeze(0)
        if current_f.shape[0] == 1 and state.shape[0] > 1:
            current_f = current_f.expand(state.shape[0], -1, -1, -1, -1)
        return torch.cat([current_f, state[:, :, 1:]], dim=2)

    def make_action_initial_state(
        self,
        outputs: Dict[str, torch.Tensor],
        noise: torch.Tensor,
    ) -> torch.Tensor:
        prior = outputs["action_prior_norm"].float()
        beta = outputs["action_beta"].float().view(-1, 1, 1)
        return beta * prior + (1.0 - beta) * noise.float()

    def initialize(
        self,
        *,
        video_memory: torch.Tensor,
        current_latent: torch.Tensor,
        context: torch.Tensor,
        action_prior_norm: torch.Tensor,
        action_anchor_norm: torch.Tensor,
        video_reliability: Optional[torch.Tensor] = None,
        video_variance: Optional[torch.Tensor] = None,
        video_band_precision: Optional[torch.Tensor] = None,
        retime: Optional[torch.Tensor] = None,
        retime_frames: int = 9,
        frame_confidence: Optional[torch.Tensor] = None,
        action_weights: Optional[torch.Tensor] = None,
        action_precision: Optional[torch.Tensor] = None,
        behavior: Optional[torch.Tensor] = None,
        active: Optional[torch.Tensor] = None,
        noise_video: Optional[torch.Tensor] = None,
        noise_action: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.forward(
            video_memory=video_memory,
            current_latent=current_latent,
            context=context,
            action_prior_norm=action_prior_norm,
            action_anchor_norm=action_anchor_norm,
            video_reliability=video_reliability,
            video_variance=video_variance,
            video_band_precision=video_band_precision,
            retime=retime,
            retime_frames=retime_frames,
            frame_confidence=frame_confidence,
            action_weights=action_weights,
            action_precision=action_precision,
            behavior=behavior,
            active=active,
        )
        device = outputs["video_prior"].device
        if noise_video is None:
            noise_video = torch.randn_like(outputs["video_prior"], device=device)
        if noise_action is None:
            noise_action = torch.randn_like(outputs["action_prior_norm"], device=device)
        video_state = self.make_video_initial_state(
            outputs, noise_video, current_latent
        )
        action_state = self.make_action_initial_state(outputs, noise_action)
        return {
            "outputs": outputs,
            "video_state": video_state,
            "action_state": action_state,
            "noise_video": noise_video,
            "noise_action": noise_action,
        }


def denormalize_action_poses(poses: torch.Tensor) -> torch.Tensor:
    x = (poses[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
    y = (poses[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
    heading = (poses[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
    return torch.cat([x, y, heading], dim=-1)


def coupled_initialization_loss(
    outputs: Dict[str, torch.Tensor],
    target_latent: torch.Tensor,
    target_action_norm: torch.Tensor,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, torch.Tensor]:
    """Joint prior supervision with band, NLL and confidence calibration terms."""
    defaults = {
        "video_prior": 1.0,
        "video_band": 0.5,
        "video_nll": 0.05,
        "action_ade": 1.0,
        "action_fde": 0.5,
        "action_heading": 0.5,
        "action_nll": 0.05,
        "joint_confidence": 0.1,
        "correction_reg": 1e-3,
    }
    values = dict(defaults)
    if weights:
        values.update({key: float(value) for key, value in weights.items()})
    active = outputs["active"].float()
    active_count = active.sum().clamp_min(1.0)

    def masked_mean(per_sample: torch.Tensor) -> torch.Tensor:
        return (per_sample * active).sum() / active_count

    target = target_latent.float()
    prior = outputs["video_prior"].float()
    if target.shape[2] > 1:
        pred_future = prior[:, :, 1:]
        target_future = target[:, :, 1:]
        future_reliability = outputs["video_reliability"][:, None, 1:]
    else:
        pred_future = prior
        target_future = target
        future_reliability = outputs["video_reliability"][:, None]
    error = (pred_future - target_future) ** 2
    weight_map = (future_reliability.clamp(0.0, 1.0) + 0.05).expand_as(pred_future)
    weighted_mse = (error * weight_map).sum(dim=(1, 2, 3, 4)) / weight_map.sum(
        dim=(1, 2, 3, 4)
    ).clamp_min(1e-6)
    unweighted_mse = error.flatten(1).mean(dim=1)
    height, width = pred_future.shape[-2:]
    masks = radial_band_masks(height, width, int(outputs["video_band_gains"].shape[1]), pred_future.device)
    band_relative = band_relative_mse(pred_future, target_future, masks=masks)
    band_loss = band_relative.mean(dim=1)
    video_logvar = outputs["video_logvar"].float()
    video_nll = 0.5 * (video_logvar + unweighted_mse * torch.exp(-video_logvar))
    video_nll = video_nll.clamp(max=20.0)

    target_action = target_action_norm.float()
    pred_action = outputs["action_prior_norm"].float()
    pred_phys = denormalize_action_poses(pred_action)
    target_phys = denormalize_action_poses(target_action)
    xy_sq = (pred_phys[..., :2] - target_phys[..., :2]).pow(2).sum(dim=-1)
    step_weight = outputs["action_weights"].float() + 0.05
    ade = (step_weight * torch.sqrt(xy_sq + 1e-6)).sum(dim=1) / step_weight.sum(dim=1)
    fde = torch.sqrt(xy_sq[:, -1] + 1e-6)
    heading_diff = pred_phys[..., 2] - target_phys[..., 2]
    heading_diff = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff)).abs()
    heading = (step_weight * heading_diff).sum(dim=1) / step_weight.sum(dim=1)
    action_logvar = outputs["action_logvar"].float()
    norm_xy_sq = (pred_action[..., :2] - target_action[..., :2]).pow(2).sum(dim=-1)
    action_nll = 0.5 * (
        action_logvar + norm_xy_sq * torch.exp(-action_logvar)
    ).mean(dim=1)
    action_nll = action_nll.clamp(max=20.0)

    target_confidence = torch.sqrt(
        outputs["video_reliability"].float().clamp(0.0, 1.0).flatten(1).mean(dim=1)
        * outputs["action_weights"].float().clamp(0.0, 1.0).mean(dim=1)
    ).clamp(0.0, 1.0)
    confidence_loss = F.binary_cross_entropy_with_logits(
        outputs["joint_logit"].float(), target_confidence, reduction="none"
    )
    correction_reg = outputs["video_correction"].float().pow(2).flatten(1).mean(dim=1)
    correction_reg = correction_reg + outputs["action_correction"].float().pow(2).flatten(1).mean(dim=1)

    terms = {
        "video_prior": masked_mean(weighted_mse),
        "video_band": masked_mean(band_loss),
        "video_nll": masked_mean(video_nll),
        "action_ade": masked_mean(ade),
        "action_fde": masked_mean(fde),
        "action_heading": masked_mean(heading),
        "action_nll": masked_mean(action_nll),
        "joint_confidence": masked_mean(confidence_loss),
        "correction_reg": masked_mean(correction_reg),
    }
    total = sum(values[name] * terms[name] for name in terms)
    result = {"loss": total}
    result.update({name: value.detach() for name, value in terms.items()})
    return result
