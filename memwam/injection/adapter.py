"""Uncertainty-aware spectral memory initialization adapter.

The adapter turns a retrieved latent clip into a memory prior and a
noise-level-dependent initialization state. The design has three parts:

1. **Memory processing.** Anchor the remembered clip on the current frame
   latent, optionally retime it along the retrieved progress schedule and
   predict a low-rank spatio-temporal residual ``delta`` (zero-initialised).
2. **Spectral Wiener/Kalman gains.** Decompose the processed latent into ``B``
   radial spatial-frequency bands ``F_b``. For each band ``b`` and future frame
   ``t`` the adapter predicts a gain
   ``w_{b,t} = sigmoid(f_theta(context, b, t) + prior_b)`` in ``[0, 1]``.
   If memory error variance in band ``b`` is ``s_mem^2`` and the model/state
   error variance is ``s_state^2``, the MMSE linear combination of the two
   estimators is ``lambda* = s_state^2 / (s_state^2 + s_mem^2)``; the learned
   gains parameterise this optimal band-wise blending from the retrieval
   confidence and scene compatibility features.
3. **Latent initialization.** Let ``mu`` be the spectrally weighted memory
   prior. For rectified flow ``x_sigma = (1 - sigma) z0 + sigma eps``, we set
   the memory weight ``beta`` from context and start at
   ``sigma_0 = 1 - beta`` from
   ``x_{sigma_0} = beta * mu + (1 - beta) * eps``. High-confidence memory can
   therefore start closer to the data manifold and needs fewer Euler steps;
   uncertain memory shrinks toward the pure-noise base model.

During Euler denoising, the same spectral operator can be re-applied as a
budget-free band-wise Kalman guidance ``x <- x + sum_b w_b P_b (target - x)``
before low noise, preserving high-frequency detail that the frozen model
generates from the current frame.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from memwam.injection.spectral import apply_band_filter, radial_band_masks


def _gather_time(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather ``x [B, C, T, h, w]`` at time indices ``[B, T_out]``."""
    batch, channels, _, height, width = x.shape
    out_frames = index.shape[1]
    expanded = index[:, None, :, None, None].expand(
        batch, channels, out_frames, height, width
    )
    return torch.gather(x, 2, expanded)


def retime_latent(
    memory: torch.Tensor,
    retime: torch.Tensor,
    retime_frames: int,
) -> torch.Tensor:
    """Resample latent frames according to a canonical progress schedule.

    ``retime`` is ``[B, retime_frames]`` in pixel-frame progress units; latent
    frames are sampled linearly at the corresponding source progress indices.
    """
    batch, _, latent_frames, _, _ = memory.shape
    if latent_frames <= 1 or retime is None:
        return memory
    retime = retime.to(device=memory.device, dtype=torch.float32)
    if retime.ndim == 1:
        retime = retime.unsqueeze(0)
    if retime.shape[0] == 1 and batch > 1:
        retime = retime.expand(batch, -1)
    target_pixel_positions = torch.linspace(
        0.0, float(retime_frames - 1), latent_frames, device=memory.device
    )
    source_positions = []
    for b in range(batch):
        schedule = retime[b]
        left = torch.floor(target_pixel_positions).long().clamp(0, retime_frames - 1)
        right = (left + 1).clamp(max=retime_frames - 1)
        weight = target_pixel_positions - left.float()
        source_pixel = schedule[left] * (1.0 - weight) + schedule[right] * weight
        source_latent = (
            source_pixel / max(float(retime_frames - 1), 1.0) * (latent_frames - 1)
        )
        source_positions.append(source_latent.clamp(0.0, float(latent_frames - 1)))
    positions = torch.stack(source_positions, dim=0)
    low = torch.floor(positions).long().clamp(0, latent_frames - 1)
    high = (low + 1).clamp(max=latent_frames - 1)
    alpha = (positions - low.float()).view(batch, 1, latent_frames, 1, 1)
    low_frames = _gather_time(memory, low)
    high_frames = _gather_time(memory, high)
    return (low_frames * (1.0 - alpha) + high_frames * alpha).to(memory.dtype)


class SpectralMemoryAdapter(nn.Module):
    """Predict a spectrally gated latent prior and initialization weight."""

    def __init__(
        self,
        context_dim: int,
        latent_channels: int = 48,
        latent_frames: int = 3,
        bands: int = 4,
        hidden: int = 128,
        rank: int = 8,
        grid: tuple[int, int] = (4, 6),
        beta_min: float = 0.0,
        beta_max: float = 0.8,
        band_prior_end: float = 1.5,
        spatial_gains: int = 0,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.bands = int(bands)
        self.rank = int(rank)
        self.grid = (int(grid[0]), int(grid[1]))
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.spatial_gains = int(spatial_gains)

        if self.context_dim == 9:
            context_scale = torch.tensor(
                [0.5, 0.8, 0.6, 0.7, 12.0, 0.9, 0.5, 0.02, 1.0],
                dtype=torch.float32,
            )
        else:
            context_scale = torch.ones(self.context_dim, dtype=torch.float32)
        self.register_buffer("context_scale", context_scale, persistent=False)
        self.context_net = nn.Sequential(
            nn.Linear(self.context_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.frame_proj = nn.Linear(3, hidden)
        self.reliability_proj = nn.Linear(4, hidden)
        nn.init.zeros_(self.reliability_proj.weight)
        nn.init.zeros_(self.reliability_proj.bias)
        self.gain_head = nn.Linear(hidden, self.bands)
        self.spatial_gain_head = (
            nn.Linear(hidden, self.bands * self.grid[0] * self.grid[1])
            if self.spatial_gains
            else None
        )
        if self.spatial_gain_head is not None:
            nn.init.zeros_(self.spatial_gain_head.weight)
            nn.init.zeros_(self.spatial_gain_head.bias)
        self.beta_head = nn.Linear(hidden, 1)
        # Favour coarse structure at initialisation: low bands start open, high
        # bands start conservative; the head can move away from this prior.
        prior_bias = torch.linspace(
            float(band_prior_end), -float(band_prior_end), self.bands
        )
        self.register_buffer("band_prior", prior_bias)
        pooled_dim = (
            self.latent_channels * self.latent_frames * self.grid[0] * self.grid[1]
        )
        self.residual_fc1 = nn.Linear(pooled_dim + hidden, hidden)
        code_dim = self.rank * self.latent_frames * self.grid[0] * self.grid[1]
        self.residual_fc2 = nn.Linear(hidden, code_dim)
        self.to_channels = nn.Conv3d(self.rank, self.latent_channels, kernel_size=1)
        self.delta_scale = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.to_channels.weight)
        nn.init.zeros_(self.to_channels.bias)
        nn.init.zeros_(self.beta_head.bias)

    def refine(
        self,
        anchored: torch.Tensor,
        hidden_context: torch.Tensor,
    ) -> torch.Tensor:
        """Low-rank spatio-temporal correction ``delta`` of the memory latent."""
        batch, channels, frames, height, width = anchored.shape
        pooled = F.adaptive_avg_pool3d(
            anchored,
            (self.latent_frames, self.grid[0], self.grid[1]),
        )
        pooled = pooled.reshape(batch, -1)
        code = self.residual_fc2(
            F.gelu(self.residual_fc1(torch.cat([pooled, hidden_context], dim=-1)))
        )
        code = code.view(
            batch, self.rank, self.latent_frames, self.grid[0], self.grid[1]
        )
        code = F.interpolate(
            code,
            size=(frames, height, width),
            mode="trilinear",
            align_corners=False,
        )
        return self.to_channels(code) * self.delta_scale

    def forward(
        self,
        memory: torch.Tensor,
        current: torch.Tensor,
        context: torch.Tensor,
        retime: Optional[torch.Tensor] = None,
        retime_frames: int = 9,
        frame_confidence: Optional[torch.Tensor] = None,
        memory_reliability: Optional[torch.Tensor] = None,
        memory_variance: Optional[torch.Tensor] = None,
        memory_band_precision: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Return memory prior, band gains, initialization weight and correction."""
        if memory.ndim != 5:
            raise ValueError(f"memory must be 5-D, got {tuple(memory.shape)}")
        batch, channels, frames, height, width = memory.shape
        if channels != self.latent_channels or frames != self.latent_frames:
            raise ValueError(
                f"expected latent shape ({self.latent_channels}, {self.latent_frames}), "
                f"got ({channels}, {frames})"
            )
        memory = memory.float()
        current = current.float()
        context = context.float()
        if context.ndim == 1:
            context = context.unsqueeze(0)
        if context.shape[0] != batch or context.shape[1] != self.context_dim:
            raise ValueError(
                f"context shape {tuple(context.shape)} incompatible with "
                f"batch={batch} dim={self.context_dim}"
            )
        reliability = None
        if memory_reliability is not None:
            reliability = memory_reliability.float()
            if reliability.ndim == 3:
                reliability = reliability.unsqueeze(0)
            if reliability.shape[0] == 1 and batch > 1:
                reliability = reliability.expand(batch, -1, -1, -1)
            if reliability.shape[1:] != (frames, height, width):
                raise ValueError(
                    f"memory reliability shape {tuple(reliability.shape)} "
                    f"incompatible with latent ({frames}, {height}, {width})"
                )
            if retime is not None:
                reliability = retime_latent(
                    reliability.unsqueeze(1), retime, retime_frames
                ).squeeze(1)
            reliability = reliability.clamp(0.0, 1.0)
        if retime is not None:
            memory = retime_latent(memory, retime, retime_frames)
        anchored = memory + (current - memory[:, :, 0:1])
        anchored = torch.cat([current, anchored[:, :, 1:]], dim=2)

        reliability_map = None
        hidden_context = self.context_net(context / self.context_scale)
        current_expanded = current.expand(batch, memory.shape[1], frames, height, width)
        if reliability is not None:
            reliability_map = reliability[:, None]
            anchored = (
                reliability_map * anchored + (1.0 - reliability_map) * current_expanded
            )
            future_reliability = reliability[:, 1:] if frames > 1 else reliability
            reliability_summary = torch.stack(
                [
                    future_reliability.mean(dim=(1, 2, 3)),
                    future_reliability.std(dim=(1, 2, 3), unbiased=False),
                    (future_reliability > 0.05).float().mean(dim=(1, 2, 3)),
                    future_reliability.flatten(1).amin(dim=1),
                ],
                dim=-1,
            )
            hidden_context = hidden_context + self.reliability_proj(reliability_summary)
        if frame_confidence is None:
            frame_confidence = torch.ones(
                batch, frames, device=memory.device, dtype=torch.float32
            )
        frame_confidence = frame_confidence.float().to(memory.device)
        if frame_confidence.ndim == 1:
            frame_confidence = frame_confidence.unsqueeze(0)
        if frame_confidence.shape != (batch, frames):
            raise ValueError(
                f"frame_confidence shape {tuple(frame_confidence.shape)} "
                f"must be ({batch}, {frames})"
            )
        frame_stats = torch.stack(
            [
                anchored.mean(dim=(1, 3, 4)),
                anchored.std(dim=(1, 3, 4), unbiased=False),
                frame_confidence,
            ],
            dim=-1,
        )
        hidden_frames = hidden_context.unsqueeze(1) + self.frame_proj(frame_stats)
        gain_logits = self.gain_head(hidden_frames) + self.band_prior[None, None, :]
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
            spatial_logits = (
                spatial_logits + gain_logits.permute(0, 2, 1)[:, :, :, None, None]
            )
            gain_map = torch.sigmoid(spatial_logits)

        beta_logit = self.beta_head(hidden_context).squeeze(-1)
        beta = self.beta_min + (self.beta_max - self.beta_min) * torch.sigmoid(
            beta_logit
        )

        delta = self.refine(anchored, hidden_context)
        if reliability_map is not None:
            delta = delta * reliability_map
        processed = anchored + delta
        prior = apply_band_filter(
            processed, gain_map if gain_map is not None else gains
        )
        if reliability_map is not None:
            prior = reliability_map * prior + (1.0 - reliability_map) * current_expanded
        prior = torch.cat([current, prior[:, :, 1:]], dim=2)
        return {
            "memory_prior": prior,
            "memory_anchored": anchored,
            "delta": delta,
            "band_gains": gains,
            "band_gain_map": gain_map,
            "beta": beta,
            "sigma0": 1.0 - beta,
            "memory_reliability": reliability,
        }

    def make_initial_state(
        self,
        memory_prior: torch.Tensor,
        noise: torch.Tensor,
        beta: torch.Tensor,
        current: torch.Tensor,
        reliability: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return ``x_{sigma_0} = beta * prior + (1 - beta) * noise``."""
        weight = beta.view(-1, 1, 1, 1, 1)
        if reliability is not None:
            rel = reliability.to(device=memory_prior.device, dtype=torch.float32)
            if rel.ndim == 3:
                rel = rel.unsqueeze(0)
            if rel.shape[0] == 1 and weight.shape[0] > 1:
                rel = rel.expand(weight.shape[0], -1, -1, -1)
            weight = weight * rel.view(
                rel.shape[0], 1, rel.shape[1], rel.shape[2], rel.shape[3]
            )
        state = weight * memory_prior.float() + (1.0 - weight) * noise.float()
        return torch.cat([current.float(), state[:, :, 1:]], dim=2)
