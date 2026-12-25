"""Video-side posterior memory latent initializer.

This module adapts the video branch of :class:`CoupledLatentInitializer` to a
drop-in interface compatible with the frozen SimWAM video rollout.  It consumes
the posterior static-memory fields produced by the full-trainval VGGT pipeline
(``variance`` and ``band_precision``) in addition to the legacy latent and
reliability fields, then produces the memory prior, spectral band gains,
memory weight ``beta`` and rectified-flow initialization state.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from memwam.injection.latent_init.network import (
    DEFAULT_VIDEO_STATS_DIM,
    VideoPosteriorEncoder,
)


class PosteriorVideoInitializer(nn.Module):
    """Posterior-aware spectral memory initializer for the video flow branch."""

    def __init__(
        self,
        *,
        context_dim: int = 9,
        latent_channels: int = 48,
        latent_frames: int = 3,
        bands: int = 4,
        hidden: int = 128,
        rank: int = 8,
        grid: tuple[int, int] = (4, 6),
        beta_min: float = 0.0,
        beta_max: float = 0.4,
        band_prior_end: float = 1.5,
        spatial_gains: int = 1,
        token_layers: int = 1,
        token_heads: int = 4,
        token_ffn: int = 256,
        dropout: float = 0.0,
        beta_init_bias: float = -0.5,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.bands = int(bands)
        self.hidden = int(hidden)
        self.rank = int(rank)
        self.grid = (int(grid[0]), int(grid[1]))
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.band_prior_end = float(band_prior_end)
        self.spatial_gains = int(spatial_gains)
        self.token_layers = int(token_layers)
        self.token_heads = int(token_heads)
        self.token_ffn = int(token_ffn)
        self.dropout = float(dropout)
        self.beta_init_bias = float(beta_init_bias)
        self.encoder = VideoPosteriorEncoder(
            context_dim=self.context_dim,
            latent_channels=self.latent_channels,
            latent_frames=self.latent_frames,
            bands=self.bands,
            inner_hidden=self.hidden,
            token_dim=self.hidden,
            rank=self.rank,
            grid=self.grid,
            spatial_gains=self.spatial_gains,
            dropout=self.dropout,
            band_prior_end=self.band_prior_end,
        )
        self.token_refiner = (
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=self.hidden,
                    nhead=self.token_heads,
                    dim_feedforward=self.token_ffn,
                    dropout=self.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=self.token_layers,
                enable_nested_tensor=False,
            )
            if self.token_layers > 0
            else None
        )
        self.token_norm = nn.LayerNorm(self.hidden, eps=1e-6)
        self.beta_net = nn.Sequential(
            nn.Linear(self.hidden + DEFAULT_VIDEO_STATS_DIM, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, 1),
        )
        nn.init.zeros_(self.beta_net[-1].weight)
        nn.init.constant_(self.beta_net[-1].bias, self.beta_init_bias)

    def config(self) -> dict:
        return {
            "initializer": "posterior",
            "context_dim": self.context_dim,
            "latent_channels": self.latent_channels,
            "latent_frames": self.latent_frames,
            "bands": self.bands,
            "hidden": self.hidden,
            "rank": self.rank,
            "grid_h": self.grid[0],
            "grid_w": self.grid[1],
            "beta_min": self.beta_min,
            "beta_max": self.beta_max,
            "band_prior_end": self.band_prior_end,
            "spatial_gains": self.spatial_gains,
            "token_layers": self.token_layers,
            "token_heads": self.token_heads,
            "token_ffn": self.token_ffn,
            "dropout": self.dropout,
            "beta_init_bias": self.beta_init_bias,
        }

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
        encoded = self.encoder(
            memory,
            current,
            context,
            reliability=memory_reliability,
            variance=memory_variance,
            band_precision=memory_band_precision,
            retime=retime,
            retime_frames=int(retime_frames),
            frame_confidence=frame_confidence,
        )
        tokens = encoded["video_tokens"]
        if self.token_refiner is not None:
            tokens = self.token_refiner(tokens)
        tokens = self.token_norm(tokens)
        pooled = tokens.mean(dim=1)
        beta_features = torch.cat([pooled, encoded["video_stats"].float()], dim=-1)
        beta_logit = self.beta_net(beta_features).squeeze(-1)
        beta = self.beta_min + (self.beta_max - self.beta_min) * torch.sigmoid(
            beta_logit
        )
        return {
            "memory_prior": encoded["video_prior"],
            "memory_anchored": encoded["video_anchored"],
            "delta": encoded["video_delta"],
            "band_gains": encoded["video_band_gains"],
            "band_gain_map": encoded["video_gain_map"],
            "beta": beta,
            "sigma0": 1.0 - beta,
            "memory_reliability": encoded["video_reliability"],
            "video_tokens": tokens,
            "video_stats": encoded["video_stats"],
            "band_precision": encoded["video_band_precision"],
        }

    def make_initial_state(
        self,
        memory_prior: torch.Tensor,
        noise: torch.Tensor,
        beta: torch.Tensor,
        current: torch.Tensor,
        reliability: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return ``x_sigma0 = beta * prior + (1 - beta) * noise``.

        Reliability and posterior precision already enter the prior mean, so
        the rectified-flow noise level is controlled by the single scalar
        ``beta`` without mixing reliability into the mixture weight.
        """
        weight = beta.float().view(-1, 1, 1, 1, 1)
        state = weight * memory_prior.float() + (1.0 - weight) * noise.float()
        current_f = current.float()
        if current_f.ndim == 4:
            current_f = current_f.unsqueeze(0)
        if current_f.shape[0] == 1 and state.shape[0] > 1:
            current_f = current_f.expand(state.shape[0], -1, -1, -1, -1)
        return torch.cat([current_f, state[:, :, 1:]], dim=2)
