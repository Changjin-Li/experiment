"""Geometry-conditioned cross-visit latent attention fusion.

Manual 3D fusion weights are hand-designed rules over static support and
appearance similarity.  This module replaces those rules with a small learned
attention operator that aggregates the low-frequency latent structures of
several visits per cell:

1. each visit/cell token combines a linear projection of its low-frequency
   latent feature with geometry channels (static support, observed coverage,
   and their product) plus visit-level appearance and quality scalars;
2. a shared local convolutional scorer predicts one attention logit per
   visit and cell, and a softmax over visits gives the per-cell mixing weights;
3. the fused structure is the attention-weighted sum of visit structures, and
   a confidence map combines attention-weighted cross-visit residual variance
   with the effective number of attending visits.

The operator is trained self-supervised by leave-one-visit-out reconstruction:
given the remaining visits and their geometry, it predicts the held-out visit's
low-frequency latent structure.
"""

from __future__ import annotations

import math
import os
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _radial_low_mask(
    height: int,
    width: int,
    bands: int,
    structure_bands: int,
    device: torch.device,
) -> torch.Tensor:
    fy = torch.fft.fftfreq(height, device=device, dtype=torch.float32).abs() * 2.0
    fx = torch.fft.rfftfreq(width, device=device, dtype=torch.float32).abs() * 2.0
    radius = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    radius = radius.clamp(0.0, 1.0)
    edges = torch.linspace(0.0, 1.0, int(bands) + 1, device=device)
    low = torch.zeros_like(radius)
    for band in range(min(int(structure_bands), int(bands))):
        left, right = edges[band], edges[band + 1]
        if band == int(bands) - 1:
            mask = radius >= left
        else:
            mask = (radius >= left) & (radius < right)
        low = low + mask.float()
    return low


def low_frequency_structure(
    latent: torch.Tensor,
    bands: int = 4,
    structure_bands: int = 2,
) -> torch.Tensor:
    """Torch counterpart of ``dcrm.memory.structure.low_frequency_part``."""
    values = latent.float()
    height, width = int(values.shape[-2]), int(values.shape[-1])
    mask = _radial_low_mask(
        height, width, int(bands), int(structure_bands), values.device
    )
    spectrum = torch.fft.rfft2(values, dim=(-2, -1), norm="ortho")
    filtered = spectrum * mask
    return torch.fft.irfft2(
        filtered, s=(height, width), dim=(-2, -1), norm="ortho"
    )


class GeometryConditionedFusion(nn.Module):
    """Small per-cell attention fusion over visit latents and geometry maps."""

    def __init__(
        self,
        channels: int = 48,
        geometry_channels: int = 3,
        scalar_dim: int = 2,
        hidden: int = 32,
        bands: int = 4,
        structure_bands: int = 2,
        confidence_tau: float = 4.0,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.geometry_channels = int(geometry_channels)
        self.scalar_dim = int(scalar_dim)
        self.hidden = int(hidden)
        self.bands = int(bands)
        self.structure_bands = int(structure_bands)
        self.confidence_tau = float(confidence_tau)
        self.latent_proj = nn.Conv2d(self.channels, self.hidden, kernel_size=1)
        self.geometry_proj = nn.Conv2d(
            self.geometry_channels, self.hidden, kernel_size=1
        )
        self.scalar_proj = nn.Linear(self.scalar_dim, self.hidden * 2)
        self.context = nn.Sequential(
            nn.Conv2d(self.hidden * 2, self.hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                self.hidden,
                self.hidden,
                kernel_size=3,
                padding=1,
                groups=self.hidden,
            ),
            nn.GELU(),
        )
        self.score_head = nn.Conv2d(self.hidden, 1, kernel_size=1)
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)

    def config(self) -> dict:
        return {
            "channels": self.channels,
            "geometry_channels": self.geometry_channels,
            "scalar_dim": self.scalar_dim,
            "hidden": self.hidden,
            "bands": self.bands,
            "structure_bands": self.structure_bands,
            "confidence_tau": self.confidence_tau,
        }

    def forward(
        self,
        visit_latents: torch.Tensor,
        geometry: torch.Tensor,
        scalars: torch.Tensor,
        *,
        return_attention: bool = False,
        return_stats: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Fuse ``[N,C,T,h,w]`` or ``[B,N,C,T,h,w]`` visit latents."""
        single = visit_latents.ndim == 5
        if single:
            visit_latents = visit_latents.unsqueeze(0)
            geometry = geometry.unsqueeze(0)
            scalars = scalars.unsqueeze(0)
        if visit_latents.ndim != 6:
            raise ValueError(
                f"visit_latents must be 5-D or 6-D, got {tuple(visit_latents.shape)}"
            )
        batch, n_visits, channels, frames, height, width = visit_latents.shape
        if channels != self.channels:
            raise ValueError(
                f"expected {self.channels} latent channels, got {channels}"
            )
        low = low_frequency_structure(
            visit_latents, self.bands, self.structure_bands
        )
        geometry_values = geometry.float()
        if (
            geometry_values.ndim != 6
            or geometry_values.shape[:2] != (batch, n_visits)
        ):
            raise ValueError(
                f"geometry shape {tuple(geometry.shape)} incompatible with "
                f"batch={batch}, n_visits={n_visits}"
            )
        if geometry_values.shape[2] != self.geometry_channels:
            raise ValueError(
                f"expected {self.geometry_channels} geometry channels, "
                f"got {geometry_values.shape[2]}"
            )
        geometry_maps = geometry_values.permute(0, 1, 3, 2, 4, 5)
        geometry_flat = geometry_maps.reshape(
            batch * n_visits * frames,
            self.geometry_channels,
            int(geometry_maps.shape[-2]),
            int(geometry_maps.shape[-1]),
        )
        low_flat = low.reshape(batch * n_visits * frames, channels, height, width)
        latent_tokens = self.latent_proj(low_flat).reshape(
            batch, n_visits, frames, self.hidden, height, width
        )
        geometry_tokens = self.geometry_proj(geometry_flat).reshape(
            batch, n_visits, frames, self.hidden, height, width
        )
        scalar_values = scalars.float()
        if scalar_values.ndim != 3 or scalar_values.shape[:2] != (
            batch,
            n_visits,
        ):
            raise ValueError(
                f"scalars shape {tuple(scalars.shape)} incompatible with "
                f"batch={batch}, n_visits={n_visits}"
            )
        if scalar_values.shape[2] != self.scalar_dim:
            raise ValueError(
                f"expected {self.scalar_dim} scalar features, "
                f"got {scalar_values.shape[2]}"
            )
        scalar_tokens = self.scalar_proj(scalar_values).reshape(
            batch, n_visits, 1, self.hidden * 2, 1, 1
        )
        tokens = torch.cat([latent_tokens, geometry_tokens], dim=3)
        tokens = tokens + scalar_tokens
        token_flat = tokens.reshape(
            batch * n_visits * frames, self.hidden * 2, height, width
        )
        scores = self.score_head(self.context(token_flat)).reshape(
            batch, n_visits, frames, height, width
        )
        attention = torch.softmax(scores, dim=1)
        fused = (
            attention[:, :, None].float() * low.float()
        ).sum(dim=1)
        residual = low.float() - fused[:, None]
        variance = (
            attention[:, :, None].float() * residual.pow(2)
        ).sum(dim=1).mean(dim=1)
        signal_scale = (
            fused.pow(2)
            .mean(dim=(1, 2, 3, 4))
            .clamp_min(1e-6)
            .view(batch, 1, 1, 1)
        )
        variance_confidence = torch.exp(
            -variance
            / max(float(self.confidence_tau), 1e-6)
            / signal_scale
        )
        effective = 1.0 / attention.pow(2).sum(dim=1).clamp_min(1e-8)
        effective_confidence = effective / (effective + 1.0)
        confidence = torch.clamp(
            variance_confidence * effective_confidence, 0.0, 1.0
        )
        output = {
            "structure": fused,
            "confidence": confidence,
        }
        if return_attention:
            output["attention"] = attention
        if return_stats:
            probability = attention.clamp_min(1e-8)
            entropy = -(probability * probability.log()).sum(dim=1)
            normalizer = max(math.log(float(max(n_visits, 2))), 1e-6)
            output["attention_stats"] = {
                "mean_max_attention": float(
                    attention.max(dim=1).values.mean().detach()
                ),
                "mean_normalized_entropy": float(
                    (entropy / normalizer).mean().detach()
                ),
            }
        if single:
            output["structure"] = output["structure"].squeeze(0)
            output["confidence"] = output["confidence"].squeeze(0)
            if "attention" in output:
                output["attention"] = output["attention"].squeeze(0)
        return output


def save_attention_checkpoint(
    path: str,
    module: GeometryConditionedFusion,
    extra: dict | None = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "state_dict": module.state_dict(),
        "config": module.config(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


_MODULE_CACHE: dict[tuple[str, str], GeometryConditionedFusion] = {}


def load_attention_module(
    path: str, device: str = "cpu"
) -> GeometryConditionedFusion:
    key = (os.path.abspath(path), str(device))
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    module = GeometryConditionedFusion(**payload["config"])
    module.load_state_dict(payload["state_dict"])
    module.to(device)
    module.eval()
    _MODULE_CACHE[key] = module
    return module


def fuse_with_attention_checkpoint(
    checkpoint_path: str,
    visit_latents: Sequence[np.ndarray],
    static_maps: Sequence[np.ndarray],
    observed_maps: Sequence[np.ndarray],
    appearance_weights: Sequence[float] | np.ndarray,
    visit_qualities: Sequence[float],
    *,
    device: str = "cpu",
) -> dict | None:
    """Run a trained attention fusion module on numpy memory arrays."""
    if not visit_latents:
        return None
    module = load_attention_module(checkpoint_path, device=device)
    latents = np.stack(
        [np.asarray(item, dtype=np.float32) for item in visit_latents], axis=0
    )
    static = np.stack(
        [np.asarray(item, dtype=np.float32) for item in static_maps], axis=0
    )
    observed = np.stack(
        [np.asarray(item, dtype=np.float32) for item in observed_maps], axis=0
    )
    geometry = np.stack(
        [static, observed, static * observed], axis=1
    ).astype(np.float32)
    appearance = np.asarray(appearance_weights, dtype=np.float32).reshape(-1)
    qualities = np.asarray(visit_qualities, dtype=np.float32).reshape(-1)
    scalars = np.stack([appearance, qualities], axis=1).astype(np.float32)
    with torch.no_grad():
        output = module(
            torch.from_numpy(latents).to(device),
            torch.from_numpy(geometry).to(device),
            torch.from_numpy(scalars).to(device),
            return_stats=True,
        )
    structure = output["structure"].detach().float().cpu().numpy()
    confidence = output["confidence"].detach().float().cpu().numpy()
    return {
        "structure": structure,
        "confidence": confidence,
        "attention_stats": output["attention_stats"],
        "structure_bands": module.structure_bands,
        "bands": module.bands,
    }
