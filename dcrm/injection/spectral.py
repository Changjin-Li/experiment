"""Spatial-frequency band decomposition for spectral memory injection."""

from __future__ import annotations

from typing import Optional

import torch


def radial_band_masks(
    height: int,
    width: int,
    bands: int,
    device: torch.device,
) -> torch.Tensor:
    """Binary radial frequency masks ``[bands, 1, 1, 1, h, w//2+1]`` summing to one."""
    if bands <= 0:
        raise ValueError("bands must be positive")
    fy = torch.fft.fftfreq(height, device=device, dtype=torch.float32).abs() * 2.0
    fx = torch.fft.rfftfreq(width, device=device, dtype=torch.float32).abs() * 2.0
    radius = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).clamp(0.0, 1.0)
    edges = torch.linspace(0.0, 1.0, int(bands) + 1, device=device, dtype=torch.float32)
    masks = []
    for band in range(int(bands)):
        left, right = edges[band], edges[band + 1]
        if band == int(bands) - 1:
            mask = radius >= left
        else:
            mask = (radius >= left) & (radius < right)
        masks.append(mask.float().view(1, 1, 1, height, width // 2 + 1))
    return torch.stack(masks, dim=0)


def apply_band_filter(
    latents: torch.Tensor,
    weights: torch.Tensor,
    masks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply per-band, per-frame gains in the 2D spatial frequency domain.

    ``latents`` is ``[B, C, T, h, w]`` and ``weights`` is ``[B, bands, T]`` or
    ``[B, bands]``. The operation is a linear spectral operator ``sum_b w_b P_b``
    applied frame-by-frame.
    """
    if latents.ndim != 5:
        raise ValueError(f"latents must be 5-D, got shape {tuple(latents.shape)}")
    batch, _, frames, height, width = latents.shape
    if masks is None:
        masks = radial_band_masks(height, width, weights.shape[1], latents.device)
    if weights.ndim == 2:
        weights = weights.unsqueeze(-1)
    if weights.ndim != 3 or weights.shape[0] != batch or weights.shape[2] != frames:
        raise ValueError(
            f"weights shape {tuple(weights.shape)} incompatible with "
            f"latents {tuple(latents.shape)}"
        )
    spectrum = torch.fft.rfft2(latents.float(), dim=(-2, -1), norm="ortho")
    filtered = torch.zeros_like(spectrum)
    for band in range(int(weights.shape[1])):
        band_weight = weights[:, band].to(device=spectrum.device, dtype=spectrum.dtype)
        band_weight = band_weight.view(batch, 1, frames, 1, 1)
        filtered = filtered + spectrum * band_weight * masks[band]
    out = torch.fft.irfft2(filtered, s=(height, width), norm="ortho")
    return out.to(latents.dtype)


def low_pass_latent(
    latents: torch.Tensor,
    keep_bands: int,
    bands: int = 4,
    masks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Keep only the lowest ``keep_bands`` radial frequency bands of a latent.

    Single-visit memories have no multi-visit 3D static validation, so only
    their coarse low-frequency structure is passed to the memory adapter.
    """
    if latents.ndim != 5:
        raise ValueError(f"latents must be 5-D, got shape {tuple(latents.shape)}")
    if bands <= 0:
        raise ValueError("bands must be positive")
    keep = int(max(0, min(int(keep_bands), int(bands))))
    if keep >= bands:
        return latents
    batch, _, frames, height, width = latents.shape
    if masks is None:
        masks = radial_band_masks(height, width, int(bands), latents.device)
    weights = torch.zeros(
        batch, int(bands), frames, device=latents.device, dtype=torch.float32
    )
    if keep > 0:
        weights[:, :keep, :] = 1.0
    return apply_band_filter(latents, weights, masks=masks)


def band_relative_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    masks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-band normalised mean squared error, shape ``[B, bands]``."""
    if prediction.shape != target.shape or prediction.ndim != 5:
        raise ValueError("prediction and target must be matching 5-D tensors")
    height, width = prediction.shape[-2:]
    if masks is None:
        bands = 4
        masks = radial_band_masks(height, width, bands, prediction.device)
    diff = prediction.float() - target.float()
    diff_spec = torch.fft.rfft2(diff, dim=(-2, -1), norm="ortho")
    target_spec = torch.fft.rfft2(target.float(), dim=(-2, -1), norm="ortho")
    ratios = []
    for band in range(int(masks.shape[0])):
        mask = masks[band]
        numerator = (diff_spec * mask).abs().pow(2).mean(dim=(1, 2, 3, 4))
        denominator = (target_spec * mask).abs().pow(2).mean(dim=(1, 2, 3, 4))
        ratios.append(numerator / denominator.clamp_min(1e-6))
    return torch.stack(ratios, dim=1)
