"""Spatial frequency band utilities for spectral memory initialization."""

from __future__ import annotations

import torch


def radial_band_masks(
    height: int,
    width: int,
    bands: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return normalized radial frequency masks of shape ``[bands,H,W//2+1]``."""
    bands = int(bands)
    if bands <= 0:
        raise ValueError(f"bands must be positive, got {bands}")
    fy = torch.fft.fftfreq(int(height), device=device, dtype=torch.float32)[:, None]
    fx = torch.fft.rfftfreq(int(width), device=device, dtype=torch.float32)[None, :]
    radius = torch.sqrt(fy * fy + fx * fx)
    radius = radius / radius.max().clamp_min(1e-6)
    edges = torch.linspace(0.0, 1.0, bands + 1, device=device, dtype=torch.float32)
    masks = []
    for index in range(bands):
        lower = edges[index]
        upper = edges[index + 1]
        if index == bands - 1:
            mask = (radius >= lower) & (radius <= upper)
        else:
            mask = (radius >= lower) & (radius < upper)
        masks.append(mask.to(dtype=dtype))
    return torch.stack(masks, dim=0)


def split_bands(
    tensor: torch.Tensor, masks: torch.Tensor
) -> list[torch.Tensor]:
    """Split the last two spatial dims of a 5-D tensor into radial bands."""
    if tensor.ndim != 5:
        raise ValueError(f"expected 5-D tensor, got {tuple(tensor.shape)}")
    height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
    spectrum = torch.fft.rfft2(tensor.float(), dim=(-2, -1))
    bands = []
    for index in range(masks.shape[0]):
        mask = masks[index].to(device=spectrum.device, dtype=spectrum.dtype)
        mask = mask[None, None, None, :, :]
        band = torch.fft.irfft2(
            spectrum * mask, s=(height, width), dim=(-2, -1)
        )
        bands.append(band.to(dtype=tensor.dtype))
    return bands


def combine_bands(
    bands: list[torch.Tensor], weights: torch.Tensor
) -> torch.Tensor:
    """Combine spatial bands with per-sample scalar weights ``[B,bands]``."""
    if len(bands) != int(weights.shape[1]):
        raise ValueError(
            f"band count {len(bands)} != weight count {weights.shape[1]}"
        )
    output = torch.zeros_like(bands[0])
    for index, band in enumerate(bands):
        weight = weights[:, index].to(
            device=band.device, dtype=band.dtype
        ).view(-1, 1, 1, 1, 1)
        output = output + band * weight
    return output
