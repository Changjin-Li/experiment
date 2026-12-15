"""Multi-visit low-frequency structural fusion for route memories."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _band_masks(height: int, width: int, bands: int) -> list[np.ndarray]:
    fy = np.abs(np.fft.fftfreq(height) * 2.0)
    fx = np.abs(np.fft.rfftfreq(width) * 2.0)
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    radius = np.clip(radius, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, int(bands) + 1)
    masks = []
    for band in range(int(bands)):
        left, right = edges[band], edges[band + 1]
        if band == int(bands) - 1:
            mask = radius >= left
        else:
            mask = (radius >= left) & (radius < right)
        masks.append(mask.astype(np.float32))
    return masks


def _fft2(array: np.ndarray) -> np.ndarray:
    return np.fft.rfft2(array, axes=(-2, -1), norm="ortho")


def _ifft2(spectrum: np.ndarray, height: int, width: int) -> np.ndarray:
    return np.fft.irfft2(
        spectrum, s=(height, width), axes=(-2, -1), norm="ortho"
    ).astype(np.float32)


def low_frequency_part(
    latent: np.ndarray, bands: int = 4, structure_bands: int = 2
) -> np.ndarray:
    """Keep only the first ``structure_bands`` radial frequency bands."""
    array = np.asarray(latent, dtype=np.float32)
    height, width = array.shape[-2:]
    masks = _band_masks(height, width, bands)
    low_mask = np.sum(masks[: max(int(structure_bands), 1)], axis=0)
    spectrum = _fft2(array)
    return _ifft2(spectrum * low_mask[None, None, :, :], height, width)


def fuse_structure_latents(
    latents: Sequence[np.ndarray],
    qualities: Sequence[float] | None = None,
    bands: int = 4,
    structure_bands: int = 2,
    robust_tau: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Robustly aggregate low-frequency structure across multiple visits.

    Returns the fused low-frequency latent and a scalar cross-visit consistency
    score in ``[0, 1]``.
    """
    if not latents:
        raise ValueError("at least one visit latent is required")
    lows = np.stack(
        [
            low_frequency_part(latent, bands=bands, structure_bands=structure_bands)
            for latent in latents
        ],
        axis=0,
    )
    if qualities is None:
        base_weights = np.ones(len(latents), dtype=np.float32)
    else:
        base_weights = np.asarray(qualities, dtype=np.float32).clip(1e-4, None)
    if len(latents) == 1:
        return lows[0], 1.0
    median = np.median(lows, axis=0)
    median_energy = float(np.mean(median**2).clip(1e-6))
    distances = np.asarray(
        [
            float(np.mean((low - median) ** 2)) / median_energy
            for low in lows
        ],
        dtype=np.float32,
    )
    robust_weights = base_weights * np.exp(
        -distances / max(float(robust_tau), 1e-6)
    )
    total = float(robust_weights.sum())
    if total <= 1e-8:
        weights = np.ones(len(latents), dtype=np.float32) / len(latents)
    else:
        weights = robust_weights / total
    fused = np.sum(
        lows * weights[:, None, None, None, None], axis=0
    ).astype(np.float32)
    consistency = float(np.exp(-float(np.mean(distances)) / max(float(robust_tau), 1e-6)))
    return fused, max(0.0, min(1.0, consistency))


def fuse_prototype_with_structure(
    prototype: np.ndarray,
    structure_low: np.ndarray,
    bands: int = 4,
    structure_bands: int = 2,
    structure_weight: float = 0.5,
) -> np.ndarray:
    """Replace low-frequency bands of a prototype with fused multi-visit structure."""
    array = np.asarray(prototype, dtype=np.float32)
    structure = np.asarray(structure_low, dtype=np.float32)
    if array.shape != structure.shape:
        raise ValueError(
            f"prototype shape {array.shape} != structure shape {structure.shape}"
        )
    height, width = array.shape[-2:]
    masks = _band_masks(height, width, bands)
    low_mask = np.sum(masks[: max(int(structure_bands), 1)], axis=0)
    prototype_spec = _fft2(array)
    structure_spec = _fft2(structure) * low_mask[None, None, :, :]
    alpha = float(np.clip(structure_weight, 0.0, 1.0))
    fused_spec = (
        prototype_spec * (1.0 - low_mask[None, None, :, :])
        + ((1.0 - alpha) * prototype_spec + alpha * structure_spec)
        * low_mask[None, None, :, :]
    )
    return _ifft2(fused_spec, height, width)


def fuse_prototype_from_visits(
    prototype: np.ndarray,
    visit_latents: Sequence[np.ndarray],
    qualities: Sequence[float] | None,
    bands: int = 4,
    structure_bands: int = 2,
    structure_weight: float = 0.5,
) -> np.ndarray:
    """Build fused multi-visit structural memory for a prototype."""
    if not visit_latents:
        return np.asarray(prototype, dtype=np.float32)
    structure_low, _ = fuse_structure_latents(
        visit_latents,
        qualities=qualities,
        bands=bands,
        structure_bands=structure_bands,
    )
    return fuse_prototype_with_structure(
        prototype,
        structure_low,
        bands=bands,
        structure_bands=structure_bands,
        structure_weight=structure_weight,
    )
