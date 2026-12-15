"""Multi-visit structural consensus for route memories.

Repeated traversals of the same route segment are already aligned in progress
by :func:`dcrm.memory.segments.extract_visit`, so their encoded latent clips
form repeated observations of the same scene structure.  The fusion extracts
the reliable shared signal by:

1. decomposing each visit clip into radial spatial-frequency bands;
2. aggregating all visit bands with robust quality weights around the
   cross-visit median, which suppresses single-visit outliers;
3. estimating a per-element confidence map from the weighted cross-visit
   residual variance, so dynamic or inconsistent regions receive less update;
4. blending the consensus bands into the appearance prototype with a
   confidence-scaled spectral weight, keeping part of the prototype anchor
   while injecting the denoised multi-visit structure.
"""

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
    latent: np.ndarray, bands: int = 4, structure_bands: int = 4
) -> np.ndarray:
    """Keep the first ``structure_bands`` radial frequency bands."""
    array = np.asarray(latent, dtype=np.float32)
    height, width = array.shape[-2:]
    masks = _band_masks(height, width, bands)
    low_mask = np.sum(masks[: max(int(structure_bands), 1)], axis=0)
    spectrum = _fft2(array)
    return _ifft2(spectrum * low_mask[None, None, :, :], height, width)


def fuse_structure_with_confidence(
    latents: Sequence[np.ndarray],
    qualities: Sequence[float] | None = None,
    bands: int = 4,
    structure_bands: int = 4,
    robust_tau: float = 4.0,
    variance_tau: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(fused_structure, confidence_map, consistency)``.

    ``confidence_map`` has shape ``[T, h, w]`` and softly suppresses regions
    with high cross-visit residual variance.
    """
    if not latents:
        raise ValueError("at least one visit latent is required")
    structure = np.stack(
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
        fused = structure[0]
        confidence = np.ones(fused.shape[1:], dtype=np.float32)
        return fused, confidence, 1.0
    median = np.median(structure, axis=0)
    median_energy = float(np.mean(median**2).clip(1e-6))
    distances = np.asarray(
        [
            float(np.mean((sample - median) ** 2)) / median_energy
            for sample in structure
        ],
        dtype=np.float32,
    )
    weights = base_weights * np.exp(-distances / max(float(robust_tau), 1e-6))
    total = float(weights.sum())
    if total <= 1e-8:
        weights = np.ones(len(latents), dtype=np.float32) / len(latents)
    else:
        weights = weights / total
    fused = np.sum(
        structure * weights[:, None, None, None, None], axis=0
    ).astype(np.float32)
    residuals = structure - fused[None]
    variance = np.sum(
        residuals**2 * weights[:, None, None, None, None], axis=0
    )  # [C, T, h, w]
    variance = variance.mean(axis=0)  # [T, h, w], shared across channels
    signal_scale = float(np.mean(fused**2).clip(1e-6))
    confidence = np.exp(
        -variance / max(float(variance_tau) * signal_scale, 1e-6)
    ).astype(np.float32)
    consistency = float(
        np.exp(-float(np.mean(distances)) / max(float(robust_tau), 1e-6))
    )
    return fused, confidence, max(0.0, min(1.0, consistency))


def fuse_structure_latents(
    latents: Sequence[np.ndarray],
    qualities: Sequence[float] | None = None,
    bands: int = 4,
    structure_bands: int = 4,
    robust_tau: float = 4.0,
) -> tuple[np.ndarray, float]:
    """Backward-compatible wrapper returning ``(fused_structure, consistency)``."""
    fused, _, consistency = fuse_structure_with_confidence(
        latents,
        qualities=qualities,
        bands=bands,
        structure_bands=structure_bands,
        robust_tau=robust_tau,
    )
    return fused, consistency


def fuse_prototype_with_structure(
    prototype: np.ndarray,
    structure_low: np.ndarray,
    bands: int = 4,
    structure_bands: int = 4,
    structure_weight: float = 0.9,
    confidence_map: np.ndarray | None = None,
    band_decay: float = 1.0,
) -> np.ndarray:
    """Blend consensus structure into a prototype with confidence.

    Band ``b`` receives effective weight
    ``structure_weight * band_decay**b * confidence_map``.
    """
    array = np.asarray(prototype, dtype=np.float32)
    structure = np.asarray(structure_low, dtype=np.float32)
    if array.shape != structure.shape:
        raise ValueError(
            f"prototype shape {array.shape} != structure shape {structure.shape}"
        )
    height, width = array.shape[-2:]
    masks = _band_masks(height, width, bands)
    prototype_spec = _fft2(array)
    structure_spec = _fft2(structure)
    if confidence_map is None:
        confidence = np.ones(array.shape[1:], dtype=np.float32)
    else:
        confidence = np.asarray(confidence_map, dtype=np.float32)
        if confidence.shape != array.shape[1:]:
            raise ValueError(
                f"confidence shape {confidence.shape} != expected {array.shape[1:]}"
            )
    confidence = np.clip(confidence, 0.0, 1.0)[None, :, :, :]  # broadcast channels
    fused_spec = np.zeros_like(prototype_spec)
    max_band = min(int(structure_bands), len(masks))
    for band in range(len(masks)):
        mask = masks[band]
        if band < max_band:
            prototype_band = _ifft2(prototype_spec * mask[None, None, :, :], height, width)
            structure_band = _ifft2(structure_spec * mask[None, None, :, :], height, width)
            band_weight = float(structure_weight) * max(float(band_decay), 1e-6) ** band
            alpha = np.clip(band_weight * confidence, 0.0, 1.0)
            blended = prototype_band + alpha * (structure_band - prototype_band)
            fused_spec = fused_spec + _fft2(blended) * mask[None, None, :, :]
        else:
            fused_spec = fused_spec + prototype_spec * mask[None, None, :, :]
    return _ifft2(fused_spec, height, width)


def fuse_prototype_from_visits(
    prototype: np.ndarray,
    visit_latents: Sequence[np.ndarray],
    qualities: Sequence[float] | None,
    bands: int = 4,
    structure_bands: int = 4,
    structure_weight: float = 0.9,
    band_decay: float = 1.0,
    variance_tau: float = 4.0,
    consistency_tau: float = 4.0,
) -> np.ndarray:
    """Build a confidence-aware multi-visit consensus memory for a prototype."""
    if not visit_latents:
        return np.asarray(prototype, dtype=np.float32)
    prototype_array = np.asarray(prototype, dtype=np.float32)
    structure_low, confidence_map, _ = fuse_structure_with_confidence(
        [np.asarray(visit, dtype=np.float32) for visit in visit_latents],
        qualities=qualities,
        bands=bands,
        structure_bands=structure_bands,
        robust_tau=consistency_tau,
        variance_tau=variance_tau,
    )
    return fuse_prototype_with_structure(
        prototype_array,
        structure_low,
        bands=bands,
        structure_bands=structure_bands,
        structure_weight=structure_weight,
        confidence_map=confidence_map,
        band_decay=band_decay,
    )
