"""Bayesian posterior construction for static-scene latent memories.

The original pipeline stores one fused latent clip and a scalar static
reliability map per cell.  That is enough for heuristic blending but it cannot
express how much a remembered cell or spatial-frequency band should be trusted
when initializing a rectified-flow latent state.  This module upgrades the
memory representation in three ways:

1. multi-visit latent observations are fused with robust precision weights,
   producing a posterior mean, a per-cell variance and a consistency score;
2. spectral-band posteriors summarise the reliability of coarse and fine
   spatial-frequency content separately, matching the frequency structure of
   video diffusion latents;
3. the VGGT static render is fused with the appearance prototype as a
   two-component posterior mixture, so the stored variance accounts for both
   within-component uncertainty and prototype/static disagreement.

All functions are NumPy based and keep the existing fused-clip schema
backward-compatible by adding optional ``variance`` and ``band_precision``
fields.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def radial_band_masks_np(
    height: int,
    width: int,
    bands: int,
) -> np.ndarray:
    """Binary radial frequency masks ``[bands, h, w//2+1]``."""
    if bands <= 0:
        raise ValueError("bands must be positive")
    fy = np.abs(np.fft.fftfreq(height)) * 2.0
    fx = np.abs(np.fft.rfftfreq(width)) * 2.0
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
    return np.stack(masks, axis=0)


def spectral_precision_summary(
    latent: np.ndarray,
    reliability: np.ndarray | None = None,
    bands: int = 4,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(band_precision, band_energy)`` with shape ``[bands, T]``.

    ``band_precision`` is the energy-weighted mean reliability of the latent
    content in each radial spatial-frequency band.  It lies in ``[0, 1]`` and
    directly reflects which frequencies are supported by static 3D evidence.
    """
    array = np.asarray(latent, dtype=np.float32)
    if array.ndim == 3:
        array = array[None]
    if array.ndim != 4:
        raise ValueError(f"latent must be [C,T,h,w] or [T,h,w], got {array.shape}")
    channels, frames, height, width = array.shape
    if reliability is None:
        rel = np.ones((frames, height, width), dtype=np.float32)
    else:
        rel = np.asarray(reliability, dtype=np.float32)
        if rel.shape != (frames, height, width):
            raise ValueError(
                f"reliability shape {rel.shape} != expected {(frames, height, width)}"
            )
    rel = np.clip(np.nan_to_num(rel, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    masks = radial_band_masks_np(height, width, int(bands))
    precision = np.zeros((int(bands), frames), dtype=np.float32)
    energy = np.zeros((int(bands), frames), dtype=np.float32)
    for frame in range(frames):
        spectrum = np.fft.rfft2(
            array[:, frame].astype(np.float64), axes=(-2, -1), norm="ortho"
        )
        reliability_frame = rel[frame].astype(np.float64)
        for band in range(int(bands)):
            band_spec = spectrum * masks[band][None]
            band_image = np.fft.irfft2(
                band_spec, s=(height, width), axes=(-2, -1), norm="ortho"
            )
            power = np.mean(band_image**2, axis=0)
            total = float(power.sum())
            energy[band, frame] = float(power.mean())
            if total <= eps:
                precision[band, frame] = 0.0
                continue
            precision[band, frame] = float(
                np.sum(power * reliability_frame) / total
            )
    return precision.astype(np.float32), energy.astype(np.float32)


def derive_variance_from_reliability(
    reliability: np.ndarray,
    variance_floor: float = 0.02,
    variance_scale: float = 0.25,
    min_reliability: float = 0.05,
) -> np.ndarray:
    """Convert a static reliability map into a latent observation variance."""
    rel = np.clip(
        np.nan_to_num(
            np.asarray(reliability, dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )
    return (
        float(variance_floor)
        + float(variance_scale) * (1.0 - rel) / np.maximum(rel, float(min_reliability))
    ).astype(np.float32)


def retime_latent_numpy(
    array: np.ndarray,
    retime,
    retime_frames: int,
) -> np.ndarray:
    """NumPy counterpart of :func:`memwam.memflow.action_utils.retime_latent`.

    The temporal axis is ``-3`` for both ``[T,h,w]`` and ``[C,T,h,w]`` arrays.
    """
    values = np.asarray(array, dtype=np.float32)
    if retime is None:
        return values
    frames = int(values.shape[-3])
    if frames <= 1:
        return values
    schedule = np.asarray(retime, dtype=np.float64).reshape(-1)
    if schedule.size == 0:
        return values
    retime_frames = max(int(retime_frames), 2)
    target = np.linspace(0.0, float(retime_frames - 1), frames)
    left = np.clip(np.floor(target).astype(np.int64), 0, retime_frames - 1)
    right = np.clip(left + 1, 0, retime_frames - 1)
    weight = target - left.astype(np.float64)
    source_pixel = schedule[left] * (1.0 - weight) + schedule[right] * weight
    source = source_pixel / max(float(retime_frames - 1), 1.0) * float(frames - 1)
    source = np.clip(source, 0.0, float(frames - 1))
    low = np.floor(source).astype(np.int64)
    high = np.clip(low + 1, 0, frames - 1)
    alpha = (source - low.astype(np.float64)).reshape(
        (1,) * (values.ndim - 3) + (frames, 1, 1)
    )
    low_values = np.take(values, low, axis=-3)
    high_values = np.take(values, high, axis=-3)
    return (low_values * (1.0 - alpha) + high_values * alpha).astype(np.float32)


def multi_visit_latent_posterior(
    visit_latents: Sequence[np.ndarray],
    qualities: Sequence[float] | None = None,
    *,
    bands: int = 4,
    robust_tau: float = 4.0,
    variance_tau: float = 4.0,
    variance_floor: float = 0.02,
    agreement_tau: float = 4.0,
) -> dict:
    """Fuse visit latents into a mean/variance posterior with spectral weights."""
    if len(visit_latents) == 0:
        raise ValueError("at least one visit latent is required")
    stack = np.stack(
        [np.asarray(item, dtype=np.float32) for item in visit_latents], axis=0
    )
    if stack.ndim != 5:
        raise ValueError(f"visit latents must be [C,T,h,w], got {stack.shape}")
    n_visits = int(stack.shape[0])
    if qualities is None:
        base_weights = np.ones(n_visits, dtype=np.float64)
    else:
        base_weights = np.clip(
            np.asarray(qualities, dtype=np.float64).reshape(-1), 1e-4, None
        )
        if base_weights.size != n_visits:
            raise ValueError(
                f"quality count {base_weights.size} != visit count {n_visits}"
            )
    base_weights = base_weights / max(float(base_weights.sum()), 1e-8)
    if n_visits == 1:
        mean = stack[0]
        visit_variance = np.zeros_like(mean)
        reliability = np.ones(mean.shape[1:], dtype=np.float32)
        consistency = 1.0
        effective_sample_size = 1.0
    else:
        median = np.median(stack, axis=0)
        signal_scale = float(np.mean(median.astype(np.float64) ** 2)) + 1e-6
        distances = np.asarray(
            [
                float(np.mean((sample - median) ** 2)) / signal_scale
                for sample in stack
            ],
            dtype=np.float64,
        )
        robust_weights = base_weights * np.exp(
            -distances / max(float(robust_tau), 1e-6)
        )
        if float(robust_weights.sum()) <= 1e-10:
            robust_weights = base_weights
        robust_weights = robust_weights / max(float(robust_weights.sum()), 1e-10)
        mean = np.sum(
            stack * robust_weights[:, None, None, None, None], axis=0
        ).astype(np.float32)
        residuals = stack - mean[None]
        element_variance = np.sum(
            residuals**2 * robust_weights[:, None, None, None, None], axis=0
        )
        visit_variance = element_variance.mean(axis=0).astype(np.float32)
        signal_scale = float(np.mean(mean.astype(np.float64) ** 2)) + 1e-6
        consistency_map = np.exp(
            -visit_variance / max(float(variance_tau) * signal_scale, 1e-6)
        ).astype(np.float32)
        robust_distance = float(np.sum(robust_weights * distances))
        agreement = np.exp(
            -robust_distance / max(float(agreement_tau), 1e-6)
        )
        reliability = np.clip(
            consistency_map * float(np.clip(agreement, 0.0, 1.0)), 0.0, 1.0
        )
        consistency = float(np.clip(agreement, 0.0, 1.0))
        effective_sample_size = float(
            1.0 / max(float(np.sum(robust_weights**2)), 1e-8)
        )
    effective_sample_size = max(effective_sample_size, 1.0)
    uncertainty = np.maximum(
        visit_variance * (1.0 + 1.0 / effective_sample_size) + float(variance_floor),
        float(variance_floor),
    ).astype(np.float32)
    band_precision, band_energy = spectral_precision_summary(
        mean, reliability, bands=int(bands)
    )
    return {
        "latent": mean.astype(np.float32),
        "reliability": reliability.astype(np.float32),
        "variance": uncertainty,
        "visit_variance": visit_variance.astype(np.float32),
        "band_precision": band_precision,
        "band_energy": band_energy,
        "consistency": float(consistency),
        "effective_sample_size": float(effective_sample_size),
    }


def compose_static_posterior(
    prototype_latent: np.ndarray,
    rendered_latent: np.ndarray,
    rendered_confidence: np.ndarray,
    *,
    rendered_variance: np.ndarray | None = None,
    prototype_variance: np.ndarray | None = None,
    reliability_target: float = 0.5,
    replacement_weight: float = 1.0,
    reliability_scale: float = 1.0,
    prior_variance: float = 0.25,
    observation_variance_floor: float = 0.02,
    band_count: int = 4,
) -> dict:
    """Fuse the 3D static render into the prototype as a posterior mixture.

    The posterior mean is the reliability-weighted mixture
    ``(1 - c) * prototype + c * rendered`` with
    ``c = clip(replacement_weight * reliability, 0, 1)``.  Its variance combines
    within-component variance and between-component disagreement, so a cell
    where the prototype and the 3D render disagree keeps a large uncertainty
    and receives a smaller memory weight during latent initialization.
    """
    prototype = np.asarray(prototype_latent, dtype=np.float32)
    rendered = np.asarray(rendered_latent, dtype=np.float32)
    confidence = np.maximum(np.asarray(rendered_confidence, dtype=np.float32), 0.0)
    if prototype.shape != rendered.shape:
        raise ValueError(
            f"prototype shape {prototype.shape} != rendered shape {rendered.shape}"
        )
    cell_shape = prototype.shape[1:]
    if confidence.shape != cell_shape:
        raise ValueError(
            f"confidence shape {confidence.shape} != expected {cell_shape}"
        )
    target = max(float(reliability_target), 1e-4)
    reliability = np.clip(confidence / target, 0.0, 1.0)
    reliability = np.clip(
        reliability * float(np.clip(reliability_scale, 0.0, 1.0)), 0.0, 1.0
    ).astype(np.float32)
    weight = np.clip(float(replacement_weight) * reliability, 0.0, 1.0)
    mean = prototype + weight[None] * (rendered - prototype)
    if rendered_variance is None:
        observation_variance = np.full(cell_shape, float(observation_variance_floor))
    else:
        observation_variance = np.asarray(rendered_variance, dtype=np.float32)
        if observation_variance.shape != cell_shape:
            raise ValueError(
                f"rendered variance shape {observation_variance.shape} "
                f"!= expected {cell_shape}"
            )
        observation_variance = observation_variance + float(observation_variance_floor)
    if prototype_variance is None:
        prior_variance = np.full(cell_shape, float(prior_variance), dtype=np.float32)
    else:
        prior_variance = np.asarray(prototype_variance, dtype=np.float32)
        if prior_variance.shape != cell_shape:
            raise ValueError(
                f"prototype variance shape {prior_variance.shape} "
                f"!= expected {cell_shape}"
            )
        prior_variance = prior_variance + float(prior_variance_floor)
    disagreement = np.mean((rendered - prototype) ** 2, axis=0)
    posterior_variance = (
        weight * observation_variance
        + (1.0 - weight) * prior_variance
        + weight * (1.0 - weight) * disagreement
    ).astype(np.float32)
    precision = 1.0 / np.maximum(posterior_variance, 1e-4)
    precision = np.clip(precision / (precision.max() + 1e-6), 0.0, 1.0)
    band_precision, band_energy = spectral_precision_summary(
        mean, reliability, bands=int(band_count)
    )
    return {
        "latent": mean.astype(np.float32),
        "reliability": reliability,
        "variance": posterior_variance,
        "precision": precision.astype(np.float32),
        "band_precision": band_precision,
        "band_energy": band_energy,
        "coverage": float((reliability > 0.05).mean()),
        "mean_reliability": float(reliability.mean()),
        "mean_variance": float(posterior_variance.mean()),
    }
