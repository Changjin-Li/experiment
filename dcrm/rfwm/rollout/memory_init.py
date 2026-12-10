"""Memory-based rollout initialization.

A place prototype stores the latent clip of a previous traversal. Initializing a
rollout from it directly is brittle because visits differ in pose and speed, so
the prototype is transplanted as a *future delta*:

    z[0] = current frame
    z[t] = current frame + (prototype[t] - prototype[0])

This keeps the current observation while reusing the remembered future.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _as_bcthw(latents: np.ndarray) -> np.ndarray:
    """Normalize a latent clip to ``[C, T, H, W]``."""
    z = np.asarray(latents, dtype=np.float32)
    if z.ndim == 5:
        if z.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got {z.shape}")
        z = z[0]
    if z.ndim != 4:
        raise ValueError(f"latents must be 4D or 5D, got {z.shape}")
    return z


def _as_chw(latent: np.ndarray) -> np.ndarray:
    """Normalize a single latent frame to ``[C, H, W]``."""
    z = np.asarray(latent, dtype=np.float32)
    if z.ndim == 5:
        if z.shape[0] != 1 or z.shape[2] != 1:
            raise ValueError(f"expected [1, C, 1, H, W], got {z.shape}")
        return z[0, :, 0]
    if z.ndim == 4:
        if z.shape[0] != 1:
            raise ValueError(f"expected [1, C, H, W], got {z.shape}")
        return z[0]
    if z.ndim != 3:
        raise ValueError(f"latent frame must be 3D, 4D or 5D, got {z.shape}")
    return z


def align_prototype(prototype: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """Transplant the prototype future onto the current frame."""
    proto = _as_bcthw(prototype)
    cond = _as_chw(condition)
    if proto.shape[0] != cond.shape[0] or proto.shape[2:] != cond.shape[1:]:
        raise ValueError(
            f"condition {cond.shape} does not match prototype {proto.shape}"
        )
    aligned = proto.copy()
    aligned[:, 1:] = cond[:, None] + (proto[:, 1:] - proto[:, 0:1])
    aligned[:, 0] = cond
    return aligned


def resample_horizon(
    latents: np.ndarray,
    source_times: Sequence[float],
    target_times: Sequence[float],
) -> np.ndarray:
    """Linearly resample a latent clip along time with vectorized interpolation."""
    clip = _as_bcthw(latents)
    source = np.asarray(source_times, dtype=np.float64)
    target = np.asarray(target_times, dtype=np.float64)
    if source.ndim != 1 or target.ndim != 1:
        raise ValueError("time grids must be one-dimensional")
    if len(source) != clip.shape[1]:
        raise ValueError(f"got {len(source)} times for {clip.shape[1]} frames")
    if len(source) < 2 or target.min() < source.min() or target.max() > source.max():
        raise ValueError("time grids must overlap with at least two source frames")

    upper = np.clip(np.searchsorted(source, target, side="right"), 1, len(source) - 1)
    lower = upper - 1
    span = source[upper] - source[lower]
    weight = np.where(span > 0, (target - source[lower]) / np.maximum(span, 1e-8), 0.0)
    weight = weight[None, :, None, None]
    return (
        clip[:, lower] * (1.0 - weight) + clip[:, upper] * weight
    ).astype(np.float32)


def init_from_memory(
    prototype: np.ndarray,
    condition: np.ndarray,
    t0: float = 0.3,
    layout: str = "aligned",
    rng: Optional[np.random.Generator] = None,
    noise: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a noised initialization for a short denoising rollout.

    ``layout="aligned"`` transplants the prototype future; ``layout="raw"``
    keeps the prototype clip as-is (the previous behaviour). The first frame is
    always pinned to ``condition`` before and after noising.
    """
    if layout == "aligned":
        z = align_prototype(prototype, condition)
    elif layout == "raw":
        z = _as_bcthw(prototype).copy()
        z[:, 0] = _as_chw(condition)
    else:
        raise ValueError(f"unknown layout: {layout}")

    cond = _as_chw(condition)
    if noise is None:
        generator = rng if rng is not None else np.random.default_rng(0)
        noise = generator.standard_normal(z.shape).astype(np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    z = ((1.0 - float(t0)) * z + float(t0) * noise).astype(np.float32)
    z[:, 0] = cond
    return z


def cond_repeat(
    condition: np.ndarray,
    frames: int,
    t0: float = 0.3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Baseline initialization that repeats the current frame over the horizon."""
    cond = _as_chw(condition)
    z = np.repeat(cond[:, None], int(frames), axis=1)
    generator = rng if rng is not None else np.random.default_rng(0)
    noise = generator.standard_normal(z.shape).astype(np.float32)
    z = ((1.0 - float(t0)) * z + float(t0) * noise).astype(np.float32)
    z[:, 0] = cond
    return z
