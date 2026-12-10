"""Initialize a rollout from a retrieved place prototype."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(0)


def add_noise(x0: np.ndarray, t: float, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Flow-matching interpolation x_t = (1 - t) x0 + t * noise."""
    x0 = np.asarray(x0, dtype=np.float32)
    noise = _rng(rng).standard_normal(x0.shape).astype(np.float32)
    return ((1.0 - float(t)) * x0 + float(t) * noise).astype(np.float32)


def warm_start(
    prototype: np.ndarray,
    first_frame_latent: np.ndarray,
    t0: float = 0.3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Replace the prototype's first latent frame with the current condition frame.

    ``prototype`` is ``[C, T, H, W]`` or ``[1, C, T, H, W]``; the returned array
    keeps the same rank. The first latent frame is pinned to the current frame,
    then the result is noised to ``t0`` for a short denoising run.
    """
    proto = np.asarray(prototype, dtype=np.float32)
    squeegee = proto.ndim == 5
    z = proto[0].copy() if squeegee else proto.copy()
    if z.ndim != 4:
        raise ValueError(f"prototype must be 4D or 5D, got {proto.shape}")

    first = np.asarray(first_frame_latent, dtype=np.float32)
    if first.ndim == 5 and first.shape[0] == 1:
        first = first[0]
    if first.ndim == 4 and first.shape[0] == 1:
        first = first[0]
    if first.ndim == 3:
        first = first[:, None]
    if first.shape != z[:, 0:1].shape:
        raise ValueError(f"first frame {first.shape} does not match {z[:, 0:1].shape}")
    z[:, 0:1] = first

    z = add_noise(z, t0, rng=rng)
    z[:, 0:1] = first
    return z[None] if squeegee else z
