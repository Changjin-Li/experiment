"""Fast-path rollout: prior initialization + few denoising steps."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .prototype_init import warm_start


def fast_rollout(
    denoise_fn: Callable,
    prototype: np.ndarray,
    first_frame_latent: np.ndarray,
    t0: float = 0.3,
    steps: int = 4,
    rng: Optional[np.random.Generator] = None,
    **kwargs,
):
    """Run a short denoising rollout from a place prototype.

    ``denoise_fn(latents, t0=..., steps=..., **kwargs)`` is supplied by the
    caller (the SimWAM joint denoiser); the core stays model-agnostic.
    """
    z0 = warm_start(prototype, first_frame_latent, t0=t0, rng=rng)
    return denoise_fn(z0, t0=float(t0), steps=int(steps), **kwargs)


def estimate_speedup(slow_steps: int, fast_steps: int, slow_samples: int = 8, fast_samples: int = 8) -> float:
    slow = max(slow_steps * slow_samples, 1)
    fast = max(fast_steps * fast_samples, 1)
    return float(slow) / float(fast)
