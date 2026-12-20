"""Static-scene memory extraction and reliability computation.

Static-surface surfels are fused in the shared 3D canonical frame, so visits
with residual lateral/yaw misalignment are aligned geometrically before their
latent features are rendered back into the prototype camera view.  The
rendered latent is then combined with the original prototype latent using a
per-cell static reliability map:

- cells with well-supported static surfels keep the 3D static latent;
- cells without static support (dynamic or unobserved) fall back to the
  prototype latent but receive low reliability, so the injection stage shrinks
  their memory weight toward the base model instead of injecting remembered
  dynamics.
"""

from __future__ import annotations

import numpy as np


def compose_static_memory(
    prototype_latent: np.ndarray,
    rendered_latent: np.ndarray,
    rendered_confidence: np.ndarray,
    *,
    reliability_target: float = 0.5,
    replacement_weight: float = 1.0,
    reliability_scale: float = 1.0,
) -> dict:
    """Build a static memory latent and its per-cell reliability map."""
    prototype = np.asarray(prototype_latent, dtype=np.float32)
    rendered = np.asarray(rendered_latent, dtype=np.float32)
    confidence = np.maximum(
        np.asarray(rendered_confidence, dtype=np.float32), 0.0
    )
    if prototype.shape != rendered.shape:
        raise ValueError(
            f"prototype shape {prototype.shape} != rendered shape {rendered.shape}"
        )
    if confidence.shape != prototype.shape[1:]:
        raise ValueError(
            f"confidence shape {confidence.shape} != expected {prototype.shape[1:]}"
        )
    target = max(float(reliability_target), 1e-4)
    reliability = np.clip(confidence / target, 0.0, 1.0)
    reliability = np.clip(
        reliability * float(np.clip(reliability_scale, 0.0, 1.0)), 0.0, 1.0
    ).astype(np.float32)
    weight = np.clip(
        float(replacement_weight) * reliability, 0.0, 1.0
    )[None, :, :, :]
    memory = prototype + weight * (rendered - prototype)
    return {
        "latent": memory.astype(np.float32),
        "reliability": reliability,
        "coverage": float((reliability > 0.05).mean()),
        "mean_reliability": float(reliability.mean()),
    }
