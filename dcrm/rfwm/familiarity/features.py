"""Familiarity features for the fast/slow gate."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..memory.place_memory import PlaceMemory

FEATURE_NAMES = [
    "log_eff_exposure",
    "kappa",
    "outcome_sigma",
    "compat",
    "accel_std",
    "route_continuity",
]


def familiarity_features(
    memory: PlaceMemory,
    query_latent: np.ndarray,
    context: Optional[Dict[str, Any]] = None,
    accel_std: float = 0.0,
    route_continuity: float = 1.0,
) -> np.ndarray:
    """Six interpretable features: support, stability, compatibility, dynamics."""
    n_eff = np.log1p(memory.effective_exposure())
    _, var = memory.outcome_summary()
    sigma = float(np.sqrt(np.clip(var, 0.0, None)).mean()) if var.size else 0.0
    selected = memory.select(query_latent, context=context, top_k=1)
    compat = float(selected[0][1]) if selected else 0.0
    return np.array(
        [n_eff, float(memory.kappa), sigma, compat, float(accel_std), float(route_continuity)],
        dtype=np.float32,
    )
