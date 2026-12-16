"""Appearance similarity helpers for multi-visit memory fusion."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64).reshape(-1)
    right = np.asarray(b, dtype=np.float64).reshape(-1)
    if left.size != right.size or left.size == 0:
        return 0.0
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(left @ right / denom, -1.0, 1.0))


def appearance_weights_from_descriptors(
    descriptors: Sequence[Optional[np.ndarray]],
    prototype_appearance: Optional[Sequence[float]],
    floor: float = 0.05,
    power: float = 4.0,
) -> np.ndarray:
    """Down-weight visits whose appearance disagrees with the prototype mode."""
    if prototype_appearance is None:
        return np.ones(len(descriptors), dtype=np.float32)
    weights = []
    for descriptor in descriptors:
        if descriptor is None:
            weights.append(1.0)
            continue
        similarity = cosine_similarity(descriptor, prototype_appearance)
        appearance_score = 0.5 * (similarity + 1.0)
        weights.append(max(float(floor), appearance_score ** float(power)))
    return np.asarray(weights, dtype=np.float32)
