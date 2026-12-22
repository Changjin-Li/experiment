"""Trajectory metrics with a single, explicit coordinate convention.

Every function expects trajectories in a common frame: ``(H, 2)`` for one
trajectory or ``(N, H, 2)`` for a batch, with ``H`` waypoints ordered in time.
"""

from __future__ import annotations

import numpy as np


def ade(prediction: np.ndarray, target: np.ndarray) -> float:
    """Mean euclidean distance over waypoints."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    return float(np.linalg.norm(pred - tgt, axis=-1).mean())


def fde(prediction: np.ndarray, target: np.ndarray) -> float:
    """Euclidean distance at the final waypoint."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    return float(np.linalg.norm(pred[-1] - tgt[-1]))


def ade_fde(
    prediction: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample ADE/FDE for ``(N, H, 2)`` or flattened ``(N, 2 * H)`` arrays."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if pred.ndim == 2:
        pred = pred.reshape(pred.shape[0], -1, 2)
        tgt = tgt.reshape(tgt.shape[0], -1, 2)
    per_step = np.linalg.norm(pred - tgt, axis=-1)
    return per_step.mean(axis=1), per_step[:, -1]
