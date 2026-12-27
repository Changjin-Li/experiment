"""Policy-anchored longitudinal residual refinements of the frozen trajectory."""

from __future__ import annotations

import numpy as np

POLICY_RESIDUAL_BETAS = (0.15, 0.30, 0.50)


def policy_residual_labels() -> list[int]:
    return [-2 - i for i in range(len(POLICY_RESIDUAL_BETAS))]


def extrapolate_policy_pose(pose: np.ndarray, beta: float) -> np.ndarray:
    """Extend a physical [8, 3] pose forward along its terminal velocity."""
    pose = np.asarray(pose, dtype=np.float32)
    xy = pose[:, :2]
    heading = pose[:, 2]
    last = xy[-1] - xy[-2]
    steps = (np.arange(1, len(xy) + 1, dtype=np.float32) / 2.0)[:, None]
    shifted = xy + np.float32(beta) * steps * last[None, :]
    return np.concatenate([shifted, heading[:, None]], axis=-1).astype(np.float32)


def policy_residual_pose(pose: np.ndarray, label: int) -> np.ndarray:
    index = -int(label) - 2
    if index < 0 or index >= len(POLICY_RESIDUAL_BETAS):
        raise ValueError(f"unknown policy residual label {label}")
    return extrapolate_policy_pose(pose, POLICY_RESIDUAL_BETAS[index])
