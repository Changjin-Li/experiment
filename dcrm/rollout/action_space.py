"""Action-space <-> trajectory conversion for the 8-waypoint action expert.

The action expert emits ``(H, 3)`` values in ``[-1, 1]`` (x, y and heading,
each min-max normalized); PDM scoring and ADE need metric waypoints.
"""

from __future__ import annotations

import numpy as np

H = 8


def traj_to_action(traj: np.ndarray) -> np.ndarray:
    """Metric waypoints ``(H, 2)`` -> normalized action ``(H, 3)``."""
    traj = np.asarray(traj, dtype=np.float32)
    prev = np.vstack([np.zeros((1, 2), dtype=np.float32), traj[:-1]])
    delta = traj - prev
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    a0 = 2.0 * (traj[:, 0] + 1.57) / 66.74 - 1.0
    a1 = 2.0 * (traj[:, 1] + 19.68) / 42.00 - 1.0
    a2 = 2.0 * (heading + 1.67) / 3.53 - 1.0
    return np.clip(np.stack([a0, a1, a2], axis=-1), -1.2, 1.2).astype(np.float32)


def action_to_traj(action: np.ndarray) -> np.ndarray:
    """Normalized action ``(H, 3)`` -> metric waypoints ``(H, 2)``."""
    action = np.asarray(action, dtype=np.float64)
    x = (action[:, 0] + 1.0) / 2.0 * 66.74 - 1.57
    y = (action[:, 1] + 1.0) / 2.0 * 42.0 - 19.68
    return np.stack([x, y], axis=-1)
