"""Route matching helpers.

The map-based matcher is intentionally thin: production runs should supply lane
candidates from the nuPlan map API and reuse ``viterbi``. ``grid_place_id`` is a
map-free fallback that is stable across logs in the same city.
"""

from __future__ import annotations

from typing import Callable, List, Sequence

import numpy as np


def grid_place_id(
    x: float,
    y: float,
    yaw: float,
    cell_size: float = 20.0,
    heading_bins: int = 8,
) -> str:
    """Map a global pose to a coarse, log-stable place id."""
    cx = int(np.floor(x / cell_size))
    cy = int(np.floor(y / cell_size))
    hb = int(np.floor(((yaw + np.pi) % (2.0 * np.pi)) / (2.0 * np.pi / heading_bins)))
    return f"g:{cx}:{cy}:{hb}"


def match_poses_grid(
    poses: np.ndarray,
    cell_size: float = 20.0,
    heading_bins: int = 8,
) -> List[str]:
    poses = np.asarray(poses, dtype=np.float64)
    return [grid_place_id(p[0], p[1], p[2], cell_size, heading_bins) for p in poses]


def viterbi(
    candidates: Sequence[Sequence[int]],
    emission: Sequence[np.ndarray],
    transition: Sequence[np.ndarray],
) -> List[int]:
    """Generic Viterbi for lane matching.

    ``candidates[t]`` lists candidate ids at frame t; ``emission[t][i]`` is the
    emission log-prob of ``candidates[t][i]``; ``transition[t][j, i]`` is the
    log-prob from candidate j at t-1 to candidate i at t.
    """
    n = len(candidates)
    if n == 0:
        return []
    scores = np.asarray(emission[0], dtype=np.float64)
    back: List[np.ndarray] = []
    for t in range(1, n):
        trans = np.asarray(transition[t], dtype=np.float64)
        total = scores[:, None] + trans
        best_prev = np.argmax(total, axis=0)
        scores = total[best_prev, np.arange(total.shape[1])] + np.asarray(emission[t])
        back.append(best_prev)
    path = [int(np.argmax(scores))]
    for t in range(n - 2, -1, -1):
        path.append(int(back[t][path[-1]]))
    return list(reversed(path))


def make_emission(distance: float, heading_diff: float, sigma_d: float = 3.0, sigma_h: float = 0.3) -> float:
    return float(-0.5 * ((distance / sigma_d) ** 2 + (heading_diff / sigma_h) ** 2))
