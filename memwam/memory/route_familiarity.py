"""Route-familiarity memory utilities: Frenet strategies and bank storage."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def wrap_angle(values) -> np.ndarray | float:
    """Wrap angles to ``[-pi, pi)``."""
    array = np.asarray(values, dtype=np.float64)
    wrapped = (array + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped.ndim == 0:
        return float(wrapped)
    return wrapped


def route_tangent_angles(route_points: np.ndarray) -> np.ndarray:
    """Tangent heading of every route segment in the ego frame."""
    points = np.asarray(route_points, dtype=np.float64)
    delta = np.diff(points, axis=0)
    return np.arctan2(delta[:, 1], delta[:, 0])


def project_points_to_route(
    points: np.ndarray, route_points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ego-frame points onto a route polyline.

    Both inputs use NAVSIM ego coordinates ``(forward, lateral)`` in metres.
    Returns arc length, signed lateral offset and the tangent heading of the
    closest route segment for every input point.
    """
    query = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    route = np.asarray(route_points, dtype=np.float64)
    if route.ndim != 2 or route.shape[0] < 2:
        raise ValueError("route_points must have shape [L, 2] with L >= 2")
    starts = route[:-1]
    ends = route[1:]
    segments = ends - starts
    lengths = np.linalg.norm(segments, axis=-1)
    lengths = np.maximum(lengths, 1e-6)
    directions = segments / lengths[:, None]
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    offsets = query[:, None, :] - starts[None, :, :]
    projection = np.einsum("tli,li->tl", offsets, directions)
    projection = np.clip(projection, 0.0, lengths[None, :])
    closest = starts[None, :, :] + projection[..., None] * directions[None, :, :]
    residuals = query[:, None, :] - closest
    distances = np.linalg.norm(residuals, axis=-1)
    best = distances.argmin(axis=1)
    rows = np.arange(query.shape[0])
    best_direction = directions[best]
    best_offset = offsets[:, :, :][rows, best]
    lateral = (
        best_direction[:, 0] * best_offset[:, 1]
        - best_direction[:, 1] * best_offset[:, 0]
    )
    arc = cumulative[best] + projection[rows, best]
    tangent = np.arctan2(best_direction[:, 1], best_direction[:, 0])
    return arc, lateral, tangent


def frenet_waypoints(
    physical_waypoints: np.ndarray, route_points: np.ndarray
) -> np.ndarray:
    """Convert ego-frame waypoints ``[T, 3]`` to route-aligned Frenet features.

    Columns are ``(arc_length, lateral_offset, heading_residual)`` in metres
    and radians; the residual is the waypoint heading minus the route tangent.
    """
    waypoints = np.asarray(physical_waypoints, dtype=np.float64)
    if waypoints.ndim != 2 or waypoints.shape[1] < 3:
        raise ValueError("physical_waypoints must have shape [T, 3]")
    arc, lateral, tangent = project_points_to_route(
        waypoints[:, :2], route_points
    )
    heading_residual = wrap_angle(waypoints[:, 2] - tangent)
    return np.stack([arc, lateral, heading_residual], axis=-1)


def summarize_route(
    route_points: np.ndarray,
    route_speeds: np.ndarray,
    samples: int = 9,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly sample a route polyline and its speed profile."""
    points = np.asarray(route_points, dtype=np.float32)
    speeds = np.asarray(route_speeds, dtype=np.float32)
    count = points.shape[0]
    indices = np.linspace(0, count - 1, int(samples)).round().astype(np.int64)
    return points[indices], speeds[indices]


def static_latent_descriptor(latent: np.ndarray) -> np.ndarray:
    """Pool a static structure latent ``[C, ...]`` into a channel descriptor."""
    array = np.asarray(latent, dtype=np.float32)
    if array.ndim < 2:
        raise ValueError("static latent must have at least two dimensions")
    return array.mean(axis=tuple(range(1, array.ndim))).astype(np.float32)


def denormalize_waypoints_normalized(normalized: np.ndarray) -> np.ndarray:
    """Convert normalized SimWAM action poses to physical ego poses."""
    array = np.asarray(normalized, dtype=np.float32)
    forward = (array[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
    lateral = (array[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
    heading = (array[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
    return np.concatenate([forward, lateral, heading], axis=-1).astype(
        np.float32
    )


def normalize_waypoints_physical(physical: np.ndarray) -> np.ndarray:
    """Convert physical ego poses to normalized SimWAM action poses."""
    array = np.asarray(physical, dtype=np.float32)
    forward = 2.0 * (array[..., 0:1] + 1.57) / 66.74 - 1.0
    lateral = 2.0 * (array[..., 1:2] + 19.68) / 42.0 - 1.0
    heading = 2.0 * (array[..., 2:3] + 1.67) / 3.53 - 1.0
    return np.concatenate([forward, lateral, heading], axis=-1).astype(
        np.float32
    )


def log_name_mapping(logs: Iterable[str]) -> dict[str, int]:
    """Deterministic mapping from log names to integer ids."""
    unique = sorted({str(log) for log in logs})
    return {name: index for index, name in enumerate(unique)}


def load_bank(path: str) -> dict[str, np.ndarray]:
    """Load a route-familiarity bank archive."""
    with np.load(path, allow_pickle=True) as payload:
        bank = {key: np.asarray(payload[key]) for key in payload.files}
    return bank
