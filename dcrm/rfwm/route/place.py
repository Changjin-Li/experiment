"""Route - place identity and canonical route-relative frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass(frozen=True)
class PlaceId:
    """A stable place/segment identifier.

    ``key`` is opaque to the memory layer: map-based matching can encode
    ``(map_id, lane_id, direction, s_bin)`` while the map-free fallback encodes a
    grid cell and heading bin. ``level`` selects micro / meso / route granularity.
    """

    key: str
    level: str = "micro"
    map_id: str = "grid"


@dataclass
class CanonicalFrame:
    """Route-relative frame anchored at a place's decision point."""

    origin_xy: np.ndarray
    heading: float

    def __post_init__(self) -> None:
        self.origin_xy = np.asarray(self.origin_xy, dtype=np.float64).reshape(2)
        self.heading = float(self.heading)

    def to_local(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        d = xy - self.origin_xy
        c, s = np.cos(self.heading), np.sin(self.heading)
        return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)

    def to_global(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        c, s = np.cos(self.heading), np.sin(self.heading)
        x = c * xy[..., 0] - s * xy[..., 1] + self.origin_xy[0]
        y = s * xy[..., 0] + c * xy[..., 1] + self.origin_xy[1]
        return np.stack([x, y], axis=-1)

    def transform_poses(self, poses: np.ndarray) -> np.ndarray:
        """[N, 3] global (x, y, yaw) -> local (x, y, yaw)."""
        poses = np.asarray(poses, dtype=np.float64)
        xy = self.to_local(poses[..., :2])
        yaw = np.arctan2(np.sin(poses[..., 2] - self.heading), np.cos(poses[..., 2] - self.heading))
        return np.concatenate([xy, yaw[..., None]], axis=-1)


@dataclass
class PlaceVisit:
    """One traversal of a place, anchored at its decision point."""

    place: PlaceId
    log: str
    token: str
    entry_time: float
    decision_time: float
    duration: float
    frame: CanonicalFrame
    context: Dict[str, Any] = field(default_factory=dict)
    exposure_index: int = 0
