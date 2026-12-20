"""Dense spatial index over route-memory geometry points.

The original memory bank keys every route segment only by the grid cell,
heading bin and command of its entry pose.  A query frame that lies further
along a route (or in an adjacent cell whose heading bin differs) therefore
falls back to an abstention even though the same route is stored.  This module
samples every segment geometry point into a lightweight spatial hash so that
retrieval can search by continuous pose proximity instead of bucket keys.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from memwam.memory.segments import local_to_global, wrap_angle


@dataclass
class RoutePointIndex:
    """Spatially hashed world-frame samples of all memory route geometries."""

    segment_ids: list[str]
    point_cells: tuple[np.ndarray, np.ndarray]
    point_xy: np.ndarray
    point_yaw: np.ndarray
    point_progress: np.ndarray
    point_speed: np.ndarray
    point_reliability: np.ndarray
    point_segment: np.ndarray
    cell_size: float
    grid: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    segment_logs: dict[str, set[str]] = field(default_factory=dict)

    def points_in_cells(
        self, cells: list[tuple[int, int]]
    ) -> np.ndarray:
        indices = [self.grid[cell] for cell in cells if cell in self.grid]
        if not indices:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(indices)

    def nearby_segment_points(
        self,
        pose: np.ndarray,
        radius: float,
        heading_tolerance: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(point_indices, heading_diff)`` within radius/heading."""
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        half = int(math.ceil(float(radius) / self.cell_size)) + 1
        ix = int(math.floor(x / self.cell_size))
        iy = int(math.floor(y / self.cell_size))
        cells = [
            (ix + dx, iy + dy)
            for dx in range(-half, half + 1)
            for dy in range(-half, half + 1)
        ]
        indices = self.points_in_cells(cells)
        if indices.size == 0:
            return indices, np.zeros(0, dtype=np.float32)
        dx = self.point_xy[indices, 0] - x
        dy = self.point_xy[indices, 1] - y
        distance_sq = dx * dx + dy * dy
        heading_diff = np.abs(
            np.arctan2(
                np.sin(self.point_yaw[indices] - yaw),
                np.cos(self.point_yaw[indices] - yaw),
            )
        )
        mask = (distance_sq <= float(radius) ** 2) & (
            heading_diff <= float(heading_tolerance)
        )
        return indices[mask], heading_diff[mask]


def build_route_point_index(
    memory: dict,
    cell_size: float = 10.0,
) -> RoutePointIndex:
    """Sample every segment geometry point into world coordinates and hash it."""
    segments = memory.get("segments", {})
    segment_ids = sorted(segments)
    cell_x = []
    cell_y = []
    point_xy = []
    point_yaw = []
    point_progress = []
    point_speed = []
    point_reliability = []
    point_segment = []
    for seg_index, seg_id in enumerate(segment_ids):
        segment = segments[seg_id]
        frame = segment.get("canonical_frame")
        geometry = segment.get("geometry", {})
        if frame is None or not geometry:
            continue
        xs = np.asarray(geometry.get("x_mean", []), dtype=np.float64)
        zs = np.asarray(geometry.get("z_mean", []), dtype=np.float64)
        yaws = np.asarray(geometry.get("yaw_mean", []), dtype=np.float64)
        progress = np.asarray(geometry.get("progress", []), dtype=np.float64)
        speeds = np.asarray(geometry.get("speed_median", []), dtype=np.float64)
        count = min(len(xs), len(zs), len(yaws), len(progress))
        if count == 0:
            continue
        if len(speeds) < count:
            speeds = np.resize(speeds, count) if speeds.size else np.full(count, 6.0)
        reliability = float(segment.get("reliability", 0.0))
        for j in range(count):
            if not (
                math.isfinite(xs[j])
                and math.isfinite(zs[j])
                and math.isfinite(yaws[j])
            ):
                continue
            gx, gy = local_to_global(float(xs[j]), float(zs[j]), frame)
            gyaw = wrap_angle(float(frame[2]) + float(yaws[j]))
            point_xy.append((gx, gy))
            point_yaw.append(gyaw)
            point_progress.append(float(progress[j]))
            point_speed.append(
                float(speeds[j]) if math.isfinite(speeds[j]) else 6.0
            )
            point_reliability.append(reliability)
            point_segment.append(seg_index)
            cell_x.append(int(math.floor(gx / cell_size)))
            cell_y.append(int(math.floor(gy / cell_size)))
    if not point_xy:
        raise ValueError("memory index has no valid geometry points")
    point_cells = (
        np.asarray(cell_x, dtype=np.int32),
        np.asarray(cell_y, dtype=np.int32),
    )
    point_segment_array = np.asarray(point_segment, dtype=np.int32)
    grid: dict[tuple[int, int], np.ndarray] = {}
    order = np.lexsort((point_segment_array, point_cells[1], point_cells[0]))
    key_x = point_cells[0][order]
    key_y = point_cells[1][order]
    boundaries = np.flatnonzero(
        (np.diff(key_x) != 0) | (np.diff(key_y) != 0)
    ) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [order.size]])
    for start, end in zip(starts, ends):
        grid[(int(key_x[start]), int(key_y[start]))] = order[start:end]
    segment_logs = {}
    for seg_id in segment_ids:
        segment = segments[seg_id]
        logs = {
            str(visit.get("log"))
            for visit in (segment.get("source_visits") or [])
            if isinstance(visit, dict) and visit.get("log")
        }
        if logs:
            segment_logs[seg_id] = logs
    return RoutePointIndex(
        segment_ids=segment_ids,
        point_cells=point_cells,
        point_xy=np.asarray(point_xy, dtype=np.float32),
        point_yaw=np.asarray(point_yaw, dtype=np.float32),
        point_progress=np.asarray(point_progress, dtype=np.float32),
        point_speed=np.asarray(point_speed, dtype=np.float32),
        point_reliability=np.asarray(point_reliability, dtype=np.float32),
        point_segment=point_segment_array,
        cell_size=float(cell_size),
        grid=grid,
        segment_logs=segment_logs,
    )
