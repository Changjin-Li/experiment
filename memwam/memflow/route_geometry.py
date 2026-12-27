"""Dense route-geometry BEV tokens rasterized from retrieved memory geometry.

Each retrieved segment exposes VGGT-derived trajectory geometry in its
canonical frame: centerline position, heading, speed distribution and
cross-visit uncertainty along arc-length progress.  This module transforms the
top segment candidates into the query ego frame and rasterizes them into a
multi-channel bird's-eye-view grid.  The grid preserves spatial layout
(centerline, heading, speed profile, uncertainty corridor, candidate
agreement) which low-dimensional scalar summaries cannot express.
"""

from __future__ import annotations

import math

import numpy as np

from memwam.injection.action_memory import (
    _interp_geometry,
    point_on_geometry,
    wrap_angle,
)

ROUTE_BEV_CHANNELS = 8
ROUTE_BEV_HEIGHT = 32
ROUTE_BEV_WIDTH = 32
ROUTE_FORWARD_MAX = 64.0
ROUTE_LATERAL_HALF = 32.0
MAX_ROUTE_CANDIDATES = 4


def _bilinear_splat(
    grid: np.ndarray,
    row: float,
    col: float,
    value: float,
) -> None:
    height, width = grid.shape[-2], grid.shape[-1]
    if not (math.isfinite(row) and math.isfinite(col)):
        return
    r0 = int(math.floor(row))
    c0 = int(math.floor(col))
    if r0 < -1 or r0 >= height or c0 < -1 or c0 >= width:
        return
    fr = row - r0
    fc = col - c0
    for dr, wr in ((0, 1.0 - fr), (1, fr)):
        r = r0 + dr
        if r < 0 or r >= height or wr <= 0.0:
            continue
        for dc, wc in ((0, 1.0 - fc), (1, fc)):
            c = c0 + dc
            if c < 0 or c >= width or wc <= 0.0:
                continue
            grid[r, c] += float(value) * wr * wc


def _candidate_samples(
    entry: dict,
    candidate: dict,
    *,
    sample_step: float = 0.75,
    max_forward: float = ROUTE_FORWARD_MAX,
) -> list[dict] | None:
    geometry = candidate.get("geometry") or {}
    frame = candidate.get("canonical_frame")
    if not geometry or frame is None:
        return None
    pose = entry["pose"][:3]
    progress = float(candidate.get("current_progress", 0.0))
    start = point_on_geometry(geometry, progress)
    if start is None:
        return None
    x0, z0, yaw0, _ = start
    canonical_yaw = float(frame[2])
    query_yaw = float(pose[2])
    heading_offset = wrap_angle(query_yaw - (canonical_yaw + yaw0))
    samples = []
    advance = 0.0
    while advance <= max_forward:
        current_progress = progress + advance
        info = point_on_geometry(geometry, current_progress)
        if info is None:
            break
        x_local, z_local, yaw_local, _ = info
        dxr = x_local - x0
        dzf = z_local - z0
        world_x = dxr * math.sin(canonical_yaw) + dzf * math.cos(canonical_yaw)
        world_y = -dxr * math.cos(canonical_yaw) + dzf * math.sin(canonical_yaw)
        forward = world_x * math.cos(query_yaw) + world_y * math.sin(query_yaw)
        left = -world_x * math.sin(query_yaw) + world_y * math.cos(query_yaw)
        yaw_rel = wrap_angle(yaw_local - yaw0 - heading_offset)
        speed = _interp_geometry(geometry, current_progress, "speed_median", 6.0)
        sigma_x = _interp_geometry(geometry, current_progress, "x_std", 0.25)
        sigma_z = _interp_geometry(geometry, current_progress, "z_std", 0.25)
        consistency = _interp_geometry(
            geometry, current_progress, "consistency", 1.0
        )
        samples.append(
            {
                "forward": float(forward),
                "left": float(left),
                "yaw": float(yaw_rel),
                "speed": float(speed),
                "sigma": float(math.hypot(sigma_x, sigma_z)),
                "consistency": float(consistency),
            }
        )
        if forward > max_forward:
            break
        advance += sample_step
    return samples


def candidate_centerline(
    entry: dict,
    candidate: dict,
    *,
    step: float = 0.5,
    max_forward: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a candidate route centerline in the query ego frame.

    Returns ``(points [S, 2] (forward, left), speeds [S], sigmas [S])`` sampled
    at uniform arc-length ``step`` along the memory geometry.
    """
    geometry = candidate.get("geometry") or {}
    frame = candidate.get("canonical_frame")
    points = []
    speeds = []
    sigmas = []
    if not geometry or frame is None:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    pose = entry["pose"][:3]
    progress = float(candidate.get("current_progress", 0.0))
    start = point_on_geometry(geometry, progress)
    if start is None:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    x0, z0, yaw0, _ = start
    canonical_yaw = float(frame[2])
    query_yaw = float(pose[2])
    heading_offset = wrap_angle(query_yaw - (canonical_yaw + yaw0))
    advance = 0.0
    while advance <= max_forward:
        current_progress = progress + advance
        info = point_on_geometry(geometry, current_progress)
        if info is None:
            break
        x_local, z_local, _, _ = info
        dxr = x_local - x0
        dzf = z_local - z0
        world_x = dxr * math.sin(canonical_yaw) + dzf * math.cos(canonical_yaw)
        world_y = -dxr * math.cos(canonical_yaw) + dzf * math.sin(canonical_yaw)
        forward = world_x * math.cos(query_yaw) + world_y * math.sin(query_yaw)
        left = -world_x * math.sin(query_yaw) + world_y * math.cos(query_yaw)
        points.append([forward, left])
        speeds.append(
            _interp_geometry(geometry, current_progress, "speed_median", 6.0)
        )
        sigma_x = _interp_geometry(geometry, current_progress, "x_std", 0.25)
        sigma_z = _interp_geometry(geometry, current_progress, "z_std", 0.25)
        sigmas.append(math.hypot(sigma_x, sigma_z))
        if forward > max_forward:
            break
        advance += step
    if not points:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return (
        np.asarray(points, dtype=np.float32),
        np.asarray(speeds, dtype=np.float32),
        np.asarray(sigmas, dtype=np.float32),
    )


def route_bev_grid(
    entry: dict,
    result: dict,
    *,
    height: int = ROUTE_BEV_HEIGHT,
    width: int = ROUTE_BEV_WIDTH,
    forward_max: float = ROUTE_FORWARD_MAX,
    lateral_half: float = ROUTE_LATERAL_HALF,
) -> np.ndarray:
    """Rasterize retrieved segment geometry into ``[C, H, W]`` BEV tokens."""
    grid = np.zeros(
        (ROUTE_BEV_CHANNELS, int(height), int(width)), dtype=np.float32
    )
    candidates = result.get("segment_candidates") or []
    if not candidates:
        if result.get("geometry") and result.get("canonical_frame") is not None:
            candidates = [
                {
                    "score": 1.0,
                    "geometry": result["geometry"],
                    "canonical_frame": result["canonical_frame"],
                    "current_progress": result.get("current_progress", 0.0),
                }
            ]
        else:
            return grid
    candidates = candidates[:MAX_ROUTE_CANDIDATES]
    scores = np.asarray(
        [max(float(item.get("score", 0.0) or 0.0), 0.0) for item in candidates],
        dtype=np.float64,
    )
    temperature = max(float(scores.max()) * 0.15, 1e-6)
    shifted = np.exp((scores - scores.max()) / temperature)
    weights = shifted / max(float(shifted.sum()), 1e-12)
    cell_forward = float(forward_max) / float(height)
    cell_lateral = 2.0 * float(lateral_half) / float(width)

    occupancy_num = np.zeros((height, width), dtype=np.float32)
    value_num = np.zeros((5, height, width), dtype=np.float32)
    value_den = np.zeros((height, width), dtype=np.float32)
    top1_occupancy = np.zeros((height, width), dtype=np.float32)
    corridor = np.zeros((height, width), dtype=np.float32)
    for index, (candidate, weight) in enumerate(zip(candidates, weights)):
        samples = _candidate_samples(entry, candidate)
        if not samples:
            continue
        for sample in samples:
            forward = sample["forward"]
            left = sample["left"]
            if forward < 0.0 or forward >= forward_max:
                continue
            if abs(left) >= lateral_half:
                continue
            row = forward / cell_forward
            col = (left + lateral_half) / cell_lateral
            weight_value = float(weight)
            _bilinear_splat(occupancy_num, row, col, weight_value)
            _bilinear_splat(
                value_num[0],
                row,
                col,
                weight_value * math.cos(sample["yaw"]),
            )
            _bilinear_splat(
                value_num[1],
                row,
                col,
                weight_value * math.sin(sample["yaw"]),
            )
            _bilinear_splat(
                value_num[2],
                row,
                col,
                weight_value * min(max(sample["speed"] / 15.0, 0.0), 1.5),
            )
            _bilinear_splat(
                value_num[3],
                row,
                col,
                weight_value * min(sample["sigma"] / 3.0, 1.0),
            )
            _bilinear_splat(
                value_num[4],
                row,
                col,
                weight_value * min(max(sample["consistency"], 0.0), 1.0),
            )
            _bilinear_splat(value_den, row, col, weight_value)
            if index == 0:
                _bilinear_splat(top1_occupancy, row, col, 1.0)
            width_m = max(0.5, 1.5 * sample["sigma"] + 0.4)
            for sign in (-1.0, 1.0):
                edge_left = left + sign * width_m
                if abs(edge_left) >= lateral_half:
                    continue
                edge_col = (edge_left + lateral_half) / cell_lateral
                _bilinear_splat(corridor, row, edge_col, 0.5 * weight_value)
    grid[0] = 1.0 - np.exp(-occupancy_num)
    with np.errstate(divide="ignore", invalid="ignore"):
        for channel in range(5):
            grid[1 + channel] = np.where(
                value_den > 1e-6, value_num[channel] / value_den, 0.0
            )
    grid[6] = 1.0 - np.exp(-top1_occupancy)
    grid[7] = 1.0 - np.exp(-corridor)
    return np.nan_to_num(grid, nan=0.0, posinf=1.0, neginf=0.0).astype(
        np.float32
    )
