"""Dense route-geometry BEV sidecar rasterized from retrieved memory geometry.

Each retrieved route segment exposes fused canonical geometry: centerline
position, heading, speed distribution and cross-visit uncertainty along
arc-length progress.  This module transforms the retrieved segment candidates
into the current query ego frame and rasterizes them into an 8-channel
bird's-eye-view grid with forward range ``[0, 64]`` m and lateral range
``[-32, 32]`` m.  The channels are occupancy, mean heading cosine/sine,
speed, cross-visit sigma, consistency, top-1 occupancy and uncertainty
corridor; the safe action policy conditions its risk head on these features.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

from memwam.memory.segments import wrap_angle

ROUTE_BEV_CHANNELS = 8
ROUTE_BEV_HEIGHT = 32
ROUTE_BEV_WIDTH = 32
ROUTE_FORWARD_MAX = 64.0
ROUTE_LATERAL_HALF = 32.0
MAX_ROUTE_CANDIDATES = 4


def _as_float_array(values: Iterable) -> np.ndarray:
    return np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=np.float64,
    )


def point_on_geometry(
    geometry: dict,
    progress: float,
    use_curvature: bool = True,
) -> Optional[tuple[float, float, float, float]]:
    """Interpolate ``(x_right, z_forward, yaw, speed)`` at an arc-length progress.

    Beyond the stored progress range the last curvature and speed are integrated
    forward so that a memory segment can extend past its stored extent.
    """
    grid = np.asarray(geometry["progress"], dtype=np.float64)
    xs = _as_float_array(geometry["x_mean"])
    zs = _as_float_array(geometry["z_mean"])
    yaws = _as_float_array(geometry["yaw_mean"])
    speeds = _as_float_array(geometry["speed_median"])
    curvatures = _as_float_array(geometry.get("curvature_mean", []))
    valid = np.isfinite(xs) & np.isfinite(zs) & np.isfinite(yaws)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return None
    grid = grid[indices]
    xs = xs[indices]
    zs = zs[indices]
    yaws = np.unwrap(yaws[indices])
    speeds = speeds[indices]
    if len(curvatures) == len(geometry.get("progress", [])):
        curvatures = curvatures[indices]
        curvatures = np.where(np.isfinite(curvatures), curvatures, 0.0)
    else:
        curvatures = np.zeros_like(xs)
    if not np.all(np.isfinite(speeds)):
        fill = float(np.nanmedian(speeds)) if np.any(np.isfinite(speeds)) else 6.0
        speeds = np.where(np.isfinite(speeds), speeds, fill)
    if progress <= grid[-1]:
        return (
            float(np.interp(progress, grid, xs)),
            float(np.interp(progress, grid, zs)),
            float(np.interp(progress, grid, yaws)),
            float(np.interp(progress, grid, speeds)),
        )
    ds_total = float(progress - grid[-1])
    last_yaw = float(yaws[-1])
    if use_curvature and np.any(np.abs(curvatures) > 1e-6):
        x, z, yaw = float(xs[-1]), float(zs[-1]), last_yaw
        kappa = float(np.clip(curvatures[-1], -0.2, 0.2))
        remaining = ds_total
        while remaining > 1e-9:
            step = min(0.25, remaining)
            mid = yaw + 0.5 * kappa * step
            x -= step * math.sin(mid)
            z += step * math.cos(mid)
            yaw += kappa * step
            remaining -= step
        return x, z, yaw, float(speeds[-1])
    return (
        float(xs[-1] - math.sin(last_yaw) * ds_total),
        float(zs[-1] + math.cos(last_yaw) * ds_total),
        last_yaw,
        float(speeds[-1]),
    )


def _interp_geometry(
    geometry: dict,
    progress: float,
    key: str,
    fallback: float,
) -> float:
    values = _as_float_array(geometry.get(key, []))
    grid = np.asarray(geometry.get("progress", []), dtype=np.float64)
    if len(values) == 0 or len(grid) != len(values):
        return float(fallback)
    valid = np.isfinite(grid) & np.isfinite(values)
    if not np.any(valid):
        return float(fallback)
    grid = grid[valid]
    values = values[valid]
    if progress <= grid[-1]:
        return float(np.interp(progress, grid, values))
    return float(values[-1])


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
