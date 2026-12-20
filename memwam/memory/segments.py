"""Segment keys, canonical geometry and progress alignment for route memory."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from memwam.data.clip_index import relative_track


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def ego_speed(entry: dict) -> float:
    """Planar ego speed from the clip-index ego vector ``[vx, vy, ...]``."""
    ego = np.asarray(entry["ego"], dtype=np.float64)
    return float(np.hypot(ego[0], ego[1])) if ego.size >= 2 else float(ego[0])


def command_key(command: Iterable) -> str:
    """Stable string form of the navigation command vector."""
    return "-".join(str(int(round(float(value)))) for value in command)


def heading_bin(yaw: float, bins: int) -> int:
    value = (wrap_angle(yaw) + math.pi) / (2.0 * math.pi)
    return int(math.floor(value * bins)) % int(bins)


def grid_cell(x: float, y: float, cell_size: float) -> tuple[int, int]:
    return int(math.floor(float(x) / cell_size)), int(math.floor(float(y) / cell_size))


def segment_key(
    pose: Iterable[float],
    command: Iterable,
    cell_size: float = 20.0,
    heading_bins: int = 16,
) -> str:
    """Bucket key ``(grid cell, heading bin, command)`` for a pose and command."""
    values = [float(value) for value in pose]
    ix, iy = grid_cell(values[0], values[1], cell_size)
    hb = heading_bin(values[2], heading_bins)
    return f"g:{ix}:{iy}:{hb}:{command_key(command)}"


def candidate_keys(
    pose: Iterable[float],
    command: Iterable,
    cell_size: float = 20.0,
    heading_bins: int = 16,
) -> list[str]:
    """Exact key plus neighbouring cells and heading bins for boundary recall."""
    values = [float(value) for value in pose]
    ix, iy = grid_cell(values[0], values[1], cell_size)
    hb = heading_bin(values[2], heading_bins)
    cmd = command_key(command)
    keys = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dh in (-1, 0, 1):
                key = f"g:{ix + dx}:{iy + dy}:{(hb + dh) % heading_bins}:{cmd}"
                if key not in keys:
                    keys.append(key)
    return keys


def cell_center(x: float, y: float, cell_size: float) -> tuple[float, float]:
    ix, iy = grid_cell(x, y, cell_size)
    return (ix + 0.5) * cell_size, (iy + 0.5) * cell_size


def local_to_global(x_right: float, z_forward: float, pose: Iterable[float]) -> tuple[float, float]:
    """Convert local ``(x right, z forward)`` point to map coordinates.

    Map convention: at yaw=0 forward is +x and left is +y; local right is -y.
    """
    x, y, yaw = (float(value) for value in pose[:3])
    c, s = math.cos(yaw), math.sin(yaw)
    gx = x + x_right * s + z_forward * c
    gy = y - x_right * c + z_forward * s
    return gx, gy


def global_to_local(gx: float, gy: float, pose: Iterable[float]) -> tuple[float, float]:
    """Convert a map point into local ``(x right, z forward)`` coordinates."""
    x, y, yaw = (float(value) for value in pose[:3])
    dx, dy = float(gx) - x, float(gy) - y
    c, s = math.cos(yaw), math.sin(yaw)
    x_right = dx * s - dy * c
    z_forward = dx * c + dy * s
    return x_right, z_forward


def pose_in_frame(pose: Iterable[float], frame: Iterable[float]) -> tuple[float, float, float]:
    """Express a map pose in the canonical frame ``(x_right, z_forward, yaw_rel)``."""
    values = [float(value) for value in pose[:3]]
    xr, zf = global_to_local(values[0], values[1], frame)
    yaw_rel = wrap_angle(values[2] - float(frame[2]))
    return xr, zf, yaw_rel


def _interp(values: np.ndarray, arc: np.ndarray, query: np.ndarray) -> np.ndarray:
    result = np.interp(query, arc, values)
    return result


def extract_visit(
    entries: list[dict],
    start_index: int,
    frames: int = 9,
    frame_dt: float = 0.5,
    segment_length_m: float = 24.0,
    min_progress_coverage: float = 0.8,
) -> dict | None:
    """Align one candidate visit onto the canonical progress grid.

    The visit starts at ``entries[start_index]`` and spans ``frames`` consecutive
    clip-index entries. Geometry is sampled by arc length rather than time, so
    visits with different speeds cover the same canonical progress.
    """
    if start_index < 0 or start_index + frames > len(entries):
        return None
    window = entries[start_index : start_index + frames]
    if len(window) < 2:
        return None

    poses = np.asarray([entry["pose"][:3] for entry in window], dtype=np.float64)
    yaws = poses[:, 2]
    speeds = np.asarray([ego_speed(entry) for entry in window], dtype=np.float64)
    timestamps = np.asarray([float(entry["ts"]) / 1e6 for entry in window], dtype=np.float64)
    if np.any(np.diff(timestamps) <= 0.0):
        timestamps = timestamps[0] + np.arange(frames, dtype=np.float64) * frame_dt

    track = relative_track(yaw=yaws, speed=speeds, timestamps=timestamps)
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1))]
    )
    total = float(arc[-1])
    if total <= 1e-6:
        return None
    coverage = min(1.0, total / float(segment_length_m))
    if coverage + 1e-9 < float(min_progress_coverage):
        return None

    progress = np.linspace(0.0, float(segment_length_m), int(frames))
    valid = progress <= total + 1e-6
    x_local = np.where(valid, _interp(track[:, 0], arc, progress), np.nan)
    z_local = np.where(valid, _interp(track[:, 1], arc, progress), np.nan)
    yaw_local = np.where(valid, _interp(track[:, 2], arc, progress), np.nan)

    speed_local = np.where(valid, _interp(speeds, arc, progress), np.nan)
    if len(track) > 1:
        mid_arc = 0.5 * (arc[:-1] + arc[1:])
        step_arc = np.maximum(np.diff(arc), 1e-6)
        step_yaw = np.asarray([wrap_angle(yaws[i + 1] - yaws[i]) for i in range(len(track) - 1)])
        curvature = step_yaw / step_arc
        if len(mid_arc) == 0:
            curvature = np.zeros(1, dtype=np.float64)
            mid_arc = np.asarray([0.0])
        curvature_local = np.where(
            valid, _interp(curvature, mid_arc, progress), np.nan
        )
    else:
        curvature_local = np.zeros(int(frames), dtype=np.float64)

    selected_frames = []
    for value in progress:
        index = int(np.argmin(np.abs(arc - value)))
        selected_frames.append(int(index))
    paths = [window[index]["path"] for index in selected_frames]

    valid_count = int(np.sum(valid))
    quality = float(coverage * valid_count / max(int(frames), 1))
    return {
        "log": None,
        "entry": {
            "token": window[0]["token"],
            "ts": int(window[0]["ts"]),
            "pose": [float(value) for value in poses[0][:3]],
            "cmd": [int(round(float(value))) for value in window[0]["cmd"]],
            "speed": float(speeds[0]),
        },
        "progress": progress,
        "x": x_local,
        "z": z_local,
        "yaw": yaw_local,
        "speed": speed_local,
        "curvature": curvature_local,
        "valid": valid,
        "frame_indices": selected_frames,
        "frame_paths": paths,
        "coverage": coverage,
        "quality": quality,
    }


def transform_visit_to_canonical(visit: dict, canonical_frame: list[float]) -> dict:
    """Express a visit's local track in the segment's canonical frame."""
    entry_pose = visit["entry"]["pose"]
    frame = [float(value) for value in canonical_frame]
    transformed = dict(visit)
    xs = np.full(len(visit["progress"]), np.nan, dtype=np.float64)
    zs = np.full_like(xs, np.nan)
    yaws = np.full_like(xs, np.nan)
    for j in range(len(visit["progress"])):
        if not bool(visit["valid"][j]):
            continue
        gx, gy = local_to_global(
            float(visit["x"][j]), float(visit["z"][j]), entry_pose
        )
        xr, zf = global_to_local(gx, gy, frame)
        xs[j] = xr
        zs[j] = zf
        yaws[j] = wrap_angle(
            float(visit["yaw"][j]) + float(entry_pose[2]) - frame[2]
        )
    transformed["x"] = xs
    transformed["z"] = zs
    transformed["yaw"] = yaws
    return transformed
