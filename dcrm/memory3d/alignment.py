"""Prototype-view alignment of visit latents through the static 3D cloud."""

from __future__ import annotations

import numpy as np

from dcrm.data.clip_index import relative_track
from dcrm.memory.segments import extract_visit
from dcrm.memory3d.geometry import (
    camera_intrinsics,
    camera_rotation,
    map_to_local,
)


def latent_progress_positions(total_frames: int, latent_frames: int) -> list[int]:
    """Representative clip positions for each VAE latent temporal slot."""
    if latent_frames <= 1:
        return [0]
    stride = (float(total_frames) - 1.0) / float(latent_frames - 1)
    positions = [0]
    for index in range(1, latent_frames):
        value = 1.0 + (float(index) - 0.5) * stride
        positions.append(int(round(value)))
    return [max(0, min(int(total_frames) - 1, int(value))) for value in positions]


def visit_camera_frames(
    window_entries: list[dict],
    frame_indices: list[int],
    total_frames: int,
    latent_frames: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Camera ``(first_pose, center, rotation)`` for each latent temporal slot."""
    yaws = np.asarray([float(entry["pose"][2]) for entry in window_entries])
    speeds = np.asarray(
        [
            float(np.hypot(entry["ego"][0], entry["ego"][1]))
            for entry in window_entries
        ]
    )
    timestamps = np.asarray([float(entry["ts"]) / 1e6 for entry in window_entries])
    track = relative_track(yaws, speeds, timestamps)
    first_pose = np.asarray(window_entries[0]["pose"][:3], dtype=np.float64)
    frames = []
    for position in latent_progress_positions(total_frames, latent_frames):
        window_index = int(frame_indices[position])
        row = track[window_index]
        center = np.asarray([row[0], 0.0, row[1]], dtype=np.float64)
        frames.append((first_pose, center, camera_rotation(float(row[2]))))
    return frames


def resolve_prototype_camera(
    prototype: dict,
    raw_index: dict,
    positions: dict,
    *,
    frames: int,
    frame_dt: float,
    segment_length_m: float,
    min_progress_coverage: float,
) -> tuple[list[dict], list[int]] | None:
    """Recover the source visit's window entries and frame-index mapping."""
    source = prototype.get("source") or {}
    log_name = str(source.get("log", ""))
    token = str(source.get("token", ""))
    key = (log_name, token)
    if not log_name or not token or key not in positions:
        return None
    entries = raw_index.get(log_name)
    if entries is None:
        return None
    start = int(positions[key])
    if start + int(frames) > len(entries):
        return None
    visit = extract_visit(
        entries,
        start,
        frames=int(frames),
        frame_dt=float(frame_dt),
        segment_length_m=float(segment_length_m),
        min_progress_coverage=float(min_progress_coverage),
    )
    if visit is None:
        return None
    return entries[start : start + int(frames)], [int(v) for v in visit["frame_indices"]]


def render_static_points_to_latent_view(
    static_points_map: np.ndarray,
    camera_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    image_size: tuple[int, int],
    latent_shape: tuple[int, int, int],
    intrinsics: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize static 3D points into ``[T, h_lat, w_lat, 3]`` map points."""
    points = np.asarray(static_points_map, dtype=np.float64)
    image_h, image_w = int(image_size[0]), int(image_size[1])
    latent_frames, latent_h, latent_w = (int(v) for v in latent_shape)
    intrinsic = (
        camera_intrinsics(image_w, image_h)
        if intrinsics is None
        else np.asarray(intrinsics, dtype=np.float64)
    )
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    target_points = np.zeros(
        (latent_frames, latent_h, latent_w, 3), dtype=np.float32
    )
    target_valid = np.zeros((latent_frames, latent_h, latent_w), dtype=bool)
    for slot in range(latent_frames):
        first_pose, center, rotation = camera_frames[slot]
        local = map_to_local(points, first_pose)
        camera_points = (local - center[None, :]) @ rotation
        depth = camera_points[:, 2]
        front = depth > 0.1
        if not np.any(front):
            continue
        front_indices = np.flatnonzero(front)
        cam_front = camera_points[front]
        depth_front = depth[front]
        u = fx * cam_front[:, 0] / depth_front + cx
        v = fy * cam_front[:, 1] / depth_front + cy
        inside = (
            (u >= 0.0)
            & (u < image_w)
            & (v >= 0.0)
            & (v < image_h)
        )
        if not np.any(inside):
            continue
        chosen = front_indices[inside]
        cell_x = np.clip((u[inside] / image_w * latent_w).astype(np.int64), 0, latent_w - 1)
        cell_y = np.clip((v[inside] / image_h * latent_h).astype(np.int64), 0, latent_h - 1)
        depth_inside = depth_front[inside]
        order = np.argsort(-depth_inside)
        cell_id = cell_y * latent_w + cell_x
        flat_points = target_points[slot].reshape(-1, 3)
        flat_valid = target_valid[slot].reshape(-1)
        flat_points[cell_id[order]] = points[chosen[order]].astype(np.float32)
        flat_valid[cell_id[order]] = True
    return target_points.astype(np.float32), target_valid.astype(bool)


def warp_visit_to_prototype_view(
    visit_latent: np.ndarray,
    visit_static_map: np.ndarray | None,
    visit_observed_map: np.ndarray | None,
    visit_camera_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    target_points_map: np.ndarray,
    target_valid: np.ndarray,
    image_size: tuple[int, int],
    intrinsics: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict]:
    """Sample a visit latent at prototype-view static 3D points."""
    latent = np.asarray(visit_latent, dtype=np.float32)
    channels, latent_frames, latent_h, latent_w = latent.shape
    image_h, image_w = int(image_size[0]), int(image_size[1])
    intrinsic = (
        camera_intrinsics(image_w, image_h)
        if intrinsics is None
        else np.asarray(intrinsics, dtype=np.float64)
    )
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    warped = latent.copy()
    warped_static = (
        np.asarray(visit_static_map, dtype=np.float32).copy()
        if visit_static_map is not None
        else None
    )
    warped_observed = (
        np.asarray(visit_observed_map, dtype=np.float32).copy()
        if visit_observed_map is not None
        else None
    )
    if warped_static is not None:
        warped_static[:] = 0.0
    if warped_observed is not None:
        warped_observed[:] = 0.0
    total_valid = 0
    total_warped = 0
    coordinate_shift = []
    for slot in range(latent_frames):
        valid = np.asarray(target_valid[slot], dtype=bool).reshape(-1)
        total_valid += int(valid.sum())
        if not np.any(valid):
            continue
        points = np.asarray(target_points_map[slot], dtype=np.float64).reshape(-1, 3)
        first_pose, center, rotation = visit_camera_frames[slot]
        local = map_to_local(points[valid], first_pose)
        camera_points = (local - center[None, :]) @ rotation
        depth = camera_points[:, 2]
        u = fx * camera_points[:, 0] / np.maximum(depth, 1e-6) + cx
        v = fy * camera_points[:, 1] / np.maximum(depth, 1e-6) + cy
        good = (
            (depth > 0.1)
            & (u >= 0.0)
            & (u < image_w)
            & (v >= 0.0)
            & (v < image_h)
        )
        if not np.any(good):
            continue
        cell_x = np.clip((u[good] / image_w * latent_w).astype(np.int64), 0, latent_w - 1)
        cell_y = np.clip((v[good] / image_h * latent_h).astype(np.int64), 0, latent_h - 1)
        valid_indices = np.flatnonzero(valid)
        good_indices = valid_indices[good]
        target_y = good_indices // latent_w
        target_x = good_indices % latent_w
        warped[:, slot, target_y, target_x] = latent[:, slot, cell_y, cell_x]
        if warped_static is not None:
            warped_static[slot, target_y, target_x] = visit_static_map[
                slot, cell_y, cell_x
            ]
        if warped_observed is not None:
            warped_observed[slot, target_y, target_x] = visit_observed_map[
                slot, cell_y, cell_x
            ]
        total_warped += int(good.sum())
        if len(target_y) > 0:
            cell_target = target_y * latent_w + target_x
            cell_source = cell_y * latent_w + cell_x
            coordinate_shift.append(
                float(np.mean(np.abs(cell_target - cell_source))) / max(latent_w * latent_h, 1)
            )
    coverage = float(total_warped / max(total_valid, 1))
    stats = {
        "target_valid_fraction": round(float(np.asarray(target_valid).mean()), 4),
        "warp_coverage": round(coverage, 4),
        "mean_latent_cell_shift": round(
            float(np.mean(coordinate_shift)) if coordinate_shift else 0.0, 4
        ),
    }
    return warped, warped_static, warped_observed, stats
