"""Camera geometry helpers for 3D multi-visit route-memory fusion.

Points in the canonical segment frame use the same axes as a forward-facing ego
camera: ``(x_right, y_down, z_forward)``.  Global ego-frame points are converted
to that frame with the same convention as :mod:`dcrm.memory.segments`; the
vertical axis is the camera-frame down coordinate relative to the camera plane.
"""

from __future__ import annotations

import math

import numpy as np

# nuScenes CAM_FRONT intrinsics at 1600x900 (NAVSIM blobs are 1920x1080).
BASE_WIDTH, BASE_HEIGHT = 1600.0, 900.0
BASE_FX, BASE_FY = 1252.8131016774014, 1248.9934898567274
BASE_CX, BASE_CY = 826.99315, 481.26146


def camera_intrinsics(width: int, height: int) -> np.ndarray:
    """``CAM_FRONT`` intrinsics for an image of ``width`` x ``height`` pixels."""
    sx = float(width) / BASE_WIDTH
    sy = float(height) / BASE_HEIGHT
    return np.asarray(
        [
            [BASE_FX * sx, 0.0, BASE_CX * sx],
            [0.0, BASE_FY * sy, BASE_CY * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def camera_rotation(yaw: float) -> np.ndarray:
    """Camera-to-ego-local-world rotation for an ego yaw.

    Local axes are X right, Y down, Z forward; positive yaw turns left, so the
    camera forward axis ``[0, 0, 1]`` maps to ``[-sin(yaw), 0, cos(yaw)]``.
    """
    cosine = math.cos(float(yaw))
    sine = math.sin(float(yaw))
    return np.asarray(
        [
            [cosine, 0.0, -sine],
            [0.0, 1.0, 0.0],
            [sine, 0.0, cosine],
        ],
        dtype=np.float64,
    )


def local_to_map(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Move ego-local ``(x_right, y_down, z_forward)`` points to map coords."""
    array = np.asarray(points, dtype=np.float64)
    x, y, yaw = (float(value) for value in np.asarray(pose, dtype=np.float64)[:3])
    x_right, y_down, z_forward = array[:, 0], array[:, 1], array[:, 2]
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    map_x = x + x_right * sine + z_forward * cosine
    map_y = y - x_right * cosine + z_forward * sine
    return np.stack([map_x, map_y, y_down], axis=1).astype(np.float32)


def map_to_local(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Inverse of :func:`local_to_map` for one ego or canonical pose."""
    array = np.asarray(points, dtype=np.float64)
    x, y, yaw = (float(value) for value in np.asarray(pose, dtype=np.float64)[:3])
    dx = array[:, 0] - x
    dy = array[:, 1] - y
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    x_right = dx * sine - dy * cosine
    z_forward = dx * cosine + dy * sine
    return np.stack([x_right, array[:, 2], z_forward], axis=1).astype(np.float32)


def map_to_canonical(points: np.ndarray, canonical_frame: np.ndarray) -> np.ndarray:
    """Express map points in a memory segment's canonical ego frame."""
    return map_to_local(points, canonical_frame)


def canonical_to_map(points: np.ndarray, canonical_frame: np.ndarray) -> np.ndarray:
    """Express canonical segment points back in map coordinates."""
    return local_to_map(points, canonical_frame)


def kabsch_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation ``R`` minimizing ``||R a_i - b_i||`` over frame pairs."""
    matrix = np.zeros((3, 3), dtype=np.float64)
    for source_i, target_i in zip(source, target):
        matrix += np.asarray(target_i, dtype=np.float64) @ np.asarray(
            source_i, dtype=np.float64
        ).T
    u, _, vt = np.linalg.svd(matrix)
    correction = np.ones(3, dtype=np.float64)
    correction[2] = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag(correction) @ vt


def align_similarity(
    vggt_rotations: np.ndarray,
    vggt_centers: np.ndarray,
    known_rotations: np.ndarray,
    known_centers: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit ``p -> scale * R p + t`` mapping VGGT world to known ego world."""
    rotation = kabsch_rotation(vggt_rotations, known_rotations)
    aligned = np.asarray(vggt_centers, dtype=np.float64) @ rotation.T
    delta_a = aligned - aligned.mean(axis=0)
    delta_k = np.asarray(known_centers, dtype=np.float64) - np.asarray(
        known_centers, dtype=np.float64
    ).mean(axis=0)
    denominator = float(np.sum(delta_a * delta_a))
    scale = float(np.sum(delta_k * delta_a) / denominator) if denominator > 1e-12 else 1.0
    scale = max(scale, 1e-4)
    translation = (
        np.asarray(known_centers, dtype=np.float64).mean(axis=0)
        - scale * aligned.mean(axis=0)
    )
    return scale, rotation, translation


def camera_poses_from_extrinsic(
    extrinsic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return camera centers and camera-to-world rotations from ``[S,3,4]``."""
    centers = []
    rotations = []
    for index in range(int(extrinsic.shape[0])):
        r_w2c = np.asarray(extrinsic[index, :, :3], dtype=np.float64)
        t_w2c = np.asarray(extrinsic[index, :, 3], dtype=np.float64)
        r_c2w = r_w2c.T
        centers.append(-r_c2w @ t_w2c)
        rotations.append(r_c2w)
    return np.stack(centers, axis=0), np.stack(rotations, axis=0)


def unproject_depth_frame(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    rotation: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    """Back-project one z-depth map into the surrounding world frame.

    ``rotation`` maps camera axes to world axes and ``center`` is the camera
    center in world coordinates.  Returns ``[H, W, 3]`` points.
    """
    array = np.asarray(depth, dtype=np.float64)
    height, width = array.shape
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x_cam = (u - cx) * array / fx
    y_cam = (v - cy) * array / fy
    camera_points = np.stack([x_cam, y_cam, array], axis=-1)
    rotation = np.asarray(rotation, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64).reshape(1, 1, 3)
    return (camera_points @ rotation.T + center).astype(np.float32)


def estimate_road_depth_scale(
    depth: np.ndarray,
    confidence: np.ndarray,
    intrinsic: np.ndarray,
    ground_height: float = 1.7,
    row_range: tuple[float, float] = (0.72, 0.99),
    column_range: tuple[float, float] = (0.20, 0.80),
) -> float:
    """Metric scale of relative VGGT depth from the flat road plane prior.

    For a camera ``ground_height`` above a flat road, a pixel below the horizon
    observes the road at ``ground_height * fy / (v - cy)``.  The median ratio of
    this expected metric depth to VGGT depth over the lower road region gives a
    robust per-visit scale.
    """
    depth_array = np.asarray(depth, dtype=np.float64)
    conf_array = np.asarray(confidence, dtype=np.float64)
    frames, height, width = depth_array.shape
    fy = float(intrinsic[1, 1])
    cy = float(intrinsic[1, 2])
    y0 = int(row_range[0] * height)
    y1 = min(int(row_range[1] * height), height)
    x0 = int(column_range[0] * width)
    x1 = int(column_range[1] * width)
    if y1 <= y0 or x1 <= x0:
        return 1.0
    ys, xs = np.meshgrid(
        np.arange(y0, y1), np.arange(x0, x1), indexing="ij"
    )
    expected = ground_height * fy / np.maximum(ys.astype(np.float64) - cy, 1.0)
    ratios = []
    for index in range(frames):
        values = depth_array[index][ys, xs]
        scores = conf_array[index][ys, xs]
        valid = np.isfinite(values) & (values > 0.05) & np.isfinite(scores)
        if np.any(valid):
            ratios.append(float(np.median(expected[valid] / values[valid])))
    if not ratios:
        return 1.0
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 1e-4:
        return 1.0
    return scale


def posterior_latent_bins(
    frames: int, latent_frames: int, sampled_positions: list[int]
) -> dict[int, list[int]]:
    """Map sampled input-frame positions to VAE latent temporal slots.

    The Wan VAE encodes frame zero on its own and then compresses groups of
    roughly equal length, so for 9 frames and 3 latent frames the bins are
    ``{0: [0], 1: [1..4], 2: [5..8]}``.
    """
    if latent_frames <= 1:
        return {0: list(sampled_positions)}
    stride = (float(frames) - 1.0) / float(latent_frames - 1)
    bins: dict[int, list[int]] = {}
    for slot, position in enumerate(sampled_positions):
        if position <= 0:
            index = 0
        else:
            index = 1 + int(math.floor((float(position) - 1.0) / max(stride, 1e-6)))
        index = max(0, min(int(latent_frames) - 1, index))
        bins.setdefault(index, []).append(slot)
    return bins
