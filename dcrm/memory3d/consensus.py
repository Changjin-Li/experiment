"""3D static-consensus weights from multi-visit VGGT point clouds."""

from __future__ import annotations

import math

import numpy as np

from dcrm.memory3d.geometry import posterior_latent_bins

DEFAULT_REGION_BOUNDS = (
    (-30.0, 30.0),  # x_right in metres
    (-30.0, 60.0),  # y_down relative to the camera plane
    (-10.0, 90.0),  # z_forward in metres
)


def _region_mask(points: np.ndarray, bounds) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    valid = np.isfinite(array).all(axis=1)
    for axis, (low, high) in enumerate(bounds):
        valid &= (array[:, axis] >= float(low)) & (array[:, axis] <= float(high))
    return valid


def build_voxel_consensus(
    points_per_visit: list[np.ndarray],
    voxel_size: float = 0.35,
    min_visits: int = 2,
    bounds=DEFAULT_REGION_BOUNDS,
    point_conf_per_visit: list[np.ndarray] | None = None,
    min_visit_fraction: float = 0.0,
) -> dict:
    """Build confidence-weighted static voxel consensus across visits.

    A voxel is static when observed by at least
    ``max(min_visits, ceil(min_visit_fraction * n_visits))`` distinct visits.
    Per-point confidence weights the voxel centroid but not the distinct-visit
    support count, so low-confidence depth adds little geometric noise and
    high-repeat segments require proportionally more independent evidence.
    """
    if not points_per_visit:
        return {
            "static_points": np.zeros((0, 3), dtype=np.float32),
            "static_support": np.zeros((0,), dtype=np.int32),
            "point_support": [],
            "stats": {
                "raw_points": 0,
                "valid_points": 0,
                "voxels": 0,
                "static_voxels": 0,
                "min_required_visits": int(min_visits),
            },
        }
    n_visits = len(points_per_visit)
    arrays = [np.asarray(points, dtype=np.float64).reshape(-1, 3) for points in points_per_visit]
    valid_masks = [_region_mask(points, bounds) for points in arrays]
    valid_points = [points[mask] for points, mask in zip(arrays, valid_masks)]
    if point_conf_per_visit is None:
        confidences = [np.ones(len(points), dtype=np.float64) for points in arrays]
    else:
        confidences = [
            np.asarray(conf, dtype=np.float64).reshape(-1)
            for conf in point_conf_per_visit
        ]
        for visit_id, points in enumerate(arrays):
            if len(confidences[visit_id]) != len(points):
                raise ValueError("point confidence length must match point count")
    raw_points = int(sum(len(points) for points in arrays))
    flat = [points for points in valid_points if len(points) > 0]
    min_required_adaptive = max(
        int(min_visits),
        int(math.ceil(max(float(min_visit_fraction), 0.0) * n_visits)),
        1,
    )
    if not flat:
        return {
            "static_points": np.zeros((0, 3), dtype=np.float32),
            "static_support": np.zeros((0,), dtype=np.int32),
            "point_support": [np.zeros(len(points), dtype=np.int32) for points in arrays],
            "stats": {
                "raw_points": raw_points,
                "valid_points": 0,
                "voxels": 0,
                "static_voxels": 0,
                "min_required_visits": min_required_adaptive,
            },
        }
    points = np.concatenate(flat, axis=0)
    valid_weights = np.concatenate(
        [
            confidences[visit_id][valid_masks[visit_id]]
            for visit_id in range(n_visits)
            if len(valid_points[visit_id]) > 0
        ]
    )
    valid_weights = np.clip(valid_weights, 0.05, 1.0)
    visit_ids = np.concatenate(
        [
            np.full(len(points_i), visit_id, dtype=np.int64)
            for visit_id, points_i in enumerate(valid_points)
            if len(points_i) > 0
        ]
    )
    keys = np.floor(points / max(float(voxel_size), 1e-4)).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    pair_keys = inverse.astype(np.int64) * int(n_visits) + visit_ids
    unique_pairs = np.unique(pair_keys)
    voxel_ids = unique_pairs // int(n_visits)
    support_per_voxel = np.bincount(voxel_ids, minlength=len(unique_keys)).astype(np.int32)
    point_support_flat = support_per_voxel[inverse]

    static_voxel_index = np.flatnonzero(support_per_voxel >= min_required_adaptive)
    static_points = np.zeros((0, 3), dtype=np.float32)
    if len(static_voxel_index) > 0:
        remap = np.full(len(unique_keys), -1, dtype=np.int64)
        remap[static_voxel_index] = np.arange(len(static_voxel_index), dtype=np.int64)
        point_static = remap[inverse]
        keep = point_static >= 0
        sums = np.zeros((len(static_voxel_index), 3), dtype=np.float64)
        counts = np.zeros((len(static_voxel_index),), dtype=np.float64)
        np.add.at(sums, point_static[keep], points[keep] * valid_weights[keep, None])
        np.add.at(counts, point_static[keep], valid_weights[keep])
        static_points = (sums / np.maximum(counts[:, None], 1e-6)).astype(np.float32)

    point_support = []
    cursor = 0
    for visit_id, points_i in enumerate(valid_points):
        support = np.zeros(len(arrays[visit_id]), dtype=np.int32)
        if len(points_i) > 0:
            support[valid_masks[visit_id]] = point_support_flat[cursor : cursor + len(points_i)]
            cursor += len(points_i)
        point_support.append(support)

    return {
        "static_points": static_points,
        "static_support": support_per_voxel[static_voxel_index].astype(np.int32),
        "point_support": point_support,
        "min_required_visits": int(min_required_adaptive),
        "stats": {
            "raw_points": raw_points,
            "valid_points": int(len(points)),
            "voxels": int(len(unique_keys)),
            "static_voxels": int(len(static_voxel_index)),
            "static_fraction": round(float(len(static_voxel_index)) / max(len(unique_keys), 1), 4),
            "min_required_visits": int(min_required_adaptive),
            "mean_point_confidence": round(float(valid_weights.mean()), 4),
        },
    }


def area_pool_ratio(
    values: np.ndarray,
    mask: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Area-pool ``values / mask`` onto a ``(target_h, target_w)`` grid."""
    value_array = np.asarray(values, dtype=np.float64)
    mask_array = np.asarray(mask, dtype=np.float64)
    if value_array.shape != mask_array.shape:
        raise ValueError("values and mask must have the same shape")
    target_h, target_w = int(target_shape[0]), int(target_shape[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError("target shape must be positive")
    source_h, source_w = value_array.shape
    if (source_h, source_w) == (target_h, target_w):
        return (value_array / np.maximum(mask_array, 1e-6)).astype(np.float32)
    row_index = np.minimum(
        (np.arange(source_h) * target_h) // max(source_h, 1), target_h - 1
    )
    column_index = np.minimum(
        (np.arange(source_w) * target_w) // max(source_w, 1), target_w - 1
    )
    cells = (row_index[:, None] * target_w + column_index[None, :]).reshape(-1)
    sums = np.bincount(cells, weights=value_array.reshape(-1), minlength=target_h * target_w)
    counts = np.bincount(cells, weights=mask_array.reshape(-1), minlength=target_h * target_w)
    pooled = sums / np.maximum(counts, 1e-6)
    return pooled.reshape(target_h, target_w).astype(np.float32)


def _pool_temporal_maps(
    slot_maps: np.ndarray,
    sampled_positions: list[int],
    total_frames: int,
    latent_frames: int,
) -> np.ndarray:
    bins = posterior_latent_bins(total_frames, latent_frames, list(sampled_positions))
    latent_h, latent_w = slot_maps.shape[1], slot_maps.shape[2]
    maps = np.zeros((latent_frames, latent_h, latent_w), dtype=np.float32)
    positions = np.asarray(sampled_positions, dtype=np.float64)
    for latent_index in range(latent_frames):
        assigned = bins.get(latent_index, [])
        if assigned:
            maps[latent_index] = np.mean(slot_maps[assigned], axis=0)
        else:
            if latent_frames <= 1:
                expected = 0.0
            else:
                expected = 1.0 + (float(latent_index) - 1.0) * (
                    (float(total_frames) - 1.0) / float(max(latent_frames - 1, 1))
                )
                expected = max(0.0, expected)
            nearest = int(np.argmin(np.abs(positions - expected)))
            maps[latent_index] = slot_maps[nearest]
    return np.clip(maps, 0.0, 1.0).astype(np.float32)


def build_visit_static_and_observed_maps(
    frame_slots: np.ndarray,
    pixel_y: np.ndarray,
    pixel_x: np.ndarray,
    point_support: np.ndarray,
    image_shape: tuple[int, int],
    sampled_positions: list[int],
    total_frames: int,
    latent_shape: tuple[int, int, int],
    point_conf: np.ndarray | None = None,
    support_target: float = 2.0,
    point_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-visit latent static-support and observed-coverage maps."""
    n_slots = len(sampled_positions)
    if n_slots == 0:
        raise ValueError("at least one sampled VGGT frame is required")
    height, width = int(image_shape[0]), int(image_shape[1])
    slot_values = np.zeros((n_slots, height, width), dtype=np.float64)
    slot_mask = np.zeros((n_slots, height, width), dtype=np.float64)
    if len(pixel_y) > 0:
        support = np.asarray(point_support, dtype=np.float64)
        target = max(float(support_target), 2.0)
        score = np.clip((support - 1.0) / (target - 1.0), 0.0, 1.0)
        if point_conf is not None:
            score = score * np.clip(np.asarray(point_conf, dtype=np.float64), 0.0, 1.0)
        if point_weight is not None:
            score = score * np.clip(
                np.asarray(point_weight, dtype=np.float64), 0.0, 1.0
            )
        slots = np.asarray(frame_slots, dtype=np.int64)
        np.add.at(slot_values, (slots, pixel_y, pixel_x), score)
        np.add.at(slot_mask, (slots, pixel_y, pixel_x), 1.0)
    latent_frames, latent_h, latent_w = (int(value) for value in latent_shape)
    slot_static = np.zeros((n_slots, latent_h, latent_w), dtype=np.float32)
    slot_observed = np.zeros((n_slots, latent_h, latent_w), dtype=np.float32)
    ones = np.ones((height, width), dtype=np.float64)
    for slot in range(n_slots):
        slot_static[slot] = area_pool_ratio(
            slot_values[slot], slot_mask[slot], (latent_h, latent_w)
        )
        slot_observed[slot] = area_pool_ratio(
            slot_mask[slot], ones, (latent_h, latent_w)
        )
    static_maps = _pool_temporal_maps(
        slot_static, sampled_positions, total_frames, latent_frames
    )
    observed_maps = _pool_temporal_maps(
        slot_observed, sampled_positions, total_frames, latent_frames
    )
    return static_maps, observed_maps


def build_visit_static_maps(
    frame_slots: np.ndarray,
    pixel_y: np.ndarray,
    pixel_x: np.ndarray,
    point_support: np.ndarray,
    image_shape: tuple[int, int],
    sampled_positions: list[int],
    total_frames: int,
    latent_shape: tuple[int, int, int],
    support_tau: float = 1.0,
    point_conf: np.ndarray | None = None,
) -> np.ndarray:
    """Project per-point 3D static support into ``[T, h, w]`` latent weights."""
    static_maps, _ = build_visit_static_and_observed_maps(
        frame_slots,
        pixel_y,
        pixel_x,
        point_support,
        image_shape,
        sampled_positions,
        total_frames,
        latent_shape,
        point_conf=point_conf,
        support_target=1.0 + max(float(support_tau), 1e-6),
    )
    return static_maps
