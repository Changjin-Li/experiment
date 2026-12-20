"""Visibility and free-space constrained multi-visit geometric consistency.

The baseline voxel consensus only counts how many visits place a point inside a
voxel.  That cannot tell a real static surface apart from a dynamic object seen
by one visit, a region that is simply occluded in other visits, or a false
overlap caused by depth errors.  This module adds a projected depth-map
visibility test:

1. every visit builds a z-buffered depth map for each of its camera frames from
   its own reconstructed point cloud;
2. every occupied voxel is projected into all visit depth maps and classified
   per visit as surface support, free-space conflict, occluded or unknown;
3. voxels need enough supported visits and few free-space conflicts to become
   static, while cross-visit centroid dispersion reduces confidence for noisy
   depth overlaps;
4. per-point static weights combine voxel confidence and the distance to the
   robust fused voxel centroid, so outlier depth samples are down-weighted in
   the per-visit static maps.
"""

from __future__ import annotations

import math
import numpy as np

from memwam.memory3d.geometry import (
    camera_intrinsics,
    local_to_map,
    map_to_local,
)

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


def _grid_shape(image_size: tuple[int, int], grid_scale: int) -> tuple[int, int]:
    scale = max(int(grid_scale), 1)
    height = max(int(image_size[0]) // scale, 4)
    width = max(int(image_size[1]) // scale, 4)
    return height, width


def _project_map_points(
    map_points: np.ndarray,
    camera_frame: tuple[np.ndarray, np.ndarray, np.ndarray],
    image_size: tuple[int, int],
    grid_shape: tuple[int, int],
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first_pose, center, rotation = camera_frame
    local = map_to_local(map_points, first_pose)
    camera = (local - center[None, :]) @ rotation
    depth = camera[:, 2]
    front = depth > 0.1
    image_h, image_w = int(image_size[0]), int(image_size[1])
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    safe_depth = np.where(front, depth, 1.0)
    u = fx * camera[:, 0] / safe_depth + cx
    v = fy * camera[:, 1] / safe_depth + cy
    inside = (
        front
        & (u >= 0.0)
        & (u < image_w)
        & (v >= 0.0)
        & (v < image_h)
    )
    grid_h, grid_w = int(grid_shape[0]), int(grid_shape[1])
    cell_y = np.clip(
        (v / float(image_h) * grid_h).astype(np.int64), 0, grid_h - 1
    )
    cell_x = np.clip(
        (u / float(image_w) * grid_w).astype(np.int64), 0, grid_w - 1
    )
    cell = cell_y * grid_w + cell_x
    return inside, depth, cell


def _build_visit_depth_maps(
    map_points: np.ndarray,
    camera_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    image_size: tuple[int, int],
    grid_shape: tuple[int, int],
    intrinsics: np.ndarray,
) -> np.ndarray:
    grid_h, grid_w = int(grid_shape[0]), int(grid_shape[1])
    depth_maps = np.full(
        (len(camera_frames), grid_h * grid_w), np.inf, dtype=np.float32
    )
    for slot, frame in enumerate(camera_frames):
        inside, depth, cell = _project_map_points(
            map_points, frame, image_size, grid_shape, intrinsics
        )
        if np.any(inside):
            np.minimum.at(
                depth_maps[slot],
                cell[inside],
                depth[inside].astype(np.float32),
            )
    return depth_maps.reshape(len(camera_frames), grid_h, grid_w)


def _weighted_group_mean(
    groups: np.ndarray,
    weights: np.ndarray,
    values: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    denominator = np.maximum(
        np.bincount(groups, weights=weights, minlength=n_groups), 1e-8
    )
    if values.ndim == 1:
        return (
            np.bincount(groups, weights=weights * values, minlength=n_groups)
            / denominator
        )
    result = np.zeros((n_groups,) + values.shape[1:], dtype=np.float64)
    for index in range(values.shape[1]):
        result[:, index] = (
            np.bincount(
                groups,
                weights=weights * values[:, index],
                minlength=n_groups,
            )
            / denominator
        )
    return result


def build_visibility_consensus(
    canonical_points_per_visit: list[np.ndarray],
    visit_camera_frames: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    canonical_frame: np.ndarray,
    image_size: tuple[int, int],
    *,
    voxel_size: float = 0.35,
    min_visits: int = 2,
    bounds=DEFAULT_REGION_BOUNDS,
    point_conf_per_visit: list[np.ndarray] | None = None,
    min_visit_fraction: float = 0.0,
    surface_tolerance: float = 0.75,
    surface_ratio: float = 0.06,
    conflict_weight: float = 1.0,
    max_conflict_fraction: float = 0.5,
    consistency_sigma: float = 0.75,
    observation_sigma: float = 0.75,
    grid_scale: int = 4,
) -> dict:
    """Build visibility-aware static voxel consensus across visits."""
    n_visits = len(canonical_points_per_visit)
    arrays = [
        np.asarray(points, dtype=np.float64).reshape(-1, 3)
        for points in canonical_points_per_visit
    ]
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
    min_required = max(
        int(min_visits),
        int(math.ceil(max(float(min_visit_fraction), 0.0) * n_visits)),
        1,
    )
    empty_maps = [np.zeros(len(points), dtype=np.int32) for points in arrays]
    empty_weights = [np.zeros(len(points), dtype=np.float32) for points in arrays]
    if not any(len(points) > 0 for points in valid_points):
        return {
            "static_points": np.zeros((0, 3), dtype=np.float32),
            "static_support": np.zeros((0,), dtype=np.int32),
            "point_support": empty_maps,
            "point_static_weight": empty_weights,
            "min_required_visits": int(min_required),
            "stats": {
                "raw_points": raw_points,
                "valid_points": 0,
                "voxels": 0,
                "static_voxels": 0,
                "min_required_visits": int(min_required),
                "mean_free_conflicts": 0.0,
                "rejected_by_visibility": 0,
            },
        }

    flat_points = [points for points in valid_points if len(points) > 0]
    flat_weights = [
        np.clip(confidences[visit_id][valid_masks[visit_id]], 0.05, 1.0)
        for visit_id in range(n_visits)
        if len(valid_points[visit_id]) > 0
    ]
    points = np.concatenate(flat_points, axis=0)
    weights = np.concatenate(flat_weights, axis=0)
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
    n_voxels = int(len(unique_keys))

    pair_keys = inverse.astype(np.int64) * int(n_visits) + visit_ids
    unique_pairs, pair_inverse = np.unique(pair_keys, return_inverse=True)
    pair_inverse = pair_inverse.reshape(-1)
    pair_voxel = unique_pairs // int(n_visits)
    pair_visit = unique_pairs % int(n_visits)
    pair_weight = np.bincount(
        pair_inverse, weights=weights, minlength=len(unique_pairs)
    )
    pair_weight = np.maximum(pair_weight, 1e-8)
    pair_positions = np.zeros((len(unique_pairs), 3), dtype=np.float64)
    for axis in range(3):
        pair_positions[:, axis] = (
            np.bincount(
                pair_inverse,
                weights=weights * points[:, axis],
                minlength=len(unique_pairs),
            )
            / pair_weight
        )
    voxel_weight = np.maximum(
        np.bincount(pair_voxel, weights=pair_weight, minlength=n_voxels), 1e-8
    )
    voxel_centroids = np.zeros((n_voxels, 3), dtype=np.float64)
    for axis in range(3):
        voxel_centroids[:, axis] = (
            np.bincount(
                pair_voxel,
                weights=pair_weight * pair_positions[:, axis],
                minlength=n_voxels,
            )
            / voxel_weight
        )
    sigma2 = max(float(consistency_sigma) ** 2, 1e-6)
    for _ in range(2):
        delta = pair_positions - voxel_centroids[pair_voxel]
        distance2 = np.sum(delta * delta, axis=1)
        robust = np.clip(np.exp(-0.5 * distance2 / sigma2), 0.05, 1.0)
        effective = pair_weight * robust
        voxel_centroids = _weighted_group_mean(
            pair_voxel, effective, pair_positions, n_voxels
        )
    delta = pair_positions - voxel_centroids[pair_voxel]
    distance2 = np.sum(delta * delta, axis=1)
    spread2 = (
        np.bincount(
            pair_voxel,
            weights=pair_weight * distance2,
            minlength=n_voxels,
        )
        / voxel_weight
    )

    intrinsics = camera_intrinsics(int(image_size[1]), int(image_size[0]))
    grid_shape = _grid_shape(image_size, int(grid_scale))
    canonical_voxels = voxel_centroids.astype(np.float32)
    map_voxels = local_to_map(canonical_voxels, canonical_frame).astype(np.float64)
    visit_depth_maps = []
    for visit_id in range(n_visits):
        visit_points_map = local_to_map(
            arrays[visit_id][valid_masks[visit_id]], canonical_frame
        ).astype(np.float64)
        if len(visit_points_map) == 0:
            visit_depth_maps.append(None)
            continue
        frames = visit_camera_frames[visit_id]
        if not frames:
            visit_depth_maps.append(None)
            continue
        visit_depth_maps.append(
            _build_visit_depth_maps(
                visit_points_map, frames, image_size, grid_shape, intrinsics
            )
        )

    support_count = np.zeros(n_voxels, dtype=np.int32)
    free_count = np.zeros(n_voxels, dtype=np.int32)
    occluded_count = np.zeros(n_voxels, dtype=np.int32)
    for visit_id in range(n_visits):
        occupied = np.zeros(n_voxels, dtype=bool)
        visit_pair_mask = pair_visit == visit_id
        if np.any(visit_pair_mask):
            occupied[pair_voxel[visit_pair_mask]] = True
        matched = np.zeros(n_voxels, dtype=bool)
        free_seen = np.zeros(n_voxels, dtype=bool)
        occluded_seen = np.zeros(n_voxels, dtype=bool)
        depth_maps = visit_depth_maps[visit_id]
        if depth_maps is not None:
            for slot, frame in enumerate(visit_camera_frames[visit_id]):
                inside, depth, cell = _project_map_points(
                    map_voxels, frame, image_size, grid_shape, intrinsics
                )
                if not np.any(inside):
                    continue
                indices = np.flatnonzero(inside)
                depth_observed = depth_maps[slot].reshape(-1)[cell[indices]]
                available = np.isfinite(depth_observed)
                if not np.any(available):
                    continue
                indices = indices[available]
                depth_voxel = depth[indices]
                difference = depth_observed[available] - depth_voxel
                tolerance = np.maximum(
                    float(voxel_size),
                    float(surface_tolerance)
                    + float(surface_ratio) * depth_voxel,
                )
                match_mask = (difference >= -tolerance) & (
                    difference <= tolerance
                )
                matched[indices[match_mask]] = True
                free_seen[indices[difference > tolerance]] = True
                occluded_seen[indices[difference < -tolerance]] = True
        visit_support = occupied | matched
        visit_free = (~visit_support) & free_seen
        visit_occluded = (~visit_support) & (~free_seen) & occluded_seen
        support_count += visit_support.astype(np.int32)
        free_count += visit_free.astype(np.int32)
        occluded_count += visit_occluded.astype(np.int32)

    total_evidence = np.maximum(support_count + free_count, 1).astype(np.float64)
    conflict_fraction = free_count.astype(np.float64) / total_evidence
    accepted = (
        (support_count >= min_required)
        & (support_count.astype(np.float64) > float(conflict_weight) * free_count)
        & (conflict_fraction <= float(max_conflict_fraction))
    )
    rejected_by_visibility = (support_count >= min_required) & (~accepted)
    consistency = np.exp(-np.maximum(spread2, 0.0) / sigma2)
    conflict_penalty = np.exp(
        -float(conflict_weight)
        * free_count.astype(np.float64)
        / np.maximum(support_count, 1)
    )
    voxel_confidence = np.clip(consistency * conflict_penalty, 0.0, 1.0)
    voxel_confidence[~accepted] = 0.0

    static_points = voxel_centroids[accepted].astype(np.float32)
    static_support = support_count[accepted].astype(np.int32)

    observation_scale = 2.0 * max(float(observation_sigma) ** 2, 1e-6)
    point_support = []
    point_static_weight = []
    cursor = 0
    for visit_id, points_i in enumerate(valid_points):
        support_out = np.zeros(len(arrays[visit_id]), dtype=np.int32)
        weight_out = np.zeros(len(arrays[visit_id]), dtype=np.float32)
        if len(points_i) > 0:
            point_inverse = inverse[cursor : cursor + len(points_i)]
            cursor += len(points_i)
            support_out[valid_masks[visit_id]] = support_count[point_inverse]
            local_delta = points_i - voxel_centroids[point_inverse]
            local_distance2 = np.sum(local_delta * local_delta, axis=1)
            observation = np.exp(-local_distance2 / observation_scale)
            local_weight = voxel_confidence[point_inverse] * observation
            local_weight[~accepted[point_inverse]] = 0.0
            weight_out[valid_masks[visit_id]] = local_weight.astype(np.float32)
        point_support.append(support_out)
        point_static_weight.append(weight_out)

    return {
        "static_points": static_points,
        "static_support": static_support,
        "point_support": point_support,
        "point_static_weight": point_static_weight,
        "min_required_visits": int(min_required),
        "stats": {
            "raw_points": raw_points,
            "valid_points": int(len(points)),
            "voxels": int(n_voxels),
            "static_voxels": int(len(static_points)),
            "static_fraction": round(
                float(len(static_points)) / max(n_voxels, 1), 4
            ),
            "min_required_visits": int(min_required),
            "mean_point_confidence": round(float(weights.mean()), 4),
            "mean_free_conflicts": round(float(free_count.mean()), 4),
            "mean_occluded_visits": round(float(occluded_count.mean()), 4),
            "rejected_by_visibility": int(np.sum(rejected_by_visibility)),
            "mean_voxel_confidence": round(
                float(voxel_confidence[accepted].mean())
                if len(static_points)
                else 0.0,
                4,
            ),
        },
    }
