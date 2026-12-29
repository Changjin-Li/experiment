"""Uncertainty-aware multi-visit surfel feature fusion."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from memwam.memory.static3d.geometry import (
    camera_intrinsics,
    local_to_map,
    map_to_local,
)
from memwam.memory.static3d.geometry import posterior_latent_bins


def _slot_to_latent_map(
    total_frames: int,
    latent_frames: int,
    sampled_positions: list[int],
) -> np.ndarray:
    n_slots = len(sampled_positions)
    mapping = np.zeros(n_slots, dtype=np.int64)
    bins = posterior_latent_bins(total_frames, latent_frames, list(sampled_positions))
    assigned = np.zeros(n_slots, dtype=bool)
    for latent_index, slots in bins.items():
        for slot in slots:
            mapping[slot] = int(latent_index)
            assigned[slot] = True
    if not bool(assigned.all()):
        positions = np.asarray(sampled_positions, dtype=np.float64)
        for slot in np.flatnonzero(~assigned):
            nearest = int(np.argmin(np.abs(positions - positions[slot])))
            mapping[slot] = mapping[nearest] if assigned[nearest] else 0
    return mapping


def build_visit_surfels(
    reconstruction,
    canonical_points: np.ndarray,
    visit_latent: np.ndarray,
    visit_index: int,
    *,
    point_weight: np.ndarray | None = None,
    sigma_min: float = 0.05,
    sigma_span: float = 0.5,
    min_points_per_surfel: float = 4.0,
) -> dict:
    """Aggregate one visit's sampled 3D points into latent-cell surfels."""
    points = np.asarray(canonical_points, dtype=np.float64)
    latent = np.asarray(visit_latent, dtype=np.float32)
    channels, latent_frames, latent_h, latent_w = latent.shape
    if len(points) == 0:
        return {
            "positions": np.zeros((0, 3), dtype=np.float32),
            "variance": np.zeros((0,), dtype=np.float32),
            "quality": np.zeros((0,), dtype=np.float32),
            "features": np.zeros((0, channels), dtype=np.float32),
            "visit_index": np.zeros((0,), dtype=np.int64),
            "voxel_ids": np.zeros((0,), dtype=np.int64),
        }
    slot_map = _slot_to_latent_map(
        int(reconstruction.total_frames),
        int(latent_frames),
        list(reconstruction.sampled_positions),
    )
    slots = np.asarray(reconstruction.frame_slots, dtype=np.int64)
    latent_t = slot_map[slots]
    image_h, image_w = reconstruction.image_shape
    latent_y = np.clip(
        (
            np.asarray(reconstruction.pixel_y, dtype=np.float64)
            / float(image_h)
            * latent_h
        ).astype(np.int64),
        0,
        latent_h - 1,
    )
    latent_x = np.clip(
        (
            np.asarray(reconstruction.pixel_x, dtype=np.float64)
            / float(image_w)
            * latent_w
        ).astype(np.int64),
        0,
        latent_w - 1,
    )
    cell_ids = (latent_t * latent_h + latent_y) * latent_w + latent_x
    confidences = np.clip(
        np.asarray(reconstruction.point_conf, dtype=np.float64), 0.05, 1.0
    )
    static_weights = (
        np.ones(len(points), dtype=np.float64)
        if point_weight is None
        else np.clip(np.asarray(point_weight, dtype=np.float64), 0.0, 1.0)
    )
    active = static_weights > 1e-6
    if not np.any(active):
        return {
            "positions": np.zeros((0, 3), dtype=np.float32),
            "variance": np.zeros((0,), dtype=np.float32),
            "quality": np.zeros((0,), dtype=np.float32),
            "features": np.zeros((0, channels), dtype=np.float32),
            "visit_index": np.zeros((0,), dtype=np.int64),
            "voxel_ids": np.zeros((0,), dtype=np.int64),
        }
    points = points[active]
    cell_ids = cell_ids[active]
    confidences = confidences[active]
    static_weights = static_weights[active]
    combined = np.maximum(confidences * static_weights, 1e-8)
    unique_cells, inverse = np.unique(cell_ids, return_inverse=True)
    inverse = inverse.reshape(-1)
    count = np.bincount(inverse, minlength=len(unique_cells)).astype(np.float64)
    weight_sum = np.bincount(inverse, weights=combined, minlength=len(unique_cells))
    weight_sum = np.maximum(weight_sum, 1e-8)
    means = np.zeros((len(unique_cells), 3), dtype=np.float64)
    second = np.zeros((len(unique_cells), 3), dtype=np.float64)
    for axis in range(3):
        values = points[:, axis]
        means[:, axis] = (
            np.bincount(
                inverse,
                weights=values * combined,
                minlength=len(unique_cells),
            )
            / weight_sum
        )
        second[:, axis] = (
            np.bincount(
                inverse,
                weights=(values**2) * combined,
                minlength=len(unique_cells),
            )
            / weight_sum
        )
    spatial_var = np.mean(np.maximum(second - means**2, 0.0), axis=1)
    mean_conf = np.clip(
        np.bincount(
            inverse,
            weights=combined * confidences,
            minlength=len(unique_cells),
        )
        / weight_sum,
        0.0,
        1.0,
    )
    mean_static = np.clip(
        np.bincount(
            inverse,
            weights=confidences * static_weights,
            minlength=len(unique_cells),
        )
        / np.maximum(
            np.bincount(inverse, weights=confidences, minlength=len(unique_cells)),
            1e-8,
        ),
        0.0,
        1.0,
    )
    measurement_var = (float(sigma_min) + float(sigma_span) * (1.0 - mean_conf)) ** 2
    variance = np.maximum(spatial_var + measurement_var, float(sigma_min) ** 2).astype(
        np.float32
    )
    quality = (
        mean_conf
        * mean_static
        * np.clip(count / max(float(min_points_per_surfel), 1.0), 0.25, 1.0)
    ).astype(np.float32)
    features = latent.reshape(channels, -1)[:, unique_cells].T.astype(np.float32)
    return {
        "positions": means.astype(np.float32),
        "variance": variance,
        "quality": quality,
        "features": features,
        "visit_index": np.full(len(unique_cells), int(visit_index), dtype=np.int64),
        "voxel_ids": unique_cells.astype(np.int64),
    }


def build_segment_surfels(
    visit_recons: list[dict],
    visit_latents: list[np.ndarray],
    *,
    point_weights: Sequence[np.ndarray] | None = None,
    voxel_size: float = 0.5,
    sigma_min: float = 0.05,
    sigma_span: float = 0.5,
    min_points_per_surfel: float = 4.0,
) -> dict | None:
    """Build and voxel-index surfels for all reconstructed visits of a segment."""
    parts = []
    for visit_index, (item, latent) in enumerate(zip(visit_recons, visit_latents)):
        weight = None if point_weights is None else point_weights[visit_index]
        part = build_visit_surfels(
            item["reconstruction"],
            item["canonical_points"],
            latent,
            visit_index,
            point_weight=weight,
            sigma_min=sigma_min,
            sigma_span=sigma_span,
            min_points_per_surfel=min_points_per_surfel,
        )
        if len(part["positions"]) > 0:
            parts.append(part)
    if not parts:
        return None
    positions = np.concatenate([part["positions"] for part in parts], axis=0)
    variance = np.concatenate([part["variance"] for part in parts], axis=0)
    quality = np.concatenate([part["quality"] for part in parts], axis=0)
    features = np.concatenate([part["features"] for part in parts], axis=0)
    visit_index = np.concatenate([part["visit_index"] for part in parts], axis=0)
    keys = np.floor(positions / max(float(voxel_size), 1e-4)).astype(np.int64)
    _, voxel_ids = np.unique(keys, axis=0, return_inverse=True)
    return {
        "positions": positions.astype(np.float32),
        "variance": variance.astype(np.float32),
        "quality": quality.astype(np.float32),
        "features": features.astype(np.float32),
        "visit_index": visit_index.astype(np.int64),
        "voxel_ids": np.asarray(voxel_ids, dtype=np.int64).reshape(-1),
    }


def _weighted_group_mean(
    groups: np.ndarray, weights: np.ndarray, values: np.ndarray, n_groups: int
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


def fuse_surfels_for_prototype(
    surfels: dict,
    selected_visit_indices: list[int],
    appearance_weights: Sequence[float] | np.ndarray,
    prototype_camera_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    canonical_frame: np.ndarray,
    image_size: tuple[int, int],
    latent_shape: tuple[int, int, int],
    *,
    intrinsics: np.ndarray | None = None,
    robust_sigma: float = 0.5,
    depth_tolerance: float = 0.75,
    depth_sigma: float = 0.5,
    min_quality_weight: float = 0.05,
    n_visits: int | None = None,
) -> dict | None:
    """Fuse surfels across selected visits and render them to prototype latent view."""
    if surfels is None:
        return None
    selected = np.asarray(selected_visit_indices, dtype=np.int64)
    mask = np.isin(surfels["visit_index"], selected)
    if not np.any(mask):
        return None
    index = np.flatnonzero(mask)
    positions = surfels["positions"][index].astype(np.float64)
    variance = np.maximum(surfels["variance"][index].astype(np.float64), 0.02**2)
    quality = np.clip(surfels["quality"][index].astype(np.float64), 1e-3, 1.0)
    features = surfels["features"][index].astype(np.float64)
    visit_index = surfels["visit_index"][index]
    voxel_ids = surfels["voxel_ids"][index]
    appearance = np.asarray(appearance_weights, dtype=np.float64)
    if appearance.size <= int(selected.max()):
        appearance = np.ones(int(selected.max()) + 1, dtype=np.float64)
    base_weights = quality * appearance[visit_index] / (variance + 0.05**2)
    unique_groups, group_ids = np.unique(voxel_ids, return_inverse=True)
    group_ids = group_ids.reshape(-1)
    n_groups = len(unique_groups)
    weights = base_weights.copy()
    fused_positions = np.zeros((n_groups, 3), dtype=np.float64)
    fused_variance = np.zeros((n_groups,), dtype=np.float64)
    for _ in range(2):
        fused_positions = _weighted_group_mean(group_ids, weights, positions, n_groups)
        fused_variance = _weighted_group_mean(group_ids, weights, variance, n_groups)
        delta = positions - fused_positions[group_ids]
        distance2 = np.sum(delta**2, axis=1) / (
            fused_variance[group_ids] + float(robust_sigma) ** 2
        )
        robust = np.clip(np.exp(-0.5 * distance2), float(min_quality_weight), 1.0)
        weights = base_weights * robust
    fused_positions = _weighted_group_mean(group_ids, weights, positions, n_groups)
    fused_variance = _weighted_group_mean(group_ids, weights, variance, n_groups)
    fused_features = _weighted_group_mean(group_ids, weights, features, n_groups)
    visit_count = n_visits or (int(visit_index.max()) + 1)
    pair_keys = np.unique(group_ids * max(visit_count, 1) + visit_index)
    support = np.bincount(pair_keys // max(visit_count, 1), minlength=n_groups).astype(
        np.int64
    )
    quality_weights = weights * quality
    fused_quality = np.clip(
        np.bincount(group_ids, weights=quality_weights, minlength=n_groups)
        / np.maximum(np.bincount(group_ids, weights=weights, minlength=n_groups), 1e-8)
        * np.clip(support / 2.0, 0.5, 1.0),
        0.0,
        1.0,
    )
    valid_groups = fused_quality > 0.0
    fused_positions = fused_positions[valid_groups]
    fused_features = fused_features[valid_groups]
    fused_quality = fused_quality[valid_groups]
    support = support[valid_groups]

    fused_positions_map = local_to_map(
        fused_positions, np.asarray(canonical_frame, dtype=np.float64)
    )
    latent_frames, latent_h, latent_w = (int(v) for v in latent_shape)
    channels = int(fused_features.shape[1])
    image_h, image_w = int(image_size[0]), int(image_size[1])
    intrinsic = (
        camera_intrinsics(image_w, image_h)
        if intrinsics is None
        else np.asarray(intrinsics, dtype=np.float64)
    )
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    rendered = np.zeros((channels, latent_frames, latent_h, latent_w), dtype=np.float32)
    confidence = np.zeros((latent_frames, latent_h, latent_w), dtype=np.float32)
    feature_variance = np.ones((latent_frames, latent_h, latent_w), dtype=np.float32)
    cells_per_frame = latent_h * latent_w
    for slot in range(min(latent_frames, len(prototype_camera_frames))):
        first_pose, center, rotation = prototype_camera_frames[slot]
        local = map_to_local(fused_positions_map, first_pose)
        camera_points = (local - center[None, :]) @ rotation
        depth = camera_points[:, 2]
        front = depth > 0.1
        if not np.any(front):
            continue
        front_indices = np.flatnonzero(front)
        cam = camera_points[front]
        depth_front = depth[front]
        u = fx * cam[:, 0] / depth_front + cx
        v = fy * cam[:, 1] / depth_front + cy
        inside = (u >= 0.0) & (u < image_w) & (v >= 0.0) & (v < image_h)
        if not np.any(inside):
            continue
        chosen = front_indices[inside]
        ui = np.clip(u[inside].astype(np.int64), 0, image_w - 1)
        vi = np.clip(v[inside].astype(np.int64), 0, image_h - 1)
        cell_y = np.minimum(vi * latent_h // image_h, latent_h - 1)
        cell_x = np.minimum(ui * latent_w // image_w, latent_w - 1)
        cell_ids = cell_y * latent_w + cell_x
        depth_inside = depth_front[inside]
        min_depth = np.full(cells_per_frame, np.inf, dtype=np.float64)
        np.minimum.at(min_depth, cell_ids, depth_inside)
        depth_offset = depth_inside - min_depth[cell_ids]
        near = depth_offset <= float(depth_tolerance)
        if not np.any(near):
            continue
        selected_cells = cell_ids[near]
        selected_depth = depth_inside[near]
        current_min = min_depth[selected_cells]
        weights = (
            fused_quality[chosen[near]]
            * np.exp(
                -0.5
                * ((selected_depth - current_min) / max(float(depth_sigma), 1e-4)) ** 2
            )
        ).astype(np.float64)
        weight_sum = np.bincount(
            selected_cells, weights=weights, minlength=cells_per_frame
        )
        feature_block = fused_features[chosen[near]]
        flat_rendered = rendered[:, slot].reshape(channels, cells_per_frame)
        flat_second = np.zeros((channels, cells_per_frame), dtype=np.float64)
        for channel in range(channels):
            weighted = feature_block[:, channel] * weights
            flat_rendered[channel] += np.bincount(
                selected_cells,
                weights=weighted,
                minlength=cells_per_frame,
            )
            flat_second[channel] += np.bincount(
                selected_cells,
                weights=weighted * feature_block[:, channel],
                minlength=cells_per_frame,
            )
        covered = weight_sum > 1e-8
        if np.any(covered):
            flat_rendered[:, covered] /= weight_sum[covered][None, :]
            second_moment = flat_second[:, covered] / weight_sum[covered][None, :]
            channel_variance = np.maximum(
                second_moment - flat_rendered[:, covered].astype(np.float64) ** 2,
                0.0,
            )
            feature_variance[slot].reshape(-1)[covered] = np.clip(
                channel_variance.mean(axis=0), 0.0, 16.0
            ).astype(np.float32)
            confidence[slot] = np.clip(weight_sum.reshape(latent_h, latent_w), 0.0, 1.0)
    coverage = float((confidence > 0.05).mean())
    covered_cells = confidence > 0.05
    mean_feature_variance = (
        float(feature_variance[covered_cells].mean())
        if np.any(covered_cells)
        else float(feature_variance.mean())
    )
    stats = {
        "selected_surfels": int(len(index)),
        "fused_surfels": int(len(fused_positions)),
        "mean_support": round(float(support.mean()) if len(support) else 0.0, 4),
        "latent_coverage": round(coverage, 4),
        "mean_confidence": round(float(confidence.mean()), 4),
        "mean_feature_variance": round(mean_feature_variance, 4),
    }
    return {
        "latent": rendered,
        "confidence": confidence,
        "variance": feature_variance,
        "stats": stats,
    }
