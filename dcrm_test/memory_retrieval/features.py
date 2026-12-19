"""Feature extraction for learned route-memory quality filtering."""

from __future__ import annotations

import math

import numpy as np

FEATURE_NAMES = [
    "retrieval_score",
    "geometry_score",
    "segment_reliability",
    "progress_confidence",
    "dpos",
    "dyaw",
    "speed_ratio",
    "command_match",
    "n_segment_candidates",
    "n_index_candidates",
    "used_chain",
    "chain_length",
    "visit_count",
    "n_valid_visits",
    "horizon_m",
    "corridor_half_width",
    "corridor_speed_mean",
    "corridor_speed_min",
    "corridor_speed_max",
    "corridor_speed_span",
    "corridor_curvature_mean",
    "corridor_curvature_max",
    "corridor_consistency_mean",
    "query_speed",
    "query_accel",
    "local_speed_median",
    "local_speed_span",
    "local_curvature",
    "local_x_std",
    "local_confidence",
    "local_consistency",
    "remaining_m",
    "nearest_distance",
    "nearest_heading_diff",
    "nearest_speed_ratio",
    "nearest_is_matched",
    "log_dpos",
    "log_dyaw",
    "log_nearest_distance",
]


def _value(container: dict, key: str, default: float = 0.0) -> float:
    value = container.get(key, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value):
        return float(default)
    return value


def _geometry_at_progress(geometry: dict, progress: float, keys: tuple[str, ...]) -> dict:
    grid = np.asarray(geometry.get("progress", []), dtype=np.float64)
    values = {}
    for key in keys:
        array = np.asarray(geometry.get(key, []), dtype=np.float64)
        if grid.size == 0 or array.size == 0 or array.size != grid.size:
            values[key] = 0.0
            continue
        valid = np.isfinite(grid) & np.isfinite(array)
        if not valid.any():
            values[key] = 0.0
            continue
        index = int(np.argmin(np.abs(grid[valid] - float(progress))))
        values[key] = float(array[valid][index])
    return values


def extract_features(query: dict, result: dict, index) -> np.ndarray:
    """Return the fixed-length feature vector for one retrieval result."""
    confidence = result.get("confidence", {}) or {}
    semantics = result.get("semantics", {}) or {}
    geometry = result.get("geometry", {}) or {}
    motion = result.get("motion", {}) or {}
    pose = np.asarray(query.get("pose", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
    ego = np.asarray(query.get("ego", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    query_speed = float(np.hypot(ego[0], ego[1])) if ego.size >= 2 else 0.0
    query_accel = float(abs(ego[2])) if ego.size >= 3 else 0.0
    progress_now = float(result.get("current_progress", 0.0))
    local = _geometry_at_progress(
        geometry,
        progress_now,
        (
            "speed_median",
            "speed_q10",
            "speed_q90",
            "curvature_mean",
            "x_std",
            "confidence",
            "consistency",
            "progress",
        ),
    )
    remaining = max(float(local.get("progress", 0.0)), 0.0)
    grid = np.asarray(geometry.get("progress", []), dtype=np.float64)
    finite_grid = grid[np.isfinite(grid)]
    if finite_grid.size:
        remaining = max(float(finite_grid[-1]) - progress_now, 0.0)
    dpos = _value(confidence, "dpos", 99.0)
    dyaw = _value(confidence, "dyaw", 9.0)
    segment_key = result.get("segment_key")
    nearest_distance = 99.0
    nearest_heading_diff = 1.57
    nearest_speed_ratio = 0.0
    nearest_is_matched = 0.0
    nearby, heading_diff = index.nearby_segment_points(pose, 15.0, 1.57)
    if nearby.size:
        dx = index.point_xy[nearby, 0] - pose[0]
        dy = index.point_xy[nearby, 1] - pose[1]
        distances = np.hypot(dx, dy)
        order = int(np.argmin(distances))
        nearest_distance = float(distances[order])
        nearest_heading_diff = float(heading_diff[order])
        speed = float(index.point_speed[nearby[order]])
        nearest_speed_ratio = speed / max(query_speed, 0.1)
        matched_seg = int(index.point_segment[nearby[order]])
        nearest_is_matched = (
            1.0
            if segment_key is not None
            and matched_seg < len(index.segment_ids)
            and index.segment_ids[matched_seg] == segment_key
            else 0.0
        )
    local_speed = float(local.get("speed_median", motion.get("speed_median", 0.0)))
    local_speed_span = float(local.get("speed_q90", 0.0)) - float(
        local.get("speed_q10", 0.0)
    )
    values = [
        _value(confidence, "retrieval_score"),
        _value(confidence, "geometry_score"),
        _value(confidence, "segment_reliability"),
        _value(confidence, "progress_confidence"),
        dpos,
        dyaw,
        _value(confidence, "speed_ratio"),
        1.0 if confidence.get("command_match", False) else 0.0,
        _value(confidence, "n_segment_candidates"),
        _value(confidence, "n_index_candidates"),
        1.0 if result.get("used_chain", False) else 0.0,
        _value(confidence, "chain_length"),
        _value(result, "visit_count"),
        _value(confidence, "n_valid_visits"),
        _value(semantics, "horizon_m"),
        _value(semantics, "corridor_half_width"),
        _value(semantics, "speed_mean"),
        _value(semantics, "speed_min"),
        _value(semantics, "speed_max"),
        _value(semantics, "speed_span"),
        _value(semantics, "curvature_mean"),
        _value(semantics, "curvature_max"),
        _value(semantics, "consistency_mean"),
        query_speed,
        query_accel,
        local_speed,
        local_speed_span,
        _value(local, "curvature_mean"),
        _value(local, "x_std"),
        _value(local, "confidence"),
        _value(local, "consistency"),
        remaining,
        nearest_distance,
        nearest_heading_diff,
        nearest_speed_ratio,
        nearest_is_matched,
        math.log1p(max(dpos, 0.0)),
        math.log1p(max(dyaw, 0.0)),
        math.log1p(max(nearest_distance, 0.0)),
    ]
    return np.asarray(values, dtype=np.float32)
