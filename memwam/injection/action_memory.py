"""Action-side memory prior from retrieved route geometry.

The hierarchical memory bank stores a fused canonical geometry per route
segment (progress, x_right, z_forward, yaw, speed). A causal retrieval result
gives the current progress and ego pose; this module converts the retrieved
geometry into an eight-step future trajectory prior in the current ego frame
and into the normalized action space used by SimWAM's action expert.

The prior can be injected as a rectified-flow latent initialization:
``x_{sigma0} = beta * prior_norm + (1 - beta) * noise`` with
``sigma0 = 1 - beta``, matching the uncertainty-aware initialization on the
video side.
"""

from __future__ import annotations

import json
import math
import os
from typing import Iterable, Optional

import numpy as np

from memwam.memory.segments import ego_speed, global_to_local, wrap_angle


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
    forward so that a 4-second action horizon can extend past the 24 m memory
    segment.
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


def memory_action_prior(
    entry: dict,
    result: dict,
    horizon: int = 8,
    frame_dt: float = 0.5,
    speed_mode: str = "scaled",
) -> Optional[np.ndarray]:
    """Return ``[horizon, 3]`` physical poses in ego frame ``[x forward, y left, yaw]``."""
    geometry = result["geometry"]
    frame = result["canonical_frame"]
    pose = entry["pose"][:3]
    ego_values = [float(value) for value in entry.get("ego", [])]
    speed = max(ego_speed(entry), 0.1)
    if len(ego_values) >= 4:
        vx, vy, ax, ay = ego_values[:4]
        accel_long = (vx * ax + vy * ay) / max(speed, 0.1)
    else:
        accel_long = 0.0
    accel_long = float(np.clip(accel_long, -4.0, 3.0))
    speed_ratio = float(
        np.clip(float(result.get("confidence", {}).get("speed_ratio", 1.0)), 0.5, 2.0)
    )
    progress = float(result["current_progress"])
    start = point_on_geometry(geometry, progress)
    if start is None:
        return None
    x0, z0, yaw0, _ = start
    canonical_yaw = float(frame[2])
    query_yaw = float(pose[2])
    heading_offset = wrap_angle(query_yaw - (canonical_yaw + yaw0))
    poses = []
    for step_index in range(int(horizon)):
        info = point_on_geometry(geometry, progress)
        if info is None:
            return None
        _, _, _, local_speed = info
        t = float(frame_dt) * (step_index + 1)
        if speed_mode == "query":
            advance = speed
        elif speed_mode == "memory":
            advance = max(local_speed, 0.1)
        elif speed_mode == "hybrid":
            query_speed = max(speed + accel_long * t, 0.3)
            memory_speed = max(local_speed * speed_ratio, 0.3)
            advance = 0.6 * query_speed + 0.4 * memory_speed
        else:
            advance = max(local_speed * speed_ratio, 0.1)
        progress += advance * float(frame_dt)
        info = point_on_geometry(geometry, progress)
        if info is None:
            return None
        x_local, z_local, yaw_local, _ = info
        dxr = x_local - x0
        dzf = z_local - z0
        world_x = dxr * math.sin(canonical_yaw) + dzf * math.cos(canonical_yaw)
        world_y = -dxr * math.cos(canonical_yaw) + dzf * math.sin(canonical_yaw)
        forward = world_x * math.cos(query_yaw) + world_y * math.sin(query_yaw)
        left = -world_x * math.sin(query_yaw) + world_y * math.cos(query_yaw)
        yaw_rel = wrap_angle(yaw_local - yaw0 - heading_offset)
        poses.append([forward, left, yaw_rel])
    return np.asarray(poses, dtype=np.float32)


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


def memory_action_prior_uncertainty(
    entry: dict,
    result: dict,
    horizon: int = 8,
    frame_dt: float = 0.5,
    speed_mode: str = "uncertainty",
    uncertainty_tau: float = 1.5,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict]:
    """Return an uncertainty-aware action prior and per-step confidence.

    The current ego speed/acceleration estimate is fused with the retrieved
    memory speed distribution using inverse-variance weights; the per-step
    lateral/heading/speed uncertainty from the cross-visit geometry is then
    converted into a confidence weight in ``(0, 1]``.
    """
    return _memory_action_prior_uncertainty_geometry(
        entry,
        result["geometry"],
        result["canonical_frame"],
        float(result["current_progress"]),
        result.get("confidence", {}),
        horizon=horizon,
        frame_dt=frame_dt,
        speed_mode=speed_mode,
        uncertainty_tau=uncertainty_tau,
    )


def _memory_action_prior_uncertainty_geometry(
    entry: dict,
    geometry: dict,
    canonical_frame,
    progress: float,
    confidence: dict,
    horizon: int = 8,
    frame_dt: float = 0.5,
    speed_mode: str = "uncertainty",
    uncertainty_tau: float = 1.5,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict]:
    frame = canonical_frame
    pose = entry["pose"][:3]
    ego_values = [float(value) for value in entry.get("ego", [])]
    speed = max(ego_speed(entry), 0.1)
    if len(ego_values) >= 4:
        vx, vy, ax, ay = ego_values[:4]
        accel_long = (vx * ax + vy * ay) / max(speed, 0.1)
    else:
        accel_long = 0.0
    accel_long = float(np.clip(accel_long, -4.0, 3.0))
    speed_ratio = float(np.clip(float(confidence.get("speed_ratio", 1.0)), 0.5, 2.0))
    start = point_on_geometry(geometry, progress)
    if start is None:
        return None, None, {}
    x0, z0, yaw0, _ = start
    canonical_yaw = float(frame[2])
    query_yaw = float(pose[2])
    heading_offset = wrap_angle(query_yaw - (canonical_yaw + yaw0))
    poses = []
    weights = []
    speed_variances = []
    for step_index in range(int(horizon)):
        t = float(frame_dt) * (step_index + 1)
        query_speed = max(speed + accel_long * t, 0.3)
        memory_speed = _interp_geometry(geometry, progress, "speed_median", query_speed)
        low_speed = _interp_geometry(geometry, progress, "speed_q10", memory_speed)
        high_speed = _interp_geometry(geometry, progress, "speed_q90", memory_speed)
        sigma_memory = max((high_speed - low_speed) / (2.0 * 1.2816), 0.25)
        sigma_query = max(0.5 + 0.4 * t, 0.5)
        weight_query = 1.0 / (sigma_query * sigma_query)
        weight_memory = 1.0 / (sigma_memory * sigma_memory)
        fused_speed = (
            weight_query * query_speed
            + weight_memory * max(memory_speed * speed_ratio, 0.1)
        ) / (weight_query + weight_memory)
        speed_variance = 1.0 / (weight_query + weight_memory)
        speed_variances.append(speed_variance)
        progress += max(fused_speed, 0.1) * float(frame_dt)
        info = point_on_geometry(geometry, progress)
        if info is None:
            return None, None, {}
        x_local, z_local, yaw_local, _ = info
        dxr = x_local - x0
        dzf = z_local - z0
        world_x = dxr * math.sin(canonical_yaw) + dzf * math.cos(canonical_yaw)
        world_y = -dxr * math.cos(canonical_yaw) + dzf * math.sin(canonical_yaw)
        forward = world_x * math.cos(query_yaw) + world_y * math.sin(query_yaw)
        left = -world_x * math.sin(query_yaw) + world_y * math.cos(query_yaw)
        yaw_rel = wrap_angle(yaw_local - yaw0 - heading_offset)
        poses.append([forward, left, yaw_rel])

        sigma_x = _interp_geometry(geometry, progress, "x_std", 0.25)
        sigma_z = _interp_geometry(geometry, progress, "z_std", 0.25)
        sigma_yaw = _interp_geometry(geometry, progress, "yaw_std", 0.05)
        distance = t * fused_speed
        variance = (
            sigma_x * sigma_x
            + sigma_z * sigma_z
            + (sigma_yaw * distance) ** 2
            + speed_variance * t * t
        )
        confidence_weight = math.exp(
            -0.5 * variance / max(float(uncertainty_tau) ** 2, 1e-6)
        )
        consistency = _interp_geometry(geometry, progress, "consistency", 1.0)
        confidence_weight *= 0.5 + 0.5 * float(np.clip(consistency, 0.0, 1.0))
        weights.append(float(np.clip(confidence_weight, 0.1, 1.0)))
    diagnostics = {
        "mean_speed": float(
            np.mean([math.hypot(p[0], p[1]) for p in poses])
            / max(float(frame_dt) * int(horizon), 1e-6)
        ),
        "mean_step_weight": float(np.mean(weights)),
        "mean_speed_variance": float(np.mean(speed_variances)),
    }
    return (
        np.asarray(poses, dtype=np.float32),
        np.asarray(weights, dtype=np.float32),
        diagnostics,
    )


def memory_action_prior_modes(
    entry: dict,
    result: dict,
    horizon: int = 8,
    frame_dt: float = 0.5,
    speed_mode: str = "uncertainty",
    uncertainty_tau: float = 1.5,
) -> list[dict]:
    """Build weighted multi-modal action priors from retrieved routes and modes."""
    candidates = result.get("segment_candidates") or []
    if not candidates:
        candidates = [
            {
                "segment_key": result.get("segment_key"),
                "score": float(
                    result.get("confidence", {}).get("retrieval_score", 1.0)
                ),
                "geometry": result.get("geometry", {}),
                "canonical_frame": result.get("canonical_frame"),
                "current_progress": float(result.get("current_progress", 0.0)),
                "trajectory_modes": result.get("trajectory_modes", []),
                "confidence": result.get("confidence", {}),
            }
        ]
    score_values = [max(float(item.get("score", 0.0)), 0.0) for item in candidates]
    score_total = float(np.sum(score_values)) if score_values else 1.0
    priors = []
    for candidate_index, candidate in enumerate(candidates):
        geometry = candidate.get("geometry") or {}
        if not geometry.get("progress"):
            continue
        confidence = dict(result.get("confidence", {}))
        confidence["speed_ratio"] = candidate.get(
            "speed_ratio", confidence.get("speed_ratio", 1.0)
        )
        canonical_frame = candidate.get("canonical_frame") or result.get(
            "canonical_frame"
        )
        progress = float(
            candidate.get("current_progress", result.get("current_progress", 0.0))
        )
        score_weight = (
            max(float(candidate.get("score", 0.0)), 1e-6) / max(score_total, 1e-6)
            if score_values
            else 1.0
        )
        modes = candidate.get("trajectory_modes") or []
        if not modes:
            modes = [
                {
                    "weight": 1.0,
                    "n_visits": int(
                        candidate.get("visit_count", result.get("visit_count", 0))
                    ),
                    "mean_consistency": geometry.get("mean_consistency"),
                }
            ]
        mode_weights = np.asarray(
            [max(float(mode.get("weight", 0.0)), 0.0) for mode in modes],
            dtype=np.float64,
        )
        mode_total = float(mode_weights.sum())
        if mode_total <= 1e-12:
            mode_weights = np.ones(len(modes), dtype=np.float64)
            mode_total = float(mode_weights.sum())
        for mode_index, (mode, mode_weight) in enumerate(zip(modes, mode_weights)):
            merged = dict(geometry)
            for key in (
                "progress",
                "x_mean",
                "z_mean",
                "yaw_mean",
                "speed_median",
                "speed_q10",
                "speed_q90",
                "curvature_mean",
                "confidence",
                "consistency",
            ):
                if mode.get(key) is not None:
                    merged[key] = mode[key]
            if mode.get("mean_consistency") is not None:
                merged["mean_consistency"] = mode["mean_consistency"]
            poses, weights, diagnostics = _memory_action_prior_uncertainty_geometry(
                entry,
                merged,
                canonical_frame,
                progress,
                confidence,
                horizon=horizon,
                frame_dt=frame_dt,
                speed_mode=speed_mode,
                uncertainty_tau=uncertainty_tau,
            )
            if poses is None or weights is None:
                continue
            priors.append(
                {
                    "poses": poses,
                    "weights": weights,
                    "weight": float(
                        score_weight * float(mode_weight) / max(mode_total, 1e-12)
                    ),
                    "segment_key": candidate.get("segment_key"),
                    "candidate_index": int(candidate_index),
                    "mode_index": int(mode_index),
                    "n_visits": int(mode.get("n_visits", 0)),
                    "diagnostics": diagnostics,
                }
            )
    if not priors:
        poses, weights, diagnostics = memory_action_prior_uncertainty(
            entry,
            result,
            horizon=horizon,
            frame_dt=frame_dt,
            speed_mode=speed_mode,
            uncertainty_tau=uncertainty_tau,
        )
        if poses is None or weights is None:
            return []
        priors.append(
            {
                "poses": poses,
                "weights": weights,
                "weight": 1.0,
                "segment_key": result.get("segment_key"),
                "candidate_index": 0,
                "mode_index": 0,
                "n_visits": int(result.get("visit_count", 0)),
                "diagnostics": diagnostics,
            }
        )
    priors.sort(key=lambda item: -float(item["weight"]))
    return priors


def average_action_priors(
    priors: list[dict],
    horizon: int = 8,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict]:
    """Weighted average of multi-modal priors and blended step weights."""
    if not priors:
        return None, None, {}
    total = sum(max(float(item["weight"]), 1e-8) for item in priors)
    poses = np.zeros((int(horizon), 3), dtype=np.float64)
    weights = np.zeros(int(horizon), dtype=np.float64)
    diagnostics = {"n_modes": len(priors), "mode_weight_top1": 0.0}
    for index, item in enumerate(priors):
        weight = max(float(item["weight"]), 1e-8) / max(total, 1e-8)
        poses += weight * np.asarray(item["poses"], dtype=np.float64)
        weights += weight * np.asarray(item["weights"], dtype=np.float64)
        if index == 0:
            diagnostics["mode_weight_top1"] = float(weight)
    diagnostics["mean_step_weight"] = float(np.mean(weights))
    diagnostics["mean_speed"] = float(np.mean(np.hypot(poses[:, 0], poses[:, 1])))
    return poses.astype(np.float32), weights.astype(np.float32), diagnostics


BEHAVIOR_FEATURE_DIM = 20


def behavior_feature_vector(
    result: dict,
    entry: dict,
    horizon: int = 8,
    frame_dt: float = 0.5,
) -> np.ndarray:
    """Fixed-size summary of retrieved route modes and multi-segment agreement."""
    geometry = result.get("geometry", {})
    confidence = result.get("confidence", {})
    modes = result.get("trajectory_modes") or []
    candidates = result.get("segment_candidates") or []
    if not modes and geometry.get("progress"):
        modes = [
            {
                "weight": 1.0,
                "progress": geometry.get("progress", []),
                "x_mean": geometry.get("x_mean", []),
                "yaw_mean": geometry.get("yaw_mean", []),
                "speed_median": geometry.get("speed_median", []),
                "speed_q10": geometry.get("speed_q10", []),
                "speed_q90": geometry.get("speed_q90", []),
                "mean_consistency": geometry.get("mean_consistency", 1.0),
            }
        ]
    weights = np.asarray(
        [max(float(mode.get("weight", 0.0)), 0.0) for mode in modes],
        dtype=np.float64,
    )
    weight_sum = float(weights.sum())
    if weight_sum <= 1e-12:
        weights = np.ones(len(modes), dtype=np.float64)
        weight_sum = float(len(modes))
    if weight_sum > 0:
        weights = weights / weight_sum
    top_weights = [0.0, 0.0, 0.0]
    for index, value in enumerate(np.sort(weights)[::-1][:3]):
        top_weights[index] = float(value)
    entropy = 0.0
    if len(weights) > 0:
        entropy = float(
            -np.sum(weights * np.log(np.clip(weights, 1e-8, 1.0)))
            / max(np.log(max(len(weights), 2)), 1e-6)
        )

    def mode_stat(key: str, reducer: str, scale: float) -> float:
        values = []
        for mode in modes:
            array = _as_float_array(mode.get(key, []))
            finite = array[np.isfinite(array)]
            if finite.size == 0:
                continue
            if reducer == "end":
                values.append(float(finite[-1]))
            elif reducer == "min":
                values.append(float(finite.min()))
            elif reducer == "max":
                values.append(float(finite.max()))
            else:
                values.append(float(finite.mean()))
        if not values:
            return 0.0
        values_array = np.asarray(values, dtype=np.float64)
        if reducer in ("min", "max") and len(values_array) > 1:
            return float((values_array.max() - values_array.min()) / scale)
        return float(
            np.sum(weights[: len(values_array)] * np.abs(values_array))
            / max(float(weights[: len(values_array)].sum()), 1e-6)
            / scale
        )

    mean_speeds = []
    for mode in modes:
        array = _as_float_array(mode.get("speed_median", []))
        finite = array[np.isfinite(array)]
        if finite.size:
            mean_speeds.append(float(finite.mean()))
    speed_spread = (
        float(max(mean_speeds) - min(mean_speeds)) / 5.0
        if len(mean_speeds) > 1
        else 0.0
    )
    weighted_speed = (
        float(np.average(mean_speeds, weights=weights[: len(mean_speeds)]))
        if mean_speeds
        else 6.0
    )
    query_speed = max(ego_speed(entry), 0.1)
    speed_q10 = _as_float_array(geometry.get("speed_q10", []))
    speed_q90 = _as_float_array(geometry.get("speed_q90", []))
    valid_span = np.isfinite(speed_q10) & np.isfinite(speed_q90)
    speed_span = (
        float(np.mean(speed_q90[valid_span] - speed_q10[valid_span])) / 5.0
        if np.any(valid_span)
        else 0.0
    )
    curvature = _as_float_array(geometry.get("curvature_mean", []))
    finite_curvature = curvature[np.isfinite(curvature)]
    curvature_abs = (
        float(np.abs(finite_curvature).max()) * 10.0 if finite_curvature.size else 0.0
    )
    consistency_values = [
        float(mode.get("mean_consistency"))
        for mode in modes
        if mode.get("mean_consistency") is not None
    ]
    consistency_mean = float(np.mean(consistency_values)) if consistency_values else 0.0
    score_gap = 0.0
    if len(candidates) >= 2:
        scores = sorted(
            [float(item.get("score", 0.0)) for item in candidates], reverse=True
        )
        score_gap = float(scores[0] - scores[1])
    candidate_reliability = (
        float(np.mean([float(item.get("reliability", 0.0)) for item in candidates]))
        if candidates
        else float(confidence.get("segment_reliability", 0.0))
    )
    features = np.asarray(
        [
            len(modes) / 4.0,
            top_weights[0],
            top_weights[1],
            top_weights[2],
            entropy,
            min(mode_stat("x_mean", "end", 1.0), 4.0),
            mode_stat("x_mean", "max", 2.0),
            mode_stat("yaw_mean", "max", 0.3),
            speed_spread,
            consistency_mean,
            query_speed / 10.0,
            abs(query_speed - weighted_speed) / 5.0,
            curvature_abs,
            speed_span,
            len(candidates) / 4.0,
            score_gap,
            candidate_reliability,
            float(confidence.get("progress_confidence", 0.0)),
            float(confidence.get("retrieval_score", 0.0)),
            float(confidence.get("n_valid_visits", 0.0)) / 12.0,
        ],
        dtype=np.float32,
    )
    return np.clip(features, -4.0, 4.0)


def load_static_memory_quality(memory_root: str) -> dict[str, dict]:
    """Load per-prototype SSM static-memory quality from ``sidecar/segments.jsonl``."""
    path = os.path.join(memory_root, "sidecar", "segments.jsonl")
    quality: dict[str, dict] = {}
    if not os.path.isfile(path):
        return quality
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for prototype in row.get("prototypes", []):
                clip_path = str(prototype.get("clip_path", ""))
                static = prototype.get("static_memory") or {}
                if not clip_path:
                    continue
                quality[clip_path] = {
                    "mean_reliability": float(static.get("mean_reliability", 0.0)),
                    "latent_coverage": float(static.get("latent_coverage", 0.0)),
                    "static_fraction": float(prototype.get("static_fraction", 0.0)),
                    "signal_scale": float(prototype.get("signal_scale", 0.0)),
                    "applied": bool(static.get("applied", False)),
                    "fused_path": str(prototype.get("fused_path", "")),
                }
    return quality


def static_memory_quality(
    result: dict,
    sidecar_quality: dict[str, dict],
) -> tuple[float, dict]:
    """Return the video-side static memory quality for a retrieval result."""
    prototypes = result.get("prototypes", [])
    prototype = prototypes[0] if prototypes else {}
    clip_path = str(prototype.get("clip_path", ""))
    stats = sidecar_quality.get(clip_path)
    if stats and stats.get("applied", False):
        reliability = float(np.clip(stats.get("mean_reliability", 0.0), 0.0, 1.0))
        coverage = float(np.clip(stats.get("latent_coverage", 0.0), 0.0, 1.0))
        return reliability * coverage, stats
    reliability = float(np.clip(prototype.get("reliability", 1.0), 0.0, 1.0))
    valid_mask = prototype.get("valid_mask") or []
    coverage = float(np.mean(valid_mask)) if valid_mask else 1.0
    return reliability * float(np.clip(coverage, 0.0, 1.0)), {
        "mean_reliability": reliability,
        "latent_coverage": coverage,
        "static_fraction": coverage,
        "applied": False,
    }


def scene_injection_gate(
    result: dict,
    sidecar_quality: dict[str, dict],
    *,
    static_reference: float = 0.5,
    beta_floor: float = 0.6,
) -> tuple[float, dict]:
    """Combine SSM static reliability, geometry consistency and retrieval confidence."""
    quality_vis, stats = static_memory_quality(result, sidecar_quality)
    geometry = result.get("geometry", {})
    consistency = float(geometry.get("mean_consistency", 1.0))
    consistency = float(np.clip(consistency, 0.0, 1.0))
    confidence = result.get("confidence", {})
    retrieval_score = float(np.clip(confidence.get("retrieval_score", 0.0), 0.0, 1.0))
    progress_confidence = float(
        np.clip(confidence.get("progress_confidence", 0.0), 0.0, 1.0)
    )
    quality_vis = float(
        np.clip(quality_vis / max(float(static_reference), 1e-6), 0.0, 1.0)
    )
    quality_geom = 0.5 + 0.5 * consistency * (0.5 + 0.5 * progress_confidence)
    quality_retrieval = 0.5 + 0.5 * math.sqrt(retrieval_score)
    quality = float(np.clip(quality_vis * quality_geom * quality_retrieval, 0.0, 1.0))
    gate = float(beta_floor) + (1.0 - float(beta_floor)) * quality
    return gate, {
        "quality_vis": quality_vis,
        "quality_geom": quality_geom,
        "quality_retrieval": quality_retrieval,
        "quality": quality,
        "static_mean_reliability": float(stats.get("mean_reliability", 0.0)),
        "static_coverage": float(stats.get("latent_coverage", 0.0)),
    }


def normalize_action_poses(poses: np.ndarray) -> np.ndarray:
    """Apply the official SimWAM NAVSIM ``norm_odo`` bounds."""
    array = np.asarray(poses, dtype=np.float32)
    x = 2.0 * (array[..., 0:1] + 1.57) / 66.74 - 1.0
    y = 2.0 * (array[..., 1:2] + 19.68) / 42.0 - 1.0
    heading = 2.0 * (array[..., 2:3] + 1.67) / 3.53 - 1.0
    return np.concatenate([x, y, heading], axis=-1).astype(np.float32)


def denormalize_action_poses(poses: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_action_poses`."""
    array = np.asarray(poses, dtype=np.float32)
    x = (array[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
    y = (array[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
    heading = (array[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
    return np.concatenate([x, y, heading], axis=-1).astype(np.float32)


def _action_schedule(model, start_sigma: float, steps: int, device, dtype):
    import torch

    scheduler = model.infer_action_scheduler
    shift = float(scheduler.shift)
    sigma0 = torch.full((1,), float(start_sigma), device=device, dtype=torch.float32)
    sigma0 = sigma0.clamp(1e-3, 1.0)
    u0 = sigma0 / (shift - (shift - 1.0) * sigma0)
    grid = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    u = u0[:, None] * (1.0 - grid[None, :])
    sigma = shift * u / (1.0 + (shift - 1.0) * u)
    timesteps = sigma[:, :-1] * float(scheduler.num_train_timesteps)
    deltas = sigma[:, 1:] - sigma[:, :-1]
    return (
        sigma[:, :-1].transpose(0, 1).to(dtype),
        timesteps.transpose(0, 1).to(dtype),
        deltas.transpose(0, 1).to(dtype),
        sigma[:, 1:].transpose(0, 1).to(dtype),
    )


def infer_action_with_memory(
    model,
    *,
    input_image,
    context,
    context_mask,
    proprio,
    action_horizon: int,
    prior_norm,
    beta: float,
    num_inference_steps: int = 20,
    seed: int = 0,
    rand_device: str = "cpu",
    tiled: bool = False,
    guidance_weight: float = 0.0,
    guidance_stop_sigma: float = 0.0,
    prior_weights=None,
):
    """SimWAM action-only inference with a memory-initialized action latent.

    Mirrors ``SimWAMModel.infer_action`` for batch size one and starts the
    action rectified-flow trajectory at ``sigma0 = 1 - beta`` from
    ``beta * prior_norm + (1 - beta) * noise``. ``beta = 0`` reproduces the
    official base action inference exactly.
    """
    import torch

    model.eval()
    if input_image.ndim == 3:
        input_image = input_image.unsqueeze(0)
    _, _, height, width = input_image.shape
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(
            f"input image size must be divisible by 16, got {height}x{width}"
        )
    if proprio is not None:
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        proprio = proprio.to(device=model.device, dtype=model.torch_dtype)

    noise = torch.randn(
        (1, action_horizon, model.action_expert.action_dim),
        generator=torch.Generator(device=rand_device).manual_seed(int(seed)),
        device=rand_device,
        dtype=torch.float32,
    )
    latents_action = noise.to(device=model.device, dtype=model.torch_dtype)
    beta = float(beta)
    if beta > 0.0 and prior_norm is not None:
        prior_tensor = torch.as_tensor(
            prior_norm, device=model.device, dtype=torch.float32
        ).reshape(1, action_horizon, model.action_expert.action_dim)
        latents_action = (
            beta * prior_tensor + (1.0 - beta) * latents_action.float()
        ).to(dtype=model.torch_dtype)

    input_image = input_image.to(device=model.device, dtype=model.torch_dtype)
    first_frame_latents = model._encode_input_image_latents_tensor(
        input_image=input_image, tiled=bool(tiled)
    )
    fuse_flag = bool(
        getattr(model.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    if context is None or context_mask is None:
        raise ValueError("context and context_mask are required")
    if context.ndim == 2:
        context = context.unsqueeze(0)
    if context_mask.ndim == 1:
        context_mask = context_mask.unsqueeze(0)
    context = context.to(
        device=model.device, dtype=model.torch_dtype, non_blocking=True
    )
    context_mask = context_mask.to(
        device=model.device, dtype=torch.bool, non_blocking=True
    )
    if proprio is not None:
        context, context_mask = model._append_proprio_to_context(
            context=context, context_mask=context_mask, proprio=proprio
        )

    timestep_video = torch.zeros(
        (first_frame_latents.shape[0],),
        dtype=first_frame_latents.dtype,
        device=model.device,
    )
    video_pre = model.video_expert.pre_dit(
        x=first_frame_latents,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=int(action_horizon),
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_pre["tokens"].device,
    )
    video_kv_cache = model.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={
            "context": video_pre["context"],
            "mask": video_pre["context_mask"],
        },
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )
    start_sigma = 1.0 - beta
    _, timesteps, deltas, sigma_after = _action_schedule(
        model, start_sigma, num_inference_steps, model.device, model.torch_dtype
    )
    prior_tensor = None
    if prior_norm is not None:
        prior_tensor = torch.as_tensor(
            prior_norm, device=model.device, dtype=torch.float32
        ).reshape(1, action_horizon, model.action_expert.action_dim)
    weight_tensor = None
    if prior_weights is not None:
        weight_tensor = torch.as_tensor(
            prior_weights, device=model.device, dtype=torch.float32
        ).reshape(1, action_horizon, 1)
    for step_index in range(timesteps.shape[0]):
        timestep_action = timesteps[step_index].to(
            dtype=latents_action.dtype, device=model.device
        )
        pred_action = model._predict_action_noise_with_cache(
            latents_action=latents_action,
            timestep_action=timestep_action,
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        if model.action_prediction_type == "sample":
            pred_action = model._action_x_to_v(
                pred_action, latents_action, timestep_action
            )
        latents_action = model.infer_action_scheduler.step(
            pred_action, deltas[step_index], latents_action
        )
        if guidance_weight > 0.0 and prior_tensor is not None:
            sigma_next = float(sigma_after[step_index].float().mean().item())
            if sigma_next > float(guidance_stop_sigma):
                target = (
                    1.0 - sigma_next
                ) * prior_tensor + sigma_next * noise.float().to(model.device)
                difference = target - latents_action.float()
                if weight_tensor is not None:
                    difference = difference * weight_tensor
                latents_action = (
                    latents_action.float() + float(guidance_weight) * difference
                ).to(dtype=model.torch_dtype)
    action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
    return {"action": action_out}
