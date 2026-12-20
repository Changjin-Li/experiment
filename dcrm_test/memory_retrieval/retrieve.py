"""Enhanced causal retrieval over a dense spatial route index.

Compared with the bucket-key retriever in :mod:`memwam.memory.retrieval`, this
module

* searches all route geometry points within a continuous radius/heading
  neighbourhood instead of only the query's grid cell and neighbouring keys;
* supports relaxing the discrete navigation command when no exact command
  segment is nearby, with a calibrated score penalty;
* optionally chains a successor route segment when the retrieved segment ends
  before the action horizon is covered;
* exposes a compact semantic summary (corridor width, speed envelope,
  curvature and consistency) for downstream planning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from memwam.memory.config import MemoryConfig
from memwam.memory.retrieval import _rank_prototypes, _score_segment
from memwam.memory.segments import (
    command_key,
    global_to_local,
    local_to_global,
    wrap_angle,
)


@dataclass(frozen=True)
class EnhancedRetrievalConfig:
    """Search, matching and route-chaining parameters."""

    radius: float = 20.0
    heading_tolerance: float = 0.65
    index_cell_size: float = 10.0
    allow_command_relax: bool = True
    command_mismatch_penalty: float = 0.92
    exclude_query_log: bool = False
    enable_chaining: bool = True
    chain_min_remaining: float = 6.0
    chain_heading_tolerance: float = 0.5
    chain_radius: float = 8.0
    chain_max_start_progress: float = 4.0
    max_chain_length: int = 2


def _as_array(values) -> np.ndarray:
    return np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=np.float64,
    )


def _segment_command(segment_key: str) -> str:
    parts = str(segment_key).split(":")
    return parts[-1] if len(parts) >= 5 else ""


def _semantic_summary(geometry: dict) -> dict:
    xs = _as_array(geometry.get("x_mean", []))
    zs = _as_array(geometry.get("z_mean", []))
    yaws = _as_array(geometry.get("yaw_mean", []))
    speeds = _as_array(geometry.get("speed_median", []))
    speed_low = _as_array(geometry.get("speed_q10", []))
    speed_high = _as_array(geometry.get("speed_q90", []))
    curvature = _as_array(geometry.get("curvature_mean", []))
    x_std = _as_array(geometry.get("x_std", []))
    consistency = _as_array(geometry.get("consistency", []))
    progress = np.asarray(geometry.get("progress", []), dtype=np.float64)

    def finite_stats(values: np.ndarray, prefix: str, scale: float = 1.0) -> dict:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return {
                f"{prefix}_mean": 0.0,
                f"{prefix}_min": 0.0,
                f"{prefix}_max": 0.0,
            }
        return {
            f"{prefix}_mean": round(float(finite.mean()) / scale, 4),
            f"{prefix}_min": round(float(finite.min()) / scale, 4),
            f"{prefix}_max": round(float(finite.max()) / scale, 4),
        }

    lateral = x_std[np.isfinite(x_std)]
    lateral_half = (
        float(np.mean(np.clip(2.0 * lateral, 1.0, 4.0))) if lateral.size else 1.5
    )
    span = speed_high - speed_low
    span = span[np.isfinite(span)]
    summary = {
        "horizon_m": round(
            float(progress[np.isfinite(progress)][-1] - progress[np.isfinite(progress)][0])
            if np.any(np.isfinite(progress))
            else 0.0,
            3,
        ),
        "corridor_half_width": round(float(lateral_half), 4),
        **finite_stats(speeds, "speed"),
        **finite_stats(curvature, "curvature"),
        **finite_stats(consistency, "consistency"),
        "speed_span": round(float(span.mean()) if span.size else 0.0, 4),
    }
    return summary


def _valid_geometry_arrays(geometry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = _as_array(geometry.get("x_mean", []))
    zs = _as_array(geometry.get("z_mean", []))
    yaws = _as_array(geometry.get("yaw_mean", []))
    progress = np.asarray(geometry.get("progress", []), dtype=np.float64)
    count = min(len(xs), len(zs), len(yaws), len(progress))
    xs, zs, yaws, progress = (
        xs[:count],
        zs[:count],
        yaws[:count],
        progress[:count],
    )
    valid = np.isfinite(xs) & np.isfinite(zs) & np.isfinite(yaws)
    return xs[valid], zs[valid], yaws[valid], progress[valid]


def _chained_geometry(
    memory: dict,
    index,
    current_segment: dict,
    current_key: str,
    chain_config: EnhancedRetrievalConfig,
    command: str,
    memory_config: MemoryConfig,
) -> tuple[Optional[dict], list[dict]]:
    """Append the best successor segment to the current geometry in the same frame."""
    segments = memory.get("segments", {})
    current_geometry = current_segment.get("geometry", {})
    xs, zs, yaws, progress = _valid_geometry_arrays(current_geometry)
    if xs.size == 0:
        return None, []
    frame = current_segment["canonical_frame"]
    geometry = dict(current_geometry)
    chain_info: list[dict] = []
    used_keys = {current_key}
    end_progress = float(progress[-1])
    for _ in range(max(int(chain_config.max_chain_length), 0)):
        last_x, last_z, last_yaw = xs[-1], zs[-1], yaws[-1]
        end_world_x, end_world_y = local_to_global(last_x, last_z, frame)
        end_world_yaw = wrap_angle(float(frame[2]) + last_yaw)
        candidates, _ = index.nearby_segment_points(
            np.asarray([end_world_x, end_world_y, end_world_yaw], dtype=np.float32),
            float(chain_config.chain_radius),
            float(chain_config.chain_heading_tolerance),
        )
        if candidates.size == 0:
            break
        best = None
        for point_index in candidates:
            seg_index = int(index.point_segment[point_index])
            seg_key = index.segment_ids[seg_index]
            if seg_key in used_keys:
                continue
            start_progress = float(index.point_progress[point_index])
            if start_progress > float(chain_config.chain_max_start_progress):
                continue
            seg_command = _segment_command(seg_key)
            if seg_command != command and not bool(chain_config.allow_command_relax):
                continue
            dx = float(index.point_xy[point_index, 0]) - end_world_x
            dy = float(index.point_xy[point_index, 1]) - end_world_y
            distance = math.hypot(dx, dy)
            heading_diff = abs(
                wrap_angle(float(index.point_yaw[point_index]) - end_world_yaw)
            )
            penalty = 0.0 if seg_command == command else 0.15
            score = distance + 4.0 * heading_diff + 0.2 * start_progress + penalty
            if best is None or score < best[0]:
                best = (score, seg_key, distance, heading_diff)
        if best is None:
            break
        _, next_key, distance, heading_diff = best
        next_segment = segments.get(next_key)
        if next_segment is None:
            break
        next_geometry = next_segment.get("geometry", {})
        nxs, nzs, nyaws, nprogress = _valid_geometry_arrays(next_geometry)
        if nxs.size == 0:
            break
        next_frame = next_segment["canonical_frame"]
        # Anchor the successor's first geometry point onto the current endpoint.
        start_world_x, start_world_y = local_to_global(
            float(nxs[0]), float(nzs[0]), next_frame
        )
        offset_x = end_world_x - start_world_x
        offset_y = end_world_y - start_world_y
        world_x = np.zeros_like(nxs)
        world_y = np.zeros_like(nzs)
        for j in range(nxs.size):
            gx, gy = local_to_global(float(nxs[j]), float(nzs[j]), next_frame)
            world_x[j] = gx + offset_x
            world_y[j] = gy + offset_y
        local_x = np.zeros_like(nxs)
        local_z = np.zeros_like(nzs)
        local_yaw = np.zeros_like(nyaws)
        for j in range(nxs.size):
            lx, lz = global_to_local(
                float(world_x[j]), float(world_y[j]), frame
            )
            local_x[j] = lx
            local_z[j] = lz
            local_yaw[j] = wrap_angle(
                float(next_frame[2])
                + float(nyaws[j])
                - float(frame[2])
            )
        self_last = float(end_world_yaw)
        next_first_world_yaw = wrap_angle(
            float(next_frame[2]) + float(nyaws[0])
        )
        yaw_offset = wrap_angle(self_last - next_first_world_yaw)
        local_yaw = np.asarray(
            [wrap_angle(float(value) + yaw_offset) for value in local_yaw],
            dtype=np.float64,
        )
        chain_xy = np.stack(
            [
                np.concatenate([[last_x], local_x]),
                np.concatenate([[last_z], local_z]),
            ],
            axis=1,
        )
        delta_s = np.linalg.norm(np.diff(chain_xy, axis=0), axis=1)
        next_progress = end_progress + np.cumsum(delta_s)
        # concatenate geometry arrays in the current canonical frame
        def _fill(key: str, default: float = 0.0) -> np.ndarray:
            values = _as_array(next_geometry.get(key, []))
            if values.size < nxs.size:
                values = np.concatenate(
                    [values, np.full(nxs.size - values.size, default)]
                )
            return values[: nxs.size]

        keys = (
            "x_mean",
            "z_mean",
            "yaw_mean",
            "x_std",
            "z_std",
            "yaw_std",
            "speed_median",
            "speed_q10",
            "speed_q90",
            "curvature_mean",
            "curvature_std",
            "confidence",
            "consistency",
        )
        values = {
            "x_mean": local_x,
            "z_mean": local_z,
            "yaw_mean": local_yaw,
        }
        defaults = {
            "speed_median": 6.0,
            "speed_q10": 6.0,
            "speed_q90": 6.0,
            "x_std": 0.25,
            "z_std": 0.25,
            "yaw_std": 0.05,
            "curvature_mean": 0.0,
            "curvature_std": 0.0,
            "confidence": 0.5,
            "consistency": 1.0,
        }
        for key in keys:
            if key in values:
                continue
            values[key] = _fill(key, defaults[key])
        next_progress_clean = end_progress + (next_progress - next_progress[0])
        old_progress = np.asarray(geometry.get("progress", []), dtype=np.float64)
        merged = {}
        for key in keys:
            old = _as_array(geometry.get(key, []))
            new = np.asarray(values[key], dtype=np.float64)
            merged[key] = np.concatenate([old, new]).tolist()
        merged["progress"] = np.concatenate([old_progress, next_progress_clean]).tolist()
        geometry = merged
        chain_info.append(
            {
                "segment_key": next_key,
                "junction_distance": round(float(distance), 4),
                "junction_heading_diff": round(float(heading_diff), 4),
            }
        )
        used_keys.add(next_key)
        xs, zs, yaws = local_x, local_z, local_yaw
        end_progress = float(next_progress_clean[-1])
    if not chain_info:
        return None, []
    return geometry, chain_info


def _abstain_result() -> dict:
    return {
        "abstain": True,
        "segment_key": None,
        "visit_count": 0,
        "memory_tier": "none",
        "prototypes": [],
        "segment_candidates": [],
        "trajectory_modes": [],
        "geometry": {},
        "motion": {},
        "canonical_frame": None,
        "current_progress": 0.0,
        "retime": [],
        "semantics": {},
        "chain": [],
        "used_chain": False,
        "confidence": {
            "retrieval_score": 0.0,
            "geometry_score": 0.0,
            "segment_reliability": 0.0,
            "progress_confidence": 0.0,
            "n_valid_visits": 0,
            "appearance_score": None,
            "n_segment_candidates": 0,
        },
    }


def retrieve_memory_enhanced(
    memory: dict,
    index,
    query: dict,
    config: MemoryConfig,
    *,
    enhanced: Optional[EnhancedRetrievalConfig] = None,
    query_signature: Optional[np.ndarray] = None,
) -> dict:
    """Retrieve a route segment with continuous spatial search and optional chaining."""
    enhanced = enhanced or EnhancedRetrievalConfig()
    segments = memory.get("segments", {})
    pose = np.asarray(query["pose"][:3], dtype=np.float64)
    command = command_key(query["cmd"])
    point_indices, _ = index.nearby_segment_points(
        pose, enhanced.radius, enhanced.heading_tolerance
    )
    if point_indices.size == 0:
        return _abstain_result()
    dx = index.point_xy[point_indices, 0] - pose[0]
    dy = index.point_xy[point_indices, 1] - pose[1]
    order = np.argsort(dx * dx + dy * dy)
    point_indices = point_indices[order]
    dx_sorted = dx[order]
    dy_sorted = dy[order]
    nearest_by_segment: dict[int, float] = {}
    for point_index, dxx, dyy in zip(point_indices, dx_sorted, dy_sorted):
        seg_index = int(index.point_segment[point_index])
        distance = float(dxx * dxx + dyy * dyy)
        if seg_index not in nearest_by_segment:
            nearest_by_segment[seg_index] = distance
    scored_segments = []
    query_log = str(query.get("log", ""))
    for seg_index, _ in sorted(
        nearest_by_segment.items(), key=lambda item: item[1]
    ):
        seg_key = index.segment_ids[seg_index]
        if (
            bool(enhanced.exclude_query_log)
            and query_log
            and query_log in getattr(index, "segment_logs", {}).get(seg_key, set())
        ):
            continue
        segment = segments.get(seg_key)
        if segment is None:
            continue
        scored = _score_segment(segment, query, config)
        if scored is None:
            continue
        command_match = _segment_command(seg_key) == command
        if not command_match:
            if not bool(enhanced.allow_command_relax):
                continue
            scored = dict(scored)
            scored["score"] = float(scored["score"]) * float(
                enhanced.command_mismatch_penalty
            )
        scored = dict(scored)
        scored["command_match"] = bool(command_match)
        scored_segments.append((seg_key, segment, scored))
    if not scored_segments:
        return _abstain_result()
    scored_segments.sort(key=lambda item: (-float(item[2]["score"]), str(item[0])))
    best_key, best_segment, best_score = scored_segments[0]
    abstain = float(best_score["score"]) < float(config.min_retrieval_score)
    prototypes, appearance_score = _rank_prototypes(
        best_segment.get("prototypes", []), query_signature, config
    )
    geometry = best_segment["geometry"]
    progress_grid = geometry["progress"]
    progress_now = float(best_score["projection"]["progress"])
    speed = max(float(np.hypot(*np.asarray(query["ego"][:2], dtype=np.float64))), 0.0)
    total_distance = max(float(progress_grid[-1]) - float(progress_grid[0]), 1e-6)

    def retime_for(geom: dict, progress_value: float) -> list[float]:
        grid = geom["progress"]
        total = max(float(grid[-1]) - float(grid[0]), 1e-6)
        values = []
        for j in range(int(config.frames)):
            value = (
                progress_value - float(grid[0]) + j * speed * config.frame_dt
            ) / total
            values.append(round(float(np.clip(value, 0.0, 1.0)) * (int(config.frames) - 1), 4))
        return values

    retime = retime_for(geometry, progress_now)
    visit_count = int(
        best_segment.get("n_source_visits")
        or best_segment.get("n_valid_visits")
        or len(best_segment.get("source_visits", []))
        or 0
    )
    memory_tier = "multi_visit" if visit_count >= 2 else "single_visit"
    chain_info = []
    used_chain = False
    result_geometry = geometry
    result_modes = best_segment.get("trajectory_modes", [])
    if (
        not abstain
        and bool(enhanced.enable_chaining)
        and (total_distance - progress_now) <= float(enhanced.chain_min_remaining)
    ):
        chained, chain_info = _chained_geometry(
            memory,
            index,
            best_segment,
            best_key,
            enhanced,
            command,
            config,
        )
        if chained is not None:
            used_chain = True
            result_geometry = chained
            result_modes = [
                {
                    "weight": 1.0,
                    "n_visits": visit_count,
                    "progress": chained["progress"],
                    "x_mean": chained["x_mean"],
                    "z_mean": chained["z_mean"],
                    "yaw_mean": chained["yaw_mean"],
                    "speed_median": chained["speed_median"],
                    "speed_q10": chained["speed_q10"],
                    "speed_q90": chained["speed_q90"],
                    "curvature_mean": chained["curvature_mean"],
                    "confidence": chained["confidence"],
                    "consistency": chained["consistency"],
                    "mean_consistency": best_segment["geometry"].get(
                        "mean_consistency"
                    ),
                }
            ]
    max_candidates = max(int(config.max_segment_candidates), 1)
    segment_candidates = []
    for cand_key, cand_segment, cand_score in scored_segments[:max_candidates]:
        cand_visits = int(
            cand_segment.get("n_source_visits")
            or cand_segment.get("n_valid_visits")
            or len(cand_segment.get("source_visits", []))
            or 0
        )
        cand_progress = float(cand_score["projection"]["progress"])
        segment_candidates.append(
            {
                "segment_key": cand_key,
                "score": round(float(cand_score["score"]), 6),
                "geometry_score": round(float(cand_score["geometry_score"]), 6),
                "progress_confidence": round(
                    float(cand_score["progress_confidence"]), 6
                ),
                "dpos": round(float(cand_score["dpos"]), 4),
                "dyaw": round(float(cand_score["dyaw"]), 4),
                "speed_ratio": round(float(cand_score["speed_ratio"]), 4),
                "command_match": bool(cand_score.get("command_match", True)),
                "canonical_frame": cand_segment["canonical_frame"],
                "geometry": cand_segment["geometry"],
                "motion": cand_segment.get("motion", {}),
                "trajectory_modes": cand_segment.get("trajectory_modes", []),
                "current_progress": round(cand_progress, 4),
                "retime": retime_for(cand_segment["geometry"], cand_progress),
                "visit_count": cand_visits,
                "memory_tier": (
                    "multi_visit" if cand_visits >= 2 else "single_visit"
                ),
                "reliability": round(
                    float(cand_segment.get("reliability", 0.0)), 6
                ),
            }
        )
    motion = dict(best_segment.get("motion", {}))
    if used_chain:
        motion = {
            "speed_median": result_geometry["speed_median"],
            "speed_q10": result_geometry["speed_q10"],
            "speed_q90": result_geometry["speed_q90"],
            "curvature_mean": result_geometry["curvature_mean"],
        }
    confidence = {
        "retrieval_score": round(float(best_score["score"]), 6),
        "geometry_score": round(float(best_score["geometry_score"]), 6),
        "segment_reliability": round(
            float(best_segment.get("reliability", 0.0)), 6
        ),
        "progress_confidence": round(float(best_score["progress_confidence"]), 6),
        "n_valid_visits": int(best_segment.get("n_valid_visits", 0)),
        "appearance_score": None
        if appearance_score is None
        else round(appearance_score, 6),
        "dpos": round(float(best_score["dpos"]), 4),
        "dyaw": round(float(best_score["dyaw"]), 4),
        "speed_ratio": round(float(best_score["speed_ratio"]), 4),
        "n_segment_candidates": len(segment_candidates),
        "command_match": bool(best_score.get("command_match", True)),
        "n_index_candidates": len(nearest_by_segment),
        "used_chain": bool(used_chain),
        "chain_length": len(chain_info),
    }
    return {
        "abstain": bool(abstain),
        "segment_key": best_key,
        "visit_count": visit_count,
        "memory_tier": memory_tier,
        "canonical_frame": best_segment["canonical_frame"],
        "geometry": result_geometry,
        "motion": motion,
        "trajectory_modes": result_modes,
        "segment_candidates": segment_candidates,
        "prototypes": prototypes if not abstain else [],
        "current_progress": round(progress_now, 4),
        "retime": retime,
        "semantics": _semantic_summary(result_geometry),
        "chain": chain_info,
        "used_chain": bool(used_chain),
        "confidence": confidence,
    }
