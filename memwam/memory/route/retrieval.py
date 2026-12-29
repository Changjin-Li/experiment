"""Causal retrieval of layered route memory for the current ego state."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from memwam.memory.config import MemoryConfig
from memwam.memory.route.segments import candidate_keys, ego_speed, pose_in_frame, wrap_angle


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(a @ b / denom, -1.0, 1.0))


def _as_array(values: list) -> np.ndarray:
    return np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=np.float64,
    )


def _project_to_geometry(x: float, z: float, geometry: dict) -> Optional[dict]:
    """Project a canonical point onto the fused progress polyline."""
    xs = _as_array(geometry["x_mean"])
    zs = _as_array(geometry["z_mean"])
    yaws = _as_array(geometry["yaw_mean"])
    speeds = _as_array(geometry["speed_median"])
    confidences = _as_array(geometry["confidence"])
    progress = np.asarray(geometry["progress"], dtype=np.float64)
    valid = np.isfinite(xs) & np.isfinite(zs)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return None

    best = None
    if len(indices) == 1:
        index = int(indices[0])
        dx = x - xs[index]
        dz = z - zs[index]
        return {
            "distance": float(math.hypot(dx, dz)),
            "progress": float(progress[index]),
            "yaw": float(yaws[index]),
            "speed": float(speeds[index]),
            "confidence": float(confidences[index]),
        }
    for left, right in zip(indices[:-1], indices[1:]):
        p0 = np.asarray([xs[left], zs[left]], dtype=np.float64)
        p1 = np.asarray([xs[right], zs[right]], dtype=np.float64)
        vector = p1 - p0
        norm = float(vector @ vector)
        query = np.asarray([x, z], dtype=np.float64)
        if norm <= 1e-12:
            t = 0.0
        else:
            t = float(np.clip((query - p0) @ vector / norm, 0.0, 1.0))
        point = p0 + t * vector
        distance = float(np.linalg.norm(query - point))
        if best is None or distance < best["distance"]:
            yaw = wrap_angle(yaws[left] + t * wrap_angle(yaws[right] - yaws[left]))
            speed = float(speeds[left] + t * (speeds[right] - speeds[left]))
            confidence = float(
                confidences[left] + t * (confidences[right] - confidences[left])
            )
            best = {
                "distance": distance,
                "progress": float(
                    progress[left] + t * (progress[right] - progress[left])
                ),
                "yaw": float(yaw),
                "speed": speed,
                "confidence": confidence,
            }
    return best


def _score_segment(
    segment: dict,
    query: dict,
    config: MemoryConfig,
) -> Optional[dict]:
    canonical_frame = segment["canonical_frame"]
    xr, zf, yaw_rel = pose_in_frame(query["pose"], canonical_frame)
    geometry = segment["geometry"]
    projection = _project_to_geometry(xr, zf, geometry)
    if projection is None:
        return None
    dpos = projection["distance"]
    dyaw = wrap_angle(yaw_rel - projection["yaw"])
    speed = ego_speed(query)
    ref_speed = max(float(projection["speed"]), 0.1)
    speed_ratio = max(speed, 0.1) / ref_speed
    log_ratio = math.log(speed_ratio)

    geometry_score = math.exp(
        -(
            (dpos / max(config.sigma_pos, 1e-6)) ** 2
            + (dyaw / max(config.sigma_yaw, 1e-6)) ** 2
            + (log_ratio / max(config.sigma_speed, 1e-6)) ** 2
        )
    )
    reliability = max(0.0, min(1.0, float(segment.get("reliability", 0.0))))
    progress_confidence = max(0.0, min(1.0, float(projection["confidence"])))
    visit_count = int(
        segment.get("n_source_visits")
        or segment.get("n_valid_visits")
        or len(segment.get("source_visits", []))
        or 0
    )
    if visit_count <= 1:
        score_reliability = max(
            reliability, float(config.single_visit_score_reliability)
        )
        score_progress = max(
            progress_confidence, float(config.single_visit_score_progress)
        )
    else:
        score_reliability = reliability
        score_progress = progress_confidence
    score = geometry_score * score_reliability * (0.5 + 0.5 * score_progress)
    return {
        "score": score,
        "geometry_score": geometry_score,
        "projection": projection,
        "dpos": dpos,
        "dyaw": dyaw,
        "speed_ratio": speed_ratio,
        "progress_confidence": progress_confidence,
    }


def _rank_prototypes(
    prototypes: list[dict],
    query_signature: Optional[np.ndarray],
    config: MemoryConfig,
) -> tuple[list[dict], Optional[float]]:
    if not prototypes:
        return [], None
    ranked = []
    for prototype in prototypes:
        appearance = prototype.get("appearance")
        reliability = float(prototype.get("reliability", 1.0))
        if query_signature is not None and appearance is not None:
            cosine = _cosine(query_signature, appearance)
            appearance_score = 0.5 * (cosine + 1.0)
        else:
            appearance_score = 1.0
        # Strongly prefer visually compatible prototypes; a high geometric
        # reliability should not override a poor appearance match.
        weight = reliability * (appearance_score**2)
        ranked.append((weight, appearance_score, prototype))
    ranked.sort(key=lambda item: -item[0])
    top = ranked[: max(int(config.top_k_prototypes), 1)]
    total = sum(item[0] for item in top)
    result = []
    for weight, appearance_score, prototype in top:
        normalized = weight / total if total > 1e-12 else 1.0 / len(top)
        result.append(
            {
                "clip_path": prototype.get("clip_path", ""),
                "weight": round(float(normalized), 6),
                "appearance_score": round(float(appearance_score), 6),
                "reliability": round(float(prototype.get("reliability", 1.0)), 6),
                "valid_mask": prototype.get("valid_mask", []),
                "source": prototype.get("source", {}),
            }
        )
    best_appearance = max(item[1] for item in ranked)
    return result, float(best_appearance)


def retrieve_memory(
    memory: dict,
    query: dict,
    config: MemoryConfig,
    query_signature: Optional[np.ndarray] = None,
) -> dict:
    """Retrieve the best compatible route segment and visual prototypes.

    ``query`` contains ``pose``, ``ego`` and ``cmd`` for the current scene. Only
    current or history-derived information is used; future frames never enter the
    retrieval path.
    """
    segments = memory.get("segments", {})
    keys = candidate_keys(
        query["pose"],
        query["cmd"],
        cell_size=config.cell_size,
        heading_bins=config.heading_bins,
    )
    scored_segments = []
    seen_segments = set()
    for key in keys:
        segment = segments.get(key)
        if segment is None or key in seen_segments:
            continue
        scored = _score_segment(segment, query, config)
        if scored is None:
            continue
        scored_segments.append((key, segment, scored))
        seen_segments.add(key)
    scored_segments.sort(
        key=lambda item: (
            -float(item[2]["score"]),
            str(item[0]),
        )
    )
    if scored_segments:
        best_key, best_segment, best_score = scored_segments[0]
    else:
        best_key, best_segment, best_score = None, None, None

    if best_segment is None or best_score is None:
        return {
            "abstain": True,
            "segment_key": None,
            "visit_count": 0,
            "memory_tier": "none",
            "prototypes": [],
            "confidence": {
                "retrieval_score": 0.0,
                "geometry_score": 0.0,
                "segment_reliability": 0.0,
                "progress_confidence": 0.0,
                "n_valid_visits": 0,
                "appearance_score": None,
            },
        }

    abstain = best_score["score"] < float(config.min_retrieval_score)
    prototypes, appearance_score = _rank_prototypes(
        best_segment.get("prototypes", []),
        query_signature,
        config,
    )

    speed = max(ego_speed(query), 0.0)

    def retime_for(geometry: dict, progress_now: float) -> list[float]:
        progress_grid = geometry["progress"]
        total_distance = max(float(progress_grid[-1]) - float(progress_grid[0]), 1e-6)
        values = []
        for j in range(int(config.frames)):
            value = (
                progress_now - float(progress_grid[0]) + j * speed * config.frame_dt
            ) / total_distance
            value = float(np.clip(value, 0.0, 1.0))
            values.append(round(value * (int(config.frames) - 1), 4))
        return values

    progress_now = float(best_score["projection"]["progress"])
    retime = retime_for(best_segment["geometry"], progress_now)
    visit_count = int(
        best_segment.get("n_source_visits")
        or best_segment.get("n_valid_visits")
        or len(best_segment.get("source_visits", []))
        or 0
    )
    memory_tier = "multi_visit" if visit_count >= 2 else "single_visit"
    max_candidates = max(int(config.max_segment_candidates), 1)
    segment_candidates = []
    for candidate_key, candidate_segment, candidate_score in scored_segments[
        :max_candidates
    ]:
        candidate_visit_count = int(
            candidate_segment.get("n_source_visits")
            or candidate_segment.get("n_valid_visits")
            or len(candidate_segment.get("source_visits", []))
            or 0
        )
        candidate_progress = float(candidate_score["projection"]["progress"])
        segment_candidates.append(
            {
                "segment_key": candidate_key,
                "score": round(float(candidate_score["score"]), 6),
                "geometry_score": round(float(candidate_score["geometry_score"]), 6),
                "progress_confidence": round(
                    float(candidate_score["progress_confidence"]), 6
                ),
                "dpos": round(float(candidate_score["dpos"]), 4),
                "dyaw": round(float(candidate_score["dyaw"]), 4),
                "speed_ratio": round(float(candidate_score["speed_ratio"]), 4),
                "canonical_frame": candidate_segment["canonical_frame"],
                "geometry": candidate_segment["geometry"],
                "motion": candidate_segment.get("motion", {}),
                "trajectory_modes": candidate_segment.get("trajectory_modes", []),
                "current_progress": round(candidate_progress, 4),
                "retime": retime_for(candidate_segment["geometry"], candidate_progress),
                "visit_count": candidate_visit_count,
                "memory_tier": (
                    "multi_visit" if candidate_visit_count >= 2 else "single_visit"
                ),
                "reliability": round(
                    float(candidate_segment.get("reliability", 0.0)), 6
                ),
            }
        )
    return {
        "abstain": bool(abstain),
        "segment_key": best_key,
        "visit_count": visit_count,
        "memory_tier": memory_tier,
        "canonical_frame": best_segment["canonical_frame"],
        "geometry": best_segment["geometry"],
        "motion": best_segment.get("motion", {}),
        "trajectory_modes": best_segment.get("trajectory_modes", []),
        "segment_candidates": segment_candidates,
        "prototypes": prototypes if not abstain else [],
        "current_progress": round(progress_now, 4),
        "retime": retime,
        "confidence": {
            "retrieval_score": round(float(best_score["score"]), 6),
            "geometry_score": round(float(best_score["geometry_score"]), 6),
            "segment_reliability": round(
                float(best_segment.get("reliability", 0.0)), 6
            ),
            "progress_confidence": round(float(best_score["progress_confidence"]), 6),
            "n_valid_visits": int(best_segment.get("n_valid_visits", 0)),
            "appearance_score": (
                None if appearance_score is None else round(appearance_score, 6)
            ),
            "dpos": round(float(best_score["dpos"]), 4),
            "dyaw": round(float(best_score["dyaw"]), 4),
            "speed_ratio": round(float(best_score["speed_ratio"]), 4),
            "n_segment_candidates": len(segment_candidates),
        },
    }
