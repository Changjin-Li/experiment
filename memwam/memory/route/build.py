"""Build the layered route memory from training-split clip-index entries."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Callable, Optional

import numpy as np

from memwam.memory.config import MemoryConfig
from memwam.memory.route.segments import (
    cell_center,
    ego_speed,
    extract_visit,
    segment_key,
    transform_visit_to_canonical,
    wrap_angle,
)


def _finite_or_none(value: float) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def _to_json_list(values: np.ndarray) -> list[Optional[float]]:
    return [_finite_or_none(value) for value in np.asarray(values, dtype=np.float64)]


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    total = float(sorted_weights.sum())
    if total <= 0.0:
        return float(np.median(sorted_values))
    cumulative = np.cumsum(sorted_weights)
    index = int(np.searchsorted(cumulative, 0.5 * total, side="left"))
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    if len(values) == 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    total = float(sorted_weights.sum())
    if total <= 0.0:
        return float(np.quantile(sorted_values, quantile))
    cumulative = np.cumsum(sorted_weights)
    index = int(np.searchsorted(cumulative, quantile * total, side="left"))
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def _circular_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    if len(angles) == 0:
        return float("nan")
    total = float(weights.sum())
    if total <= 0.0:
        weights = np.ones_like(angles)
        total = float(len(angles))
    sine = float(np.sum(weights * np.sin(angles)) / total)
    cosine = float(np.sum(weights * np.cos(angles)) / total)
    return math.atan2(sine, cosine)


def _robust_scalar(
    values: np.ndarray, weights: np.ndarray, scale: float
) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    center = _weighted_median(values, weights)
    deviations = np.abs(values - center)
    mad = _weighted_median(deviations, weights)
    sigma = max(1.4826 * mad, float(scale), 1e-6)
    robust_weights = weights * np.exp(-0.5 * ((values - center) / sigma) ** 2)
    total = float(robust_weights.sum())
    if total <= 0.0:
        robust_weights = weights
        total = float(robust_weights.sum())
    mean = float(np.sum(robust_weights * values) / total)
    variance = float(np.sum(robust_weights * (values - mean) ** 2) / total)
    return mean, math.sqrt(max(variance, 0.0))


def _robust_circular(
    angles: np.ndarray, weights: np.ndarray, scale: float
) -> tuple[float, float]:
    if len(angles) == 0:
        return float("nan"), float("nan")
    center = _circular_mean(angles, weights)
    residuals = np.asarray([wrap_angle(value - center) for value in angles])
    mad = _weighted_median(np.abs(residuals), weights)
    sigma = max(1.4826 * mad, float(scale), 1e-4)
    robust_weights = weights * np.exp(-0.5 * (residuals / sigma) ** 2)
    if float(robust_weights.sum()) <= 0.0:
        robust_weights = weights
    mean = _circular_mean(angles, robust_weights)
    residuals = np.asarray([wrap_angle(value - mean) for value in angles])
    total = float(robust_weights.sum())
    variance = float(np.sum(robust_weights * residuals**2) / max(total, 1e-9))
    return mean, math.sqrt(max(variance, 0.0))


def _circular_delta(left: float, right: float) -> float:
    return wrap_angle(float(left) - float(right))


def _visit_mode_descriptor(visit: dict) -> np.ndarray:
    """Compact descriptor of one visit's lane/speed behaviour."""
    valid = np.asarray(visit["valid"], dtype=bool)
    if not np.any(valid):
        return np.zeros(4, dtype=np.float64)
    xs = np.asarray(visit["x"], dtype=np.float64)[valid]
    yaws = np.asarray(visit["yaw"], dtype=np.float64)[valid]
    speeds = np.asarray(visit["speed"], dtype=np.float64)[valid]
    return np.asarray(
        [
            float(np.nanmean(xs)) / 1.5,
            float(xs[-1]) / 1.5,
            float(wrap_angle(yaws[-1] - yaws[0])) / 0.15,
            float(np.nanmean(speeds)) / 2.0,
        ],
        dtype=np.float64,
    )


def aggregate_trajectory_modes(visits: list[dict], config: MemoryConfig) -> list[dict]:
    """Cluster aligned visits into deterministic lane/speed behaviour modes."""
    max_modes = max(int(config.trajectory_modes), 1)
    threshold = max(float(config.trajectory_mode_distance), 1e-6)
    speed_weight = max(float(config.trajectory_mode_speed_weight), 0.0)
    if not visits:
        return []
    descriptors = np.stack([_visit_mode_descriptor(visit) for visit in visits], axis=0)
    descriptors[:, 3] *= speed_weight
    ordered = sorted(
        range(len(visits)),
        key=lambda index: (
            -float(visits[index]["quality"]),
            visits[index]["entry"]["token"],
        ),
    )
    clusters: list[dict] = []
    for index in ordered:
        descriptor = descriptors[index]
        best_index = -1
        best_distance = float("inf")
        for cluster_index, cluster in enumerate(clusters):
            distance = float(np.linalg.norm(descriptor - cluster["centroid"]))
            if distance < best_distance:
                best_distance = distance
                best_index = cluster_index
        if best_index < 0 or (best_distance > threshold and len(clusters) < max_modes):
            clusters.append(
                {
                    "centroid": descriptor.copy(),
                    "members": [index],
                }
            )
        else:
            cluster = clusters[best_index]
            cluster["members"].append(index)
            cluster["centroid"] = np.mean(descriptors[cluster["members"]], axis=0)
    modes = []
    total_weight = sum(
        max(float(visits[index]["quality"]), 1e-6) for index in range(len(visits))
    )
    for cluster in clusters:
        member_indices = cluster["members"]
        members = [visits[index] for index in member_indices]
        mode_geometry = aggregate_geometry(members, config)
        weight = sum(max(float(member["quality"]), 1e-6) for member in members) / max(
            total_weight, 1e-6
        )
        modes.append(
            {
                "weight": round(float(weight), 6),
                "n_visits": int(len(members)),
                "progress": mode_geometry["progress"],
                "x_mean": mode_geometry["x_mean"],
                "z_mean": mode_geometry["z_mean"],
                "yaw_mean": mode_geometry["yaw_mean"],
                "speed_median": mode_geometry["speed_median"],
                "speed_q10": mode_geometry["speed_q10"],
                "speed_q90": mode_geometry["speed_q90"],
                "curvature_mean": mode_geometry["curvature_mean"],
                "confidence": mode_geometry["confidence"],
                "consistency": mode_geometry["consistency"],
                "mean_consistency": mode_geometry["mean_consistency"],
            }
        )
    modes.sort(key=lambda item: (-float(item["weight"]), -int(item["n_visits"])))
    return modes


def aggregate_geometry(visits: list[dict], config: MemoryConfig) -> dict:
    """Robustly fuse aligned visits into the canonical geometry and motion schema."""
    frames = len(visits[0]["progress"])
    progress = visits[0]["progress"]
    arrays = {
        "x_mean": np.full(frames, np.nan),
        "z_mean": np.full(frames, np.nan),
        "yaw_mean": np.full(frames, np.nan),
        "x_std": np.full(frames, np.nan),
        "z_std": np.full(frames, np.nan),
        "yaw_std": np.full(frames, np.nan),
        "speed_median": np.full(frames, np.nan),
        "speed_q10": np.full(frames, np.nan),
        "speed_q90": np.full(frames, np.nan),
        "curvature_mean": np.full(frames, np.nan),
        "curvature_std": np.full(frames, np.nan),
        "confidence": np.zeros(frames, dtype=np.float64),
        "consistency": np.zeros(frames, dtype=np.float64),
    }
    n0 = max(float(config.min_visits_for_confidence), 1e-6)
    for j in range(frames):
        valid = [visit for visit in visits if bool(visit["valid"][j])]
        if not valid:
            continue
        weights = np.asarray([max(float(visit["quality"]), 1e-6) for visit in valid])
        xs = np.asarray([float(visit["x"][j]) for visit in valid])
        zs = np.asarray([float(visit["z"][j]) for visit in valid])
        yaws = np.asarray([float(visit["yaw"][j]) for visit in valid])
        speeds = np.asarray([float(visit["speed"][j]) for visit in valid])
        curvatures = np.asarray([float(visit["curvature"][j]) for visit in valid])

        x_mean, x_std = _robust_scalar(xs, weights, config.huber_scale)
        z_mean, z_std = _robust_scalar(zs, weights, config.huber_scale)
        yaw_mean, yaw_std = _robust_circular(
            yaws,
            weights,
            max(config.huber_scale / max(config.segment_length_m, 1.0), 1e-3),
        )
        curvature_mean, curvature_std = _robust_scalar(
            curvatures,
            weights,
            max(config.huber_scale / max(config.segment_length_m, 1.0), 1e-4),
        )
        speed_median = _weighted_median(speeds, weights)
        speed_q10 = _weighted_quantile(speeds, weights, 0.1)
        speed_q90 = _weighted_quantile(speeds, weights, 0.9)
        if len(valid) <= 1:
            x_std = max(x_std, float(config.single_visit_std_x))
            z_std = max(z_std, float(config.single_visit_std_z))
            yaw_std = max(yaw_std, float(config.single_visit_std_yaw))
            curvature_std = max(curvature_std, float(config.single_visit_std_curvature))
            speed_half = 1.2816 * float(config.single_visit_speed_sigma)
            speed_q10 = max(0.0, float(speed_median) - speed_half)
            speed_q90 = float(speed_median) + speed_half

        consistency = math.exp(
            -(
                (x_std / max(config.consistency_sigma_x, 1e-6)) ** 2
                + (z_std / max(config.consistency_sigma_x, 1e-6)) ** 2
                + (yaw_std / max(config.consistency_sigma_yaw, 1e-6)) ** 2
                + (curvature_std / max(config.consistency_sigma_yaw, 1e-6)) ** 2
            )
            / 4.0
        )
        confidence = (len(valid) / (len(valid) + n0)) * consistency
        arrays["x_mean"][j] = x_mean
        arrays["z_mean"][j] = z_mean
        arrays["yaw_mean"][j] = yaw_mean
        arrays["x_std"][j] = x_std
        arrays["z_std"][j] = z_std
        arrays["yaw_std"][j] = yaw_std
        arrays["speed_median"][j] = speed_median
        arrays["speed_q10"][j] = speed_q10
        arrays["speed_q90"][j] = speed_q90
        arrays["curvature_mean"][j] = curvature_mean
        arrays["curvature_std"][j] = curvature_std
        arrays["confidence"][j] = confidence
        arrays["consistency"][j] = consistency

    return {
        "progress": [float(value) for value in progress],
        "x_mean": _to_json_list(arrays["x_mean"]),
        "z_mean": _to_json_list(arrays["z_mean"]),
        "yaw_mean": _to_json_list(arrays["yaw_mean"]),
        "x_std": _to_json_list(arrays["x_std"]),
        "z_std": _to_json_list(arrays["z_std"]),
        "yaw_std": _to_json_list(arrays["yaw_std"]),
        "speed_median": _to_json_list(arrays["speed_median"]),
        "speed_q10": _to_json_list(arrays["speed_q10"]),
        "speed_q90": _to_json_list(arrays["speed_q90"]),
        "curvature_mean": _to_json_list(arrays["curvature_mean"]),
        "curvature_std": _to_json_list(arrays["curvature_std"]),
        "confidence": _to_json_list(arrays["confidence"]),
        "consistency": _to_json_list(arrays["consistency"]),
        "mean_consistency": _finite_or_none(
            float(np.nanmean(arrays["consistency"]))
            if np.any(arrays["consistency"] > 0)
            else 0.0
        ),
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(a @ b / denom)


def _cluster_prototypes(encoded: list[dict], config: MemoryConfig) -> list[list[dict]]:
    """Greedy appearance clustering of visit clips; deterministic order."""
    ordered = sorted(
        encoded, key=lambda item: (-item["quality"], item["entry"]["token"])
    )
    clusters: list[dict] = []
    for item in ordered:
        best_index = -1
        best_similarity = -2.0
        for index, cluster in enumerate(clusters):
            similarity = _cosine(item["signature"], cluster["centroid"])
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = index
        if not clusters or (
            best_similarity < float(config.appearance_threshold)
            and len(clusters) < int(config.max_prototypes)
        ):
            clusters.append(
                {
                    "centroid": np.asarray(item["signature"], dtype=np.float64).copy(),
                    "members": [item],
                }
            )
        else:
            cluster = clusters[best_index]
            cluster["members"].append(item)
            signatures = np.stack(
                [member["signature"] for member in cluster["members"]]
            )
            centroid = signatures.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            cluster["centroid"] = centroid / norm if norm > 1e-12 else centroid
    return [cluster["members"] for cluster in clusters]


def _medoid(members: list[dict]) -> tuple[dict, float]:
    signatures = np.stack([member["signature"] for member in members])
    cosine_matrix = []
    for i in range(len(signatures)):
        for j in range(i + 1, len(signatures)):
            cosine_matrix.append(_cosine(signatures[i], signatures[j]))
    intra = float(np.mean(cosine_matrix)) if cosine_matrix else 1.0
    if len(members) == 1:
        return members[0], intra
    distances = []
    for i, item in enumerate(members):
        lat_i = item["latent"].astype(np.float32).reshape(-1)
        total = 0.0
        for j, other in enumerate(members):
            if i == j:
                continue
            lat_j = other["latent"].astype(np.float32).reshape(-1)
            total += float(np.mean((lat_i - lat_j) ** 2))
        distances.append(total)
    return members[int(np.argmin(distances))], intra


def _select_visits_diverse(visits: list[dict], limit: int) -> list[dict]:
    """Select up to ``limit`` visits spread across traversal timestamps."""
    if len(visits) <= limit:
        return list(visits)
    order = sorted(
        visits, key=lambda item: (item["entry"]["ts"], item["entry"]["token"])
    )
    indices = np.linspace(0, len(order) - 1, int(limit)).round().astype(int)
    selected = []
    used = set()
    for index in indices.tolist():
        if index not in used:
            used.add(index)
            selected.append(order[index])
    return selected


def _select_visual_candidates(visits: list[dict], config: MemoryConfig) -> list[dict]:
    limit = max(int(config.max_visual_candidates), int(config.max_prototypes), 1)
    return _select_visits_diverse(visits, limit)


def build_prototypes_paths(
    visits: list[dict],
    config: MemoryConfig,
    key: str,
    descriptor_cache: Optional[dict[str, np.ndarray]] = None,
) -> list[dict]:
    """Cluster visits by cheap appearance descriptors and store medoid paths."""
    from memwam.memory.route.appearance import image_descriptor

    candidates = _select_visual_candidates(visits, config)
    cache = descriptor_cache if descriptor_cache is not None else {}
    items = []
    missing_paths = []
    descriptor_fn = partial(image_descriptor, size=int(config.appearance_pool))
    for visit in candidates:
        path = visit["frame_paths"][0]
        if path not in cache:
            missing_paths.append(path)
    if missing_paths:
        workers = min(64, max(len(missing_paths), 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for path, descriptor in zip(
                missing_paths, pool.map(descriptor_fn, missing_paths)
            ):
                cache[path] = descriptor
    for visit in candidates:
        descriptor = np.asarray(cache[visit["frame_paths"][0]], dtype=np.float32)
        items.append(
            {
                "descriptor": descriptor,
                "visit": visit,
                "quality": float(visit["quality"]),
            }
        )
    ordered = sorted(
        items, key=lambda item: (-item["quality"], item["visit"]["entry"]["token"])
    )
    clusters: list[dict] = []
    for item in ordered:
        best_index = -1
        best_similarity = -2.0
        for index, cluster in enumerate(clusters):
            similarity = _cosine(item["descriptor"], cluster["centroid"])
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = index
        if not clusters or (
            best_similarity < float(config.appearance_threshold)
            and len(clusters) < int(config.max_prototypes)
        ):
            clusters.append({"centroid": item["descriptor"].copy(), "members": [item]})
        else:
            cluster = clusters[best_index]
            cluster["members"].append(item)
            centroid = np.stack(
                [member["descriptor"] for member in cluster["members"]]
            ).mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            cluster["centroid"] = centroid / norm if norm > 1e-12 else centroid

    prototypes = []
    safe_key = key.replace(":", "_")
    for cluster_index, cluster in enumerate(clusters):
        members = cluster["members"]
        pairs = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.append(
                    _cosine(members[i]["descriptor"], members[j]["descriptor"])
                )
        intra = float(np.mean(pairs)) if pairs else 1.0
        medoid = members[0]
        if len(members) > 1:
            centroid = np.mean([member["descriptor"] for member in members], axis=0)
            medoid = max(
                members, key=lambda member: _cosine(member["descriptor"], centroid)
            )
        visit = medoid["visit"]
        filename = f"{safe_key}_{cluster_index}.npz"
        reliability = (
            float(medoid["quality"])
            * (0.5 + 0.5 * max(-1.0, min(1.0, intra)))
            * (len(members) / (len(members) + 1.0))
        )
        prototypes.append(
            {
                "clip_path": f"clips/{filename}",
                "frame_paths": list(visit["frame_paths"]),
                "appearance": [
                    round(float(value), 5) for value in medoid["descriptor"].tolist()
                ],
                "cluster_size": len(members),
                "intra_similarity": round(float(intra), 6),
                "reliability": round(float(reliability), 6),
                "valid_mask": [bool(value) for value in visit["valid"]],
                "source": {
                    "log": visit["log"],
                    "token": visit["entry"]["token"],
                    "ts": visit["entry"]["ts"],
                },
                "members": [
                    {
                        "log": member["visit"]["log"],
                        "token": member["visit"]["entry"]["token"],
                        "ts": member["visit"]["entry"]["ts"],
                        "quality": round(float(member["quality"]), 4),
                    }
                    for member in members
                ],
            }
        )
    return prototypes


def build_prototypes(
    visits: list[dict],
    config: MemoryConfig,
    encode_fn: Optional[Callable[[list[str]], tuple[np.ndarray, np.ndarray]]],
    clips_dir: Optional[str],
    key: str,
    descriptor_cache: Optional[dict[str, np.ndarray]] = None,
) -> list[dict]:
    """Encode visits, cluster appearance modes and keep medoid visual prototypes."""
    if not bool(config.visual_enabled):
        return []
    if str(config.visual_storage) == "paths":
        return build_prototypes_paths(visits, config, key, descriptor_cache)
    if encode_fn is None:
        return []
    if not clips_dir:
        raise ValueError("clips_dir is required when visual memory is enabled")
    os.makedirs(clips_dir, exist_ok=True)
    encoded = []
    for visit in visits:
        latent, signature = encode_fn(visit["frame_paths"])
        latent = np.asarray(latent, dtype=np.float16)
        signature = np.asarray(signature, dtype=np.float32).reshape(-1)
        if latent.ndim != 4 or signature.size == 0:
            continue
        if encoded and latent.shape != encoded[0]["latent"].shape:
            continue
        if encoded and signature.shape != encoded[0]["signature"].shape:
            continue
        encoded.append(
            {
                "latent": latent,
                "signature": signature,
                "quality": float(visit["quality"]),
                "valid": [bool(value) for value in visit["valid"]],
                "entry": visit["entry"],
                "log": visit["log"],
            }
        )
    if not encoded:
        return []

    prototypes = []
    safe_key = key.replace(":", "_")
    for cluster_index, members in enumerate(_cluster_prototypes(encoded, config)):
        medoid, intra = _medoid(members)
        filename = f"{safe_key}_{cluster_index}.npz"
        clip_path = f"clips/{filename}"
        np.savez_compressed(
            os.path.join(clips_dir, filename),
            latents=medoid["latent"],
            appearance=medoid["signature"],
            valid_mask=np.asarray(medoid["valid"], dtype=bool),
        )
        reliability = (
            medoid["quality"]
            * (0.5 + 0.5 * max(-1.0, min(1.0, intra)))
            * (len(members) / (len(members) + 1.0))
        )
        prototypes.append(
            {
                "clip_path": clip_path,
                "appearance": [
                    round(float(value), 6) for value in medoid["signature"].tolist()
                ],
                "cluster_size": len(members),
                "intra_similarity": round(float(intra), 6),
                "reliability": round(float(reliability), 6),
                "valid_mask": medoid["valid"],
                "members": [
                    {
                        "log": member["log"],
                        "token": member["entry"]["token"],
                        "ts": member["entry"]["ts"],
                        "quality": round(float(member["quality"]), 4),
                    }
                    for member in members
                ],
                "source": {
                    "log": medoid["log"],
                    "token": medoid["entry"]["token"],
                    "ts": medoid["entry"]["ts"],
                },
            }
        )
    return prototypes


def _select_entry_frames(
    entries: list[dict], config: MemoryConfig
) -> list[tuple[str, int]]:
    """One candidate entry per contiguous segment-key run in a log."""
    frames = int(config.frames)
    if len(entries) < frames:
        return []
    keys = [
        segment_key(
            entry["pose"],
            entry["cmd"],
            cell_size=config.cell_size,
            heading_bins=config.heading_bins,
        )
        for entry in entries
    ]
    selected = []
    start = 0
    while start < len(entries):
        end = start + 1
        while end < len(entries) and keys[end] == keys[start]:
            end += 1
        best_index = None
        best_distance = float("inf")
        for index in range(start, end):
            if index + frames > len(entries):
                continue
            if ego_speed(entries[index]) < float(config.min_entry_speed):
                continue
            center = cell_center(
                entries[index]["pose"][0], entries[index]["pose"][1], config.cell_size
            )
            distance = math.hypot(
                float(entries[index]["pose"][0]) - center[0],
                float(entries[index]["pose"][1]) - center[1],
            )
            if distance < best_distance:
                best_distance = distance
                best_index = index
        if best_index is not None:
            selected.append((keys[start], best_index))
        start = end
    return selected


def build_memory(
    index_raw: dict,
    config: MemoryConfig,
    encode_fn: Optional[Callable[[list[str]], tuple[np.ndarray, np.ndarray]]] = None,
    clips_dir: Optional[str] = None,
) -> dict:
    """Build the memory index from a training-split clip-index JSON payload."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    n_entries_scanned = 0
    for log_name in sorted(index_raw):
        entries = index_raw[log_name]
        n_entries_scanned += len(entries)
        for key, start_index in _select_entry_frames(entries, config):
            visit = extract_visit(
                entries,
                start_index,
                frames=config.frames,
                frame_dt=config.frame_dt,
                segment_length_m=config.segment_length_m,
                min_progress_coverage=config.min_progress_coverage,
            )
            if visit is None:
                continue
            visit["log"] = log_name
            grouped[key].append(visit)

    descriptor_cache: dict[str, np.ndarray] = {}
    if bool(config.visual_enabled) and str(config.visual_storage) == "paths":
        from memwam.memory.route.appearance import image_descriptor

        candidate_paths = set()
        for key, visits in grouped.items():
            if len(visits) < int(config.min_visits_per_segment):
                continue
            if len(visits) > int(config.max_visits_per_segment):
                visits = sorted(
                    visits, key=lambda item: (-item["quality"], item["entry"]["ts"])
                )[: int(config.max_visits_per_segment)]
            for visit in _select_visual_candidates(visits, config):
                candidate_paths.add(visit["frame_paths"][0])
        if candidate_paths:
            ordered_paths = sorted(candidate_paths)
            descriptor_fn = partial(image_descriptor, size=int(config.appearance_pool))
            workers = min(64, len(ordered_paths))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for path, descriptor in zip(
                    ordered_paths, pool.map(descriptor_fn, ordered_paths)
                ):
                    descriptor_cache[path] = descriptor

    segments = {}
    total_visits = 0
    total_prototypes = 0
    for key in sorted(grouped):
        visits = grouped[key]
        if len(visits) < int(config.min_visits_per_segment):
            continue
        if len(visits) > int(config.max_visits_per_segment):
            visits = sorted(
                visits, key=lambda item: (-item["quality"], item["entry"]["ts"])
            )[: int(config.max_visits_per_segment)]
        total_visits += len(visits)
        poses = np.asarray(
            [visit["entry"]["pose"] for visit in visits], dtype=np.float64
        )
        weights = np.asarray([max(visit["quality"], 1e-6) for visit in visits])
        canonical_x = float(np.median(poses[:, 0]))
        canonical_y = float(np.median(poses[:, 1]))
        canonical_yaw = float(_circular_mean(poses[:, 2], weights))
        canonical_frame = [canonical_x, canonical_y, canonical_yaw]
        aligned = [
            transform_visit_to_canonical(visit, canonical_frame) for visit in visits
        ]

        geometry = aggregate_geometry(aligned, config)
        trajectory_modes = aggregate_trajectory_modes(aligned, config)
        motion = {
            "speed_median": geometry["speed_median"],
            "speed_q10": geometry["speed_q10"],
            "speed_q90": geometry["speed_q90"],
            "curvature_mean": geometry["curvature_mean"],
        }
        prototypes = build_prototypes(
            aligned,
            config,
            encode_fn,
            clips_dir,
            key,
            descriptor_cache=descriptor_cache,
        )
        total_prototypes += len(prototypes)
        structure_order = _select_visits_diverse(
            aligned, max(int(config.max_structure_visits), 1)
        )
        structure_visits = [
            {
                "frame_paths": list(visit["frame_paths"]),
                "quality": round(float(visit["quality"]), 6),
                "source": {
                    "log": visit["log"],
                    "token": visit["entry"]["token"],
                    "ts": visit["entry"]["ts"],
                },
            }
            for visit in structure_order
        ]

        n_valid = len(aligned)
        n0 = max(float(config.min_visits_for_confidence), 1e-6)
        geometry_consistency = float(geometry.get("mean_consistency") or 0.0)
        appearance_consistency = (
            float(np.mean([prototype["intra_similarity"] for prototype in prototypes]))
            if prototypes
            else 1.0
        )
        reliability = (
            (n_valid / (n_valid + n0))
            * geometry_consistency
            * (0.5 + 0.5 * max(-1.0, min(1.0, appearance_consistency)))
        )
        segments[key] = {
            "segment_key": key,
            "canonical_frame": [float(value) for value in canonical_frame],
            "n_source_visits": len(grouped[key]),
            "n_valid_visits": n_valid,
            "geometry": geometry,
            "motion": motion,
            "trajectory_modes": trajectory_modes,
            "prototypes": prototypes,
            "structure_visits": structure_visits,
            "reliability": round(float(max(0.0, min(1.0, reliability))), 6),
            "source_visits": [
                {
                    "log": visit["log"],
                    "token": visit["entry"]["token"],
                    "ts": visit["entry"]["ts"],
                    "speed": round(float(visit["entry"]["speed"]), 4),
                    "quality": round(float(visit["quality"]), 4),
                }
                for visit in visits
            ],
        }

    return {
        "version": 1,
        "config": {
            "frames": config.frames,
            "frame_dt": config.frame_dt,
            "segment_length_m": config.segment_length_m,
            "cell_size": config.cell_size,
            "heading_bins": config.heading_bins,
            "min_entry_speed": config.min_entry_speed,
            "min_progress_coverage": config.min_progress_coverage,
            "min_visits_per_segment": config.min_visits_per_segment,
            "max_visits_per_segment": config.max_visits_per_segment,
            "max_prototypes": config.max_prototypes,
            "max_visual_candidates": config.max_visual_candidates,
            "max_structure_visits": config.max_structure_visits,
            "structure_bands": config.structure_bands,
            "structure_weight": config.structure_weight,
            "structure_band_decay": config.structure_band_decay,
            "structure_variance_tau": config.structure_variance_tau,
            "structure_consistency_tau": config.structure_consistency_tau,
            "visual_storage": config.visual_storage,
            "appearance_pool": config.appearance_pool,
            "appearance_threshold": config.appearance_threshold,
            "min_visits_for_confidence": config.min_visits_for_confidence,
            "single_visit_std_x": config.single_visit_std_x,
            "single_visit_std_z": config.single_visit_std_z,
            "single_visit_std_yaw": config.single_visit_std_yaw,
            "single_visit_std_curvature": config.single_visit_std_curvature,
            "single_visit_speed_sigma": config.single_visit_speed_sigma,
            "trajectory_modes": int(config.trajectory_modes),
            "trajectory_mode_distance": float(config.trajectory_mode_distance),
            "trajectory_mode_speed_weight": float(config.trajectory_mode_speed_weight),
            "visual_enabled": int(config.visual_enabled),
        },
        "stats": {
            "n_logs": len(index_raw),
            "n_entries": int(n_entries_scanned),
            "n_segments": len(segments),
            "n_visits": int(total_visits),
            "n_prototypes": int(total_prototypes),
        },
        "segments": segments,
    }


def save_memory(memory: dict, out_dir: str) -> str:
    """Write ``memory_index.json`` under ``out_dir`` and return its path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "memory_index.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(memory, handle)
    return path


def load_memory(path: str) -> dict:
    """Read a memory index JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
