"""Dual-branch memory posterior construction for latent initialization.

This module turns retrieved route/scene memories into aligned posterior
representations for the video and action branches:

- the video branch receives a retimed latent posterior with per-cell
  reliability, variance, precision and radial spectral-band precision;
- the action branch receives a physical multi-mode route posterior converted
  to normalized SimWAM action space, with per-step variance and precision and a
  current-ego constant-acceleration anchor;
- both branches share a joint support score derived from the static 3D
  reliability and the route mode confidence.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

from memwam.injection.action_memory import (
    average_action_priors,
    memory_action_prior_modes,
    normalize_action_poses,
)
from memwam.memory3d.posterior import (
    derive_variance_from_reliability,
    retime_latent_numpy,
    spectral_precision_summary,
)

LATENT_CHANNELS = 48
LATENT_FRAMES = 3
ACTION_HORIZON = 8
ACTION_DIM = 3
BEHAVIOR_DIM = 20

NORM_X_SCALE = 2.0 / 66.74
NORM_Y_SCALE = 2.0 / 42.0
NORM_YAW_SCALE = 2.0 / 3.53


def _as_float_array(values) -> np.ndarray:
    return np.asarray(
        [np.nan if value is None else float(value) for value in (values or [])],
        dtype=np.float64,
    )


def ego_anchor_action_norm(
    ego_values,
    horizon: int = ACTION_HORIZON,
    frame_dt: float = 0.5,
) -> np.ndarray:
    """Constant-acceleration ego kinematic anchor in normalized action space."""
    ego = _as_float_array(ego_values)
    if ego.size >= 4:
        vx, vy, ax, ay = (float(value) for value in ego[:4])
        speed = max(math.hypot(vx, vy), 0.1)
        accel = float(np.clip((vx * ax + vy * ay) / speed, -4.0, 3.0))
    elif ego.size >= 1 and np.isfinite(ego[0]):
        speed = max(float(ego[0]), 0.1)
        accel = 0.0
    else:
        speed = 5.0
        accel = 0.0
    times = float(frame_dt) * np.arange(1, int(horizon) + 1, dtype=np.float64)
    distances = np.maximum(speed * times + 0.5 * accel * times * times, 0.05)
    distances = np.maximum.accumulate(distances)
    poses = np.stack(
        [distances, np.zeros_like(distances), np.zeros_like(distances)], axis=-1
    ).astype(np.float32)
    return normalize_action_poses(poses)


def action_precision_from_weights(
    weights,
    variance_floor: float = 0.02,
    variance_scale: float = 0.25,
    min_weight: float = 0.05,
) -> np.ndarray:
    """Map per-horizon confidence weights to observation precision."""
    values = np.clip(np.asarray(weights, dtype=np.float32), 0.0, 1.0)
    variance = float(variance_floor) + float(variance_scale) * (1.0 - values) / np.maximum(
        values, float(min_weight)
    )
    return (1.0 / np.maximum(variance, 1e-4)).astype(np.float32)


def load_clip_posterior(
    path: str,
    bands: int = 4,
) -> dict[str, np.ndarray]:
    """Load a fused or prototype clip as a video latent posterior."""
    with np.load(path) as data:
        latents = np.asarray(data["latents"], dtype=np.float32)
        reliability = (
            np.asarray(data["reliability"], dtype=np.float32)
            if "reliability" in data.files
            else None
        )
        variance = (
            np.asarray(data["variance"], dtype=np.float32)
            if "variance" in data.files
            else None
        )
        band_precision = (
            np.asarray(data["band_precision"], dtype=np.float32)
            if "band_precision" in data.files
            else None
        )
    if latents.ndim != 4:
        raise ValueError(f"latent clip must be [C,T,h,w], got {latents.shape}")
    frames, height, width = latents.shape[1:]
    if reliability is None:
        reliability = np.ones((frames, height, width), dtype=np.float32)
    if variance is None:
        variance = derive_variance_from_reliability(reliability)
    band_energy = None
    if band_precision is None:
        band_precision, band_energy = spectral_precision_summary(
            latents, reliability, bands=int(bands)
        )
    precision = 1.0 / np.maximum(variance, 1e-4)
    return {
        "latents": latents,
        "reliability": np.clip(reliability, 0.0, 1.0).astype(np.float32),
        "variance": np.maximum(variance, 1e-4).astype(np.float32),
        "precision": precision.astype(np.float32),
        "band_precision": np.clip(band_precision, 0.0, 1.0).astype(np.float32),
        "band_energy": band_energy,
    }


def _latent_confidence(
    values,
    source_frames: int,
    latent_frames: int,
) -> np.ndarray:
    array = _as_float_array(values)
    if array.size == 0 or not np.any(np.isfinite(array)):
        return np.ones(int(latent_frames), dtype=np.float32)
    valid = np.isfinite(array)
    positions = np.linspace(0.0, max(int(source_frames) - 1, 0), int(latent_frames))
    sampled = np.interp(positions, np.flatnonzero(valid), array[valid])
    return np.clip(sampled, 0.0, 1.0).astype(np.float32)


def video_posterior_from_clip(
    clip: dict[str, np.ndarray],
    *,
    retime=None,
    retime_frames: int = 9,
    frame_confidence=None,
    bands: int = 4,
) -> dict[str, np.ndarray]:
    """Retime and summarise a video latent posterior for initialization."""
    latents = np.asarray(clip["latents"], dtype=np.float32)
    reliability = np.asarray(clip["reliability"], dtype=np.float32)
    variance = np.asarray(clip["variance"], dtype=np.float32)
    if retime is not None and len(retime) > 0:
        latents = retime_latent_numpy(latents, retime, retime_frames)
        reliability = retime_latent_numpy(reliability, retime, retime_frames)
        variance = retime_latent_numpy(variance, retime, retime_frames)
        band_precision = None
    else:
        band_precision = np.asarray(clip["band_precision"], dtype=np.float32)
    if band_precision is None or band_precision.shape != (int(bands), latents.shape[1]):
        band_precision, band_energy = spectral_precision_summary(
            latents, reliability, bands=int(bands)
        )
    else:
        band_energy = None
    if band_energy is None or band_energy.shape != (int(bands), latents.shape[1]):
        _, band_energy = spectral_precision_summary(
            latents, reliability, bands=int(bands)
        )
    if frame_confidence is None:
        confidence = np.ones(latents.shape[1], dtype=np.float32)
    else:
        confidence = np.asarray(frame_confidence, dtype=np.float32).reshape(-1)
        if confidence.size != latents.shape[1]:
            confidence = _latent_confidence(
                confidence, max(confidence.size, 1), latents.shape[1]
            )
    variance = np.maximum(variance, 1e-4)
    return {
        "latents": latents.astype(np.float32),
        "reliability": np.clip(reliability, 0.0, 1.0).astype(np.float32),
        "variance": variance.astype(np.float32),
        "precision": (1.0 / variance).astype(np.float32),
        "band_precision": np.clip(band_precision, 0.0, 1.0).astype(np.float32),
        "band_energy": np.asarray(band_energy, dtype=np.float32),
        "frame_confidence": np.clip(confidence, 0.0, 1.0).astype(np.float32),
    }


def action_posterior_from_result(
    entry: dict,
    result: dict,
    *,
    horizon: int = ACTION_HORIZON,
    frame_dt: float = 0.5,
    speed_mode: str = "uncertainty",
    uncertainty_tau: float = 1.5,
    base_sigma_xy: float = 0.35,
    base_sigma_yaw: float = 0.06,
    variance_floor_xy: float = 0.05,
    variance_floor_yaw: float = 0.01,
) -> Optional[dict]:
    """Build a multi-mode route posterior and constant-acceleration anchor."""
    priors = memory_action_prior_modes(
        entry,
        result,
        horizon=horizon,
        frame_dt=frame_dt,
        speed_mode=speed_mode,
        uncertainty_tau=uncertainty_tau,
    )
    if not priors:
        return None
    mode_weights = np.asarray(
        [max(float(item["weight"]), 1e-8) for item in priors], dtype=np.float64
    )
    mode_weights = mode_weights / max(float(mode_weights.sum()), 1e-8)
    poses = np.stack(
        [np.asarray(item["poses"], dtype=np.float64) for item in priors], axis=0
    )
    step_conf = np.stack(
        [np.asarray(item["weights"], dtype=np.float64) for item in priors], axis=0
    )
    mean_pose = np.sum(poses * mode_weights[:, None, None], axis=0)
    between_variance = np.sum(
        ((poses - mean_pose[None]) ** 2) * mode_weights[:, None, None], axis=0
    )
    fused_conf = np.sum(step_conf * mode_weights[:, None], axis=0)
    fused_conf = np.clip(fused_conf, 0.05, 1.0)
    confidence_ratio = (1.0 - fused_conf) / fused_conf
    within_xy = (float(base_sigma_xy) * confidence_ratio) ** 2 + float(
        variance_floor_xy
    ) ** 2
    within_yaw = (float(base_sigma_yaw) * confidence_ratio) ** 2 + float(
        variance_floor_yaw
    ) ** 2
    physical_variance = between_variance.copy()
    physical_variance[:, 0] += within_xy
    physical_variance[:, 1] += within_xy
    physical_variance[:, 2] += within_yaw
    pose_norm = normalize_action_poses(mean_pose.astype(np.float32))
    variance_norm = np.stack(
        [
            physical_variance[:, 0] * NORM_X_SCALE**2,
            physical_variance[:, 1] * NORM_Y_SCALE**2,
            physical_variance[:, 2] * NORM_YAW_SCALE**2,
        ],
        axis=-1,
    ).astype(np.float32)
    variance_norm = np.maximum(variance_norm, 1e-4)
    precision_norm = (1.0 / variance_norm).astype(np.float32)
    anchor_norm = ego_anchor_action_norm(
        entry.get("ego") or entry.get("proprio") or [],
        horizon=horizon,
        frame_dt=frame_dt,
    )
    step_weights = np.sum(
        step_conf * mode_weights[:, None], axis=0
    ).astype(np.float32)
    step_weights = np.clip(step_weights, 0.05, 1.0)
    return {
        "prior_norm": pose_norm.astype(np.float32),
        "anchor_norm": anchor_norm.astype(np.float32),
        "variance_norm": variance_norm,
        "precision_norm": precision_norm,
        "weights": step_weights,
        "physical_pose": mean_pose.astype(np.float32),
        "physical_variance": physical_variance.astype(np.float32),
        "n_modes": int(len(priors)),
        "mean_step_confidence": float(step_weights.mean()),
        "between_mode_variance_xy": float(
            np.mean(between_variance[:, :2])
        ),
    }


def build_joint_memory_prior(
    entry: dict,
    result: dict,
    *,
    clip_path: str = "",
    clip: Optional[dict[str, np.ndarray]] = None,
    horizon: int = ACTION_HORIZON,
    frame_dt: float = 0.5,
    retime_frames: int = 9,
    source_frames: int = 9,
    bands: int = 4,
    speed_mode: str = "uncertainty",
    uncertainty_tau: float = 1.5,
) -> Optional[dict]:
    """Build aligned video and action posteriors for one retrieval result."""
    if clip is None:
        if not clip_path or not os.path.isfile(clip_path):
            return None
        clip = load_clip_posterior(clip_path, bands=int(bands))
    geometry = result.get("geometry", {})
    frame_confidence = _latent_confidence(
        geometry.get("confidence", []),
        source_frames,
        int(clip["latents"].shape[1]),
    )
    video = video_posterior_from_clip(
        clip,
        retime=result.get("retime"),
        retime_frames=retime_frames,
        frame_confidence=frame_confidence,
        bands=int(bands),
    )
    action = action_posterior_from_result(
        entry,
        result,
        horizon=horizon,
        frame_dt=frame_dt,
        speed_mode=speed_mode,
        uncertainty_tau=uncertainty_tau,
    )
    if action is None:
        return None
    reliability_mean = float(video["reliability"].mean())
    action_confidence = float(action["weights"].mean())
    joint_support = float(
        np.sqrt(
            np.clip(reliability_mean, 0.0, 1.0)
            * np.clip(action_confidence, 0.0, 1.0)
        )
    )
    return {
        "video": video,
        "action": action,
        "joint_support": joint_support,
        "segment_key": result.get("segment_key"),
        "retrieval_confidence": result.get("confidence", {}),
    }


def behavior_from_feature_row(row, dim: int = BEHAVIOR_DIM) -> np.ndarray:
    """Extract the trailing behaviour features from a cached action feature row."""
    array = np.asarray(row, dtype=np.float32).reshape(-1)
    if array.size < int(dim):
        return np.zeros(int(dim), dtype=np.float32)
    values = array[-int(dim) :]
    return np.clip(np.nan_to_num(values, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)
