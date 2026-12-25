"""Posterior action-memory fusion for the action branch.

The action side uses the same dual-branch memory posterior: retrieved route
modes provide a normalized action posterior with per-horizon confidence, and
the frozen policy baseline provides the action prediction from pure noise.
Calibration on the complete trainval action cache fits precision- and
scene-quality-weighted fusion coefficients in normalized action space, then
applies the same closed-form posterior update on navtest before official PDMS
scoring.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from memwam.injection.action_memory import (
    denormalize_action_poses,
    normalize_action_poses,
)


def confidence_scale(
    prior_weights: np.ndarray,
    quality: np.ndarray,
    weight_power: float = 0.0,
    quality_power: float = 1.0,
) -> np.ndarray:
    weights = np.clip(np.asarray(prior_weights, dtype=np.float32), 0.0, 1.0)
    qual = np.clip(np.asarray(quality, dtype=np.float32), 0.0, 1.0)
    weights = weights ** float(weight_power) if weight_power != 0.0 else np.ones_like(weights)
    qual = qual ** float(quality_power) if quality_power != 0.0 else np.ones_like(qual)
    return (weights * qual[:, None]).astype(np.float32)


def fit_action_fusion_alpha(
    prior_norm: np.ndarray,
    baseline_norm: np.ndarray,
    target_norm: np.ndarray,
    prior_weights: np.ndarray,
    quality: np.ndarray,
    *,
    weight_power: float = 0.0,
    quality_power: float = 1.0,
    alpha_max: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Closed-form per-horizon/per-coordinate fusion weight in normalized space."""
    prior = np.asarray(prior_norm, dtype=np.float32)
    base = np.asarray(baseline_norm, dtype=np.float32)
    target = np.asarray(target_norm, dtype=np.float32)
    if not (prior.shape == base.shape == target.shape):
        raise ValueError(
            f"shape mismatch prior={prior.shape} base={base.shape} target={target.shape}"
        )
    conf = np.clip(np.asarray(prior_weights, dtype=np.float32), 0.0, 1.0)
    quality_values = np.clip(np.asarray(quality, dtype=np.float32), 0.0, 1.0)
    weight = (
        conf * quality_values[:, None] + 1e-4
    ).astype(np.float64)
    delta_prior = (prior - base).astype(np.float64)
    delta_target = (target - base).astype(np.float64)
    numerator = np.sum(
        weight[:, :, None] * delta_prior * delta_target, axis=0
    )
    denominator = np.sum(
        weight[:, :, None] * delta_prior * delta_prior, axis=0
    )
    alpha = numerator / np.maximum(denominator, float(eps))
    return np.clip(alpha, 0.0, float(alpha_max)).astype(np.float32)


def apply_action_fusion(
    baseline_norm: np.ndarray,
    prior_norm: np.ndarray,
    prior_weights: np.ndarray,
    quality: np.ndarray,
    alpha: np.ndarray,
    *,
    weight_power: float = 0.0,
    quality_power: float = 1.0,
) -> np.ndarray:
    """Fuse the memory action posterior into normalized baseline actions."""
    base = np.asarray(baseline_norm, dtype=np.float32)
    prior = np.asarray(prior_norm, dtype=np.float32)
    if base.shape != prior.shape:
        raise ValueError(f"baseline {base.shape} != prior {prior.shape}")
    scale = confidence_scale(
        prior_weights,
        quality,
        weight_power=weight_power,
        quality_power=quality_power,
    )
    delta = prior - base
    fused = base + (scale[..., None] * np.asarray(alpha, dtype=np.float32)[None]) * delta
    return np.clip(fused, -1.0, 1.0).astype(np.float32)


def physical_pose_errors(
    pred_norm: np.ndarray,
    target_norm: np.ndarray,
) -> dict[str, float]:
    pred = denormalize_action_poses(np.asarray(pred_norm, dtype=np.float32))
    target = denormalize_action_poses(np.asarray(target_norm, dtype=np.float32))
    xy = np.sqrt(
        np.sum((pred[..., :2] - target[..., :2]) ** 2, axis=-1) + 1e-9
    )
    heading = np.arctan2(
        np.sin(pred[..., 2] - target[..., 2]),
        np.cos(pred[..., 2] - target[..., 2]),
    )
    return {
        "ade": float(xy.mean(axis=-1).mean()),
        "fde": float(xy[:, -1].mean()),
        "heading_mae": float(np.abs(heading).mean()),
    }


def select_fusion_hyperparameters(
    prior_norm: np.ndarray,
    baseline_norm: np.ndarray,
    target_norm: np.ndarray,
    prior_weights: np.ndarray,
    quality: np.ndarray,
    logs: Iterable[str],
    *,
    seed: int = 0,
    val_fraction: float = 0.2,
    weight_powers: Iterable[float] = (0.0, 0.5, 1.0),
    quality_powers: Iterable[float] = (0.0, 0.5, 1.0),
    alpha_max: float = 1.0,
) -> dict:
    """Fit alpha on train logs and select confidence exponents on held-out logs."""
    log_values = np.asarray([str(item) for item in logs])
    unique = sorted(set(log_values.tolist()))
    rng = np.random.default_rng(int(seed))
    rng.shuffle(unique)
    val_count = max(1, int(round(len(unique) * float(val_fraction))))
    if val_count >= len(unique):
        val_count = len(unique) - 1
    val_logs = set(unique[:val_count])
    val_mask = np.asarray([value in val_logs for value in log_values])
    train_mask = ~val_mask
    if not np.any(train_mask) or not np.any(val_mask):
        train_mask = np.ones(len(log_values), dtype=bool)
        val_mask = np.ones(len(log_values), dtype=bool)
    candidates = []
    best = None
    for weight_power in weight_powers:
        for quality_power in quality_powers:
            alpha = fit_action_fusion_alpha(
                prior_norm[train_mask],
                baseline_norm[train_mask],
                target_norm[train_mask],
                prior_weights[train_mask],
                quality[train_mask],
                weight_power=float(weight_power),
                quality_power=float(quality_power),
                alpha_max=float(alpha_max),
            )
            pred_val = apply_action_fusion(
                baseline_norm[val_mask],
                prior_norm[val_mask],
                prior_weights[val_mask],
                quality[val_mask],
                alpha,
                weight_power=float(weight_power),
                quality_power=float(quality_power),
            )
            errors = physical_pose_errors(pred_val, target_norm[val_mask])
            base_errors = physical_pose_errors(
                baseline_norm[val_mask], target_norm[val_mask]
            )
            entry = {
                "weight_power": float(weight_power),
                "quality_power": float(quality_power),
                "val_ade": errors["ade"],
                "val_fde": errors["fde"],
                "val_heading_mae": errors["heading_mae"],
                "val_base_ade": base_errors["ade"],
                "val_base_fde": base_errors["fde"],
                "val_base_heading_mae": base_errors["heading_mae"],
            }
            candidates.append(entry)
            if best is None or errors["ade"] < best["val_ade"]:
                best = entry
    selected = {
        "weight_power": best["weight_power"],
        "quality_power": best["quality_power"],
    }
    alpha_full = fit_action_fusion_alpha(
        prior_norm,
        baseline_norm,
        target_norm,
        prior_weights,
        quality,
        weight_power=selected["weight_power"],
        quality_power=selected["quality_power"],
        alpha_max=float(alpha_max),
    )
    return {
        "alpha": alpha_full,
        "weight_power": selected["weight_power"],
        "quality_power": selected["quality_power"],
        "candidates": candidates,
        "selected_val": best,
        "train_samples": int(train_mask.sum()),
        "val_samples": int(val_mask.sum()),
        "train_logs": len(unique) - val_count,
        "val_logs": val_count,
    }


def baseline_physical_to_norm(base_phys: np.ndarray) -> np.ndarray:
    return normalize_action_poses(np.asarray(base_phys, dtype=np.float32))


def fused_norm_to_physical(fused_norm: np.ndarray) -> np.ndarray:
    return denormalize_action_poses(np.asarray(fused_norm, dtype=np.float32))
