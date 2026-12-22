"""Compact policy-conditioned features for gating memory residuals on RL actions."""

from __future__ import annotations

import numpy as np

from memwam.injection.action_memory import denormalize_action_poses

FEATURE_VERSION = "policy_gate_v1"


def _entropy(weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 1e-8:
        return 0.0
    probs = weights / total
    probs = probs[probs > 0]
    return float(-(probs * np.log(probs)).sum() / max(np.log(len(weights)), 1e-8))


def _pose_stats(poses: np.ndarray, prefix: str) -> list[float]:
    array = np.asarray(poses, dtype=np.float64)
    xy = array[..., :2]
    yaw = array[..., 2]
    steps = xy[1:] - xy[:-1]
    step_norm = np.linalg.norm(steps, axis=-1)
    curv = (
        np.linalg.norm(steps[1:] - steps[:-1], axis=-1)
        if len(steps) > 1
        else np.zeros(1)
    )
    acc = (
        np.linalg.norm(steps[1:] - steps[:-1], axis=-1)
        if len(steps) > 1
        else np.zeros(1)
    )
    jerk = (
        np.linalg.norm(steps[2:] - 2.0 * steps[1:-1] + steps[:-2], axis=-1)
        if len(steps) > 2
        else np.zeros(1)
    )
    yaw_delta = np.diff(yaw) if len(yaw) > 1 else np.zeros(1)
    return [
        float(xy[-1, 0]),
        float(xy[-1, 1]),
        float(yaw[-1]),
        float(xy[:, 0].mean()),
        float(xy[:, 1].mean()),
        float(xy[:, 0].std()),
        float(xy[:, 1].std()),
        float(np.abs(xy[:, 1]).mean()),
        float(np.abs(xy[:, 1]).max()),
        float(np.abs(xy[:, 0]).max()),
        float(step_norm.mean()),
        float(step_norm.std()),
        float(step_norm.max()),
        float(curv.mean()),
        float(curv.max()),
        float(acc.mean()),
        float(jerk.mean()),
        float(np.abs(yaw).mean()),
        float(np.abs(yaw_delta).mean()),
        float(np.abs(yaw_delta).max()),
    ]


def extract_gate_features(
    memory_features: np.ndarray,
    prior_norm: np.ndarray,
    prior_weights: np.ndarray,
    quality: float,
    rl_phys: np.ndarray,
    delta_phys: np.ndarray,
    log_var: np.ndarray,
    gate_value: float,
) -> np.ndarray:
    rl_phys = np.asarray(rl_phys, dtype=np.float64).reshape(-1, 3)
    prior_phys = denormalize_action_poses(
        np.asarray(prior_norm, dtype=np.float32).reshape(-1, 3)
    ).astype(np.float64)
    delta_phys = np.asarray(delta_phys, dtype=np.float64).reshape(-1, 3)
    log_var = np.asarray(log_var, dtype=np.float64).reshape(-1)
    weights = np.asarray(prior_weights, dtype=np.float64).reshape(-1)
    memory = np.asarray(memory_features, dtype=np.float64).reshape(-1)

    values = [float(quality)]
    values += [
        float(weights.mean()),
        float(weights.std()),
        float(weights.max()),
        float(weights.min()),
        float((weights > 1e-6).mean()),
        _entropy(weights),
        float(gate_value),
    ]
    values += _pose_stats(prior_phys, "prior")
    values += _pose_stats(rl_phys, "rl")
    rl_xy = rl_phys[:, :2]
    prior_xy = prior_phys[:, :2]
    diff_xy = rl_xy - prior_xy
    err = np.linalg.norm(diff_xy, axis=-1)
    yaw_diff = np.abs(rl_phys[:, 2] - prior_phys[:, 2])
    values += [
        float(err.mean()),
        float(err[-1]),
        float(err.max()),
        float(np.abs(err[1:] - err[:-1]).mean()) if len(err) > 1 else 0.0,
        float(yaw_diff.mean()),
        float(yaw_diff.max()),
        float(diff_xy[-1, 0]),
        float(diff_xy[-1, 1]),
        float(diff_xy[:, 0].mean()),
        float(diff_xy[:, 1].mean()),
    ]
    delta_xy = delta_phys[:, :2]
    delta_norm = np.linalg.norm(delta_xy, axis=-1)
    step_norm = (
        np.linalg.norm(np.diff(rl_phys[:, :2], axis=0), axis=-1)
        if len(rl_phys) > 1
        else np.ones(1)
    )
    values += [
        float(np.abs(delta_phys).mean()),
        float(np.abs(delta_phys).max()),
        float(np.abs(delta_phys[-1]).mean()),
        float(delta_norm.mean()),
        float(delta_norm.max()),
        float(np.abs(delta_phys[:, 2]).mean()),
        float(delta_norm.mean() / max(float(step_norm.mean()), 1e-3)),
    ]
    values += [
        float(log_var.mean()),
        float(log_var.std()),
        float(log_var.max()),
        float(log_var.min()),
        float(log_var[0]),
        float(log_var[-1]),
    ]
    chunks = np.array_split(memory, min(32, memory.shape[0]))
    for chunk in chunks:
        if chunk.size == 0:
            values.append(0.0)
        else:
            values.append(float(chunk.mean()))
            values.append(float(chunk.std()))
    return np.asarray(values, dtype=np.float32)
