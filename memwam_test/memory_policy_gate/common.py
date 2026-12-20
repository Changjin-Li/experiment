"""Shared helpers for policy-conditioned memory residual gating."""

from __future__ import annotations

import os

import numpy as np
import torch

from memwam.injection.action_memory import (
    denormalize_action_poses,
    normalize_action_poses,
)
from memwam.injection.action_refiner import load_action_refiner


def load_refiners(refiner_dir: str):
    paths = sorted(
        os.path.join(refiner_dir, name)
        for name in os.listdir(refiner_dir)
        if name.startswith("fold") and name.endswith(".pt")
    )
    if not paths:
        raise FileNotFoundError(f"no fold checkpoints in {refiner_dir}")
    return [load_action_refiner(path, device="cpu")[0] for path in paths]


def compute_refinement(
    refiners,
    memory_features: torch.Tensor,
    base_phys: np.ndarray,
    prior_norm: torch.Tensor,
    prior_weights: torch.Tensor,
    quality: np.ndarray,
    *,
    blend: float = 0.75,
    logvar_gate: bool = True,
    logvar_gate_scale: float = 0.5,
):
    base_phys = np.asarray(base_phys, dtype=np.float32).reshape(-1, 8, 3)
    base_norm = normalize_action_poses(base_phys).astype(np.float32)
    base_t = torch.from_numpy(base_norm)
    with torch.no_grad():
        outputs = [
            refiner(memory_features, base_t, prior_norm, prior_weights)
            for refiner in refiners
        ]
        delta = torch.stack([item["delta_phys"] for item in outputs], dim=0).mean(
            dim=0
        )
        log_var = torch.stack([item["log_var"] for item in outputs], dim=0).mean(
            dim=0
        )
        if logvar_gate:
            gate = torch.exp(-float(logvar_gate_scale) * log_var).clamp(0.25, 1.0)
            delta_gated = delta * gate.unsqueeze(-1)
        else:
            gate = torch.ones_like(log_var)
            delta_gated = delta
        delta_np = delta_gated.cpu().numpy().astype(np.float32)
        log_var_np = log_var.cpu().numpy().astype(np.float32)
        gate_np = gate.cpu().numpy().astype(np.float32)
    corrected = (
        base_phys
        + float(blend) * np.asarray(quality, dtype=np.float32)[:, None, None] * delta_np
    ).astype(np.float32)
    return corrected, delta_np, log_var_np, gate_np


def trajectory_ade(pred_phys: np.ndarray, target_phys: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred_phys, dtype=np.float64)
    target = np.asarray(target_phys, dtype=np.float64)
    return np.linalg.norm(pred[..., :2] - target[..., :2], axis=-1).mean(axis=-1)


def target_physical(target_norm: np.ndarray) -> np.ndarray:
    return denormalize_action_poses(
        np.asarray(target_norm, dtype=np.float32)
    ).astype(np.float32)
