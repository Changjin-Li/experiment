"""Shared action-space and flow-schedule utilities."""

from __future__ import annotations

import numpy as np
import torch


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


def denormalize_action_poses_torch(poses: torch.Tensor) -> torch.Tensor:
    """Differentiable inverse of :func:`normalize_action_poses`."""
    forward = (poses[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
    lateral = (poses[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
    heading = (poses[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
    return torch.cat([forward, lateral, heading], dim=-1)


def sigma_schedule_from_scheduler(
    scheduler,
    start_sigma,
    steps: int,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample ``(sigmas, timesteps, deltas)`` of shape ``[steps, batch]``."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    shift = float(scheduler.shift)
    if torch.is_tensor(start_sigma):
        sigma0 = start_sigma.to(device=device, dtype=torch.float32).reshape(-1)
    else:
        sigma0 = torch.full(
            (batch,), float(start_sigma), device=device, dtype=torch.float32
        )
    if sigma0.numel() == 1 and batch > 1:
        sigma0 = sigma0.expand(batch)
    if sigma0.numel() != batch:
        raise ValueError(
            f"start_sigma has {sigma0.numel()} values for batch {batch}"
        )
    sigma0 = sigma0.clamp(1e-3, 1.0)
    u0 = sigma0 / (shift - (shift - 1.0) * sigma0)
    grid = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
    u = u0[:, None] * (1.0 - grid[None, :])
    sigma = shift * u / (1.0 + (shift - 1.0) * u)
    timesteps = sigma[:, :-1] * float(scheduler.num_train_timesteps)
    deltas = sigma[:, 1:] - sigma[:, :-1]
    return (
        sigma[:, :-1].transpose(0, 1).to(dtype),
        timesteps.transpose(0, 1).to(dtype),
        deltas.transpose(0, 1).to(dtype),
    )
