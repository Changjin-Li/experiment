"""Shared action-space and schedule utilities for the memflow architecture."""

from __future__ import annotations

import numpy as np
import torch

CONTEXT_FEATURES = [
    "retrieval_score",
    "geometry_score",
    "segment_reliability",
    "progress_confidence",
    "n_valid_visits",
    "appearance_score",
    "dpos",
    "dyaw",
    "speed_ratio",
]


def context_vector(confidence: dict) -> list[float]:
    """Flatten a retrieval confidence block into the fixed context schema."""
    values = []
    for name in CONTEXT_FEATURES:
        value = confidence.get(name)
        values.append(0.0 if value is None else float(value))
    return values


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


def _gather_time(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather ``x [B, C, T, h, w]`` at time indices ``[B, T_out]``."""
    batch, channels, _, height, width = x.shape
    out_frames = index.shape[1]
    expanded = index[:, None, :, None, None].expand(
        batch, channels, out_frames, height, width
    )
    return torch.gather(x, 2, expanded)


def retime_latent(
    memory: torch.Tensor,
    retime: torch.Tensor,
    retime_frames: int,
) -> torch.Tensor:
    """Resample latent frames according to a canonical progress schedule."""
    batch, _, latent_frames, _, _ = memory.shape
    if latent_frames <= 1 or retime is None:
        return memory
    retime = retime.to(device=memory.device, dtype=torch.float32)
    if retime.ndim == 1:
        retime = retime.unsqueeze(0)
    if retime.shape[0] == 1 and batch > 1:
        retime = retime.expand(batch, -1)
    target_pixel_positions = torch.linspace(
        0.0,
        float(retime_frames - 1),
        latent_frames,
        device=memory.device,
    )
    source_positions = []
    for index in range(batch):
        schedule = retime[index]
        left = torch.floor(target_pixel_positions).long().clamp(
            0, retime_frames - 1
        )
        right = (left + 1).clamp(max=retime_frames - 1)
        weight = target_pixel_positions - left.float()
        source_pixel = schedule[left] * (1.0 - weight) + schedule[right] * weight
        source_latent = (
            source_pixel
            / max(float(retime_frames - 1), 1.0)
            * (latent_frames - 1)
        )
        source_positions.append(
            source_latent.clamp(0.0, float(latent_frames - 1))
        )
    positions = torch.stack(source_positions, dim=0)
    low = torch.floor(positions).long().clamp(0, latent_frames - 1)
    high = (low + 1).clamp(max=latent_frames - 1)
    alpha = (positions - low.float()).view(batch, 1, latent_frames, 1, 1)
    low_frames = _gather_time(memory, low)
    high_frames = _gather_time(memory, high)
    return (low_frames * (1.0 - alpha) + high_frames * alpha).to(memory.dtype)


def action_schedule(
    model,
    start_sigma: float,
    steps: int,
    device,
    dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample action sigma/timestep schedule from ``start_sigma``."""
    scheduler = model.infer_action_scheduler
    shift = float(scheduler.shift)
    sigma0 = torch.full(
        (1,), float(start_sigma), device=device, dtype=torch.float32
    )
    sigma0 = sigma0.clamp(1e-3, 1.0)
    u0 = sigma0 / (shift - (shift - 1.0) * sigma0)
    grid = torch.linspace(
        0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32
    )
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
