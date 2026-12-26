"""Training objectives for MAC-Flow."""

from __future__ import annotations

from typing import Optional

import torch


def sample_flow_state(
    video_target: torch.Tensor,
    action_target: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample noisy video/action latents on the rectified-flow path."""
    t_video = timesteps.float().view(-1, 1, 1, 1, 1)
    t_action = timesteps.float().view(-1, 1, 1)
    eps_video = torch.randn(
        video_target.shape,
        generator=generator,
        device=video_target.device,
        dtype=video_target.dtype,
    )
    eps_action = torch.randn(
        action_target.shape,
        generator=generator,
        device=action_target.device,
        dtype=action_target.dtype,
    )
    video_noisy = (1.0 - t_video) * video_target + t_video * eps_video
    action_noisy = (1.0 - t_action) * action_target + t_action * eps_action
    return video_noisy, action_noisy, eps_video, eps_action


def spectral_initializer_loss(
    outputs: dict[str, torch.Tensor],
    video_target: torch.Tensor,
    current_latent: torch.Tensor,
    action_target: torch.Tensor,
    band_masks: torch.Tensor,
    *,
    band_weights=(1.0, 0.5, 0.15, 0.05),
    memory_reliability: Optional[torch.Tensor] = None,
    action_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Spectral future-frame loss for the clean-latent memory initializer."""
    from memwam.memflow.spectral import split_bands

    target = video_target.float()
    current = current_latent.float()
    if current.ndim == 4:
        current = current.unsqueeze(0)
    future_pred = outputs["video_latent"].float()[:, :, 1:]
    future_target = target[:, :, 1:]
    error = future_pred - future_target
    parts = split_bands(error, band_masks)
    weights = torch.as_tensor(
        [float(value) for value in band_weights],
        device=error.device,
        dtype=torch.float32,
    )
    if weights.numel() != len(parts):
        raise ValueError(
            f"band weight count {weights.numel()} != band count {len(parts)}"
        )
    rel_weight = None
    if memory_reliability is not None:
        reliability = memory_reliability.float().to(error.device)
        if reliability.ndim == 3:
            reliability = reliability.unsqueeze(0)
        if reliability.shape[0] == 1 and error.shape[0] > 1:
            reliability = reliability.expand(error.shape[0], -1, -1, -1)
        if reliability.shape[1] == target.shape[2]:
            reliability = reliability[:, 1:]
        elif reliability.shape[1] == 1:
            reliability = reliability.expand(-1, future_target.shape[2], -1, -1)
        elif reliability.shape[1] > future_target.shape[2]:
            reliability = reliability[:, -future_target.shape[2] :]
        else:
            reliability = reliability.mean(dim=1, keepdim=True).expand(
                -1, future_target.shape[2], -1, -1
            )
        rel_weight = 0.1 + 0.9 * reliability.clamp(0.0, 1.0)
        rel_weight = rel_weight / rel_weight.mean(
            dim=(1, 2, 3), keepdim=True
        ).clamp_min(1e-6)
    band_errors = []
    for part in parts:
        squared = part.pow(2)
        if rel_weight is not None:
            band_errors.append((squared * rel_weight[:, None]).mean())
        else:
            band_errors.append(squared.mean())
    band_tensor = torch.stack(band_errors)
    video_loss = (band_tensor * weights).sum() / weights.sum().clamp_min(1e-6)
    action_loss = (
        outputs["action_latent"].float() - action_target.float()
    ).pow(2).mean()
    copy_mse = (
        current.expand_as(future_target) - future_target
    ).pow(2).mean()
    return {
        "loss": video_loss + float(action_weight) * action_loss,
        "video_spectral_mse": video_loss.detach(),
        "action_mse": action_loss.detach(),
        "future_mse": error.pow(2).mean().detach(),
        "copy_future_mse": copy_mse.detach(),
    }


def flow_matching_loss(
    outputs: dict[str, torch.Tensor],
    video_target: torch.Tensor,
    action_target: torch.Tensor,
    eps_video: torch.Tensor,
    eps_action: torch.Tensor,
    *,
    video_weight: float = 1.0,
    action_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Conditional rectified-flow matching loss on both latent branches."""
    video_velocity_target = eps_video - video_target
    action_velocity_target = eps_action - action_target
    video_loss = (
        outputs["video_velocity"].float() - video_velocity_target.float()
    ).pow(2).mean()
    action_loss = (
        outputs["action_velocity"].float() - action_velocity_target.float()
    ).pow(2).mean()
    total = float(video_weight) * video_loss + float(action_weight) * action_loss
    return {
        "loss": total,
        "video_flow_mse": video_loss.detach(),
        "action_flow_mse": action_loss.detach(),
    }
