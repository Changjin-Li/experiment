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
