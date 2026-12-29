"""End-to-end training objectives for MemWAM."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from memwam.model.generation.latent_prior import patchify_video_latent


def gaussian_prior_loss(
    prior_outputs: dict[str, torch.Tensor],
    video_target: torch.Tensor,
    action_target: torch.Tensor,
    *,
    patch_t: int,
    patch_h: int,
    patch_w: int,
    video_weight: float = 1.0,
    action_weight: float = 1.0,
    variance_weight: float = 0.05,
) -> dict[str, torch.Tensor]:
    video_tokens = patchify_video_latent(
        video_target, patch_t=patch_t, patch_h=patch_h, patch_w=patch_w
    )
    video_mu = prior_outputs["video_mu"]
    video_logvar = prior_outputs["video_logvar"]
    if video_mu.shape != video_tokens.shape:
        raise ValueError(
            f"video prior {tuple(video_mu.shape)} != target "
            f"{tuple(video_tokens.shape)}"
        )
    video_nll = 0.5 * (
        (video_mu - video_tokens).pow(2) * torch.exp(-video_logvar)
        + video_logvar
    ).mean()
    video_l1 = F.smooth_l1_loss(video_mu, video_tokens, beta=0.1)
    video_loss = video_nll + video_l1 + float(variance_weight) * (
        video_logvar.mean() ** 2
    )
    action_mu = prior_outputs["action_mu"]
    action_logvar = prior_outputs["action_logvar"]
    action_nll = 0.5 * (
        (action_mu - action_target).pow(2) * torch.exp(-action_logvar)
        + action_logvar
    ).mean()
    action_l1 = F.smooth_l1_loss(action_mu, action_target, beta=0.05)
    action_loss = action_nll + action_l1
    total = float(video_weight) * video_loss + float(action_weight) * action_loss
    return {
        "prior_loss": total,
        "video_prior_loss": video_loss.detach(),
        "action_prior_loss": action_loss.detach(),
    }


def flow_matching_loss(
    flow_outputs: dict[str, torch.Tensor],
    video_target: torch.Tensor,
    action_target: torch.Tensor,
    *,
    patch_t: int,
    patch_h: int,
    patch_w: int,
    timesteps: torch.Tensor | None = None,
    video_weight: float = 1.0,
    action_weight: float = 1.0,
    noise_video: torch.Tensor | None = None,
    noise_action: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    video_clean = patchify_video_latent(
        video_target, patch_t=patch_t, patch_h=patch_h, patch_w=patch_w
    )
    batch = video_clean.shape[0]
    device = video_clean.device
    if timesteps is None:
        timesteps = torch.rand(batch, device=device)
    else:
        timesteps = timesteps.reshape(batch)
    t = timesteps[:, None, None]
    if noise_video is None:
        noise_video = torch.randn_like(video_clean)
    if noise_action is None:
        noise_action = torch.randn_like(action_target)
    noisy_video = (1.0 - t) * video_clean + t * noise_video
    noisy_action = (
        (1.0 - timesteps[:, None, None]) * action_target
        + timesteps[:, None, None] * noise_action
    )
    target_video_velocity = noise_video - video_clean
    target_action_velocity = noise_action - action_target
    video_loss = F.smooth_l1_loss(
        flow_outputs["video_velocity"],
        target_video_velocity,
        beta=0.05,
    )
    action_loss = F.smooth_l1_loss(
        flow_outputs["action_velocity"],
        target_action_velocity,
        beta=0.05,
    )
    total = float(video_weight) * video_loss + float(action_weight) * action_loss
    return {
        "flow_loss": total,
        "video_flow_loss": video_loss.detach(),
        "action_flow_loss": action_loss.detach(),
        "noisy_video": noisy_video,
        "noisy_action": noisy_action,
    }


def planner_imitation_loss(
    planner_outputs: dict[str, torch.Tensor],
    action_target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    trajectories = planner_outputs["trajectories"]
    batch, modes = trajectories.shape[:2]
    target = action_target[:, None, :, :].expand_as(trajectories)
    distance = F.smooth_l1_loss(
        trajectories, target, reduction="none", beta=0.05
    ).mean(dim=(2, 3))
    best = distance.argmin(dim=1)
    best_trajectory_loss = distance[
        torch.arange(batch, device=distance.device), best
    ].mean()
    mode_logits = planner_outputs["mode_logits"]
    mode_target = torch.zeros_like(mode_logits)
    mode_target.scatter_(1, best[:, None], 1.0)
    mode_loss = F.cross_entropy(mode_logits, best)
    total = best_trajectory_loss + float(0.1) * mode_loss
    return {
        "planner_loss": total,
        "planner_regression_loss": best_trajectory_loss.detach(),
        "planner_mode_loss": mode_loss.detach(),
    }


def memory_alignment_loss(
    keys: torch.Tensor,
    values: torch.Tensor,
    temperature: float = 0.1,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    key_norm = F.normalize(keys, dim=-1)
    value_norm = F.normalize(values, dim=-1)
    logits = value_norm @ key_norm.T / max(float(temperature), 1e-6)
    labels = torch.arange(len(keys), device=keys.device)
    if mask is not None:
        valid = mask.to(keys.device).bool()
        logits = logits.masked_fill(~valid, float("-inf"))
    return 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.T, labels)
    )


def critic_loss(
    critic_outputs: dict[str, torch.Tensor],
    target_pdms: torch.Tensor,
    target_unsafe: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pdms_loss = F.smooth_l1_loss(
        critic_outputs["pdms"], target_pdms.float(), beta=0.05
    )
    total = pdms_loss
    metrics = {"critic_pdms_loss": pdms_loss.detach()}
    if target_unsafe is not None:
        unsafe_loss = F.binary_cross_entropy_with_logits(
            critic_outputs["unsafe_logits"], target_unsafe.float()
        )
        total = total + 0.5 * unsafe_loss
        metrics["critic_unsafe_loss"] = unsafe_loss.detach()
    metrics["critic_loss"] = total.detach()
    return total, metrics
