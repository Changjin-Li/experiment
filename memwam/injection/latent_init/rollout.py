"""Rollout helpers for memory-initialized video/action latents."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from memwam.injection.rollout import denoise_from_state
from memwam.injection.spectral import apply_band_filter, radial_band_masks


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
        raise ValueError(f"start_sigma has {sigma0.numel()} values for batch {batch}")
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


def video_spectral_guidance(
    outputs: dict[str, torch.Tensor],
    noise: torch.Tensor,
    *,
    sigma_stop: float = 0.0,
    use_guidance: bool = True,
) -> Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]:
    """Build the optional per-step spectral guidance callback."""
    prior = outputs["video_prior"]
    beta = outputs["video_beta"].float()
    reliability = outputs["video_reliability"].float().unsqueeze(1)
    gains = outputs["video_band_gains"].float()
    gain_map = outputs.get("video_gain_map")
    masks = radial_band_masks(
        int(prior.shape[-2]),
        int(prior.shape[-1]),
        int(gains.shape[1]),
        prior.device,
    )
    if gain_map is not None:
        effective_gains = gain_map.float() * beta.view(-1, 1, 1, 1, 1)
    else:
        effective_gains = gains * beta.view(-1, 1, 1)

    def after_step(
        latents: torch.Tensor, sigma_after: torch.Tensor, _: int
    ) -> torch.Tensor:
        if not use_guidance:
            return latents
        active = (sigma_after > float(sigma_stop)).to(latents.dtype)
        sigma_view = sigma_after.to(device=latents.device, dtype=latents.dtype).view(
            -1, 1, 1, 1, 1
        )
        target = (1.0 - sigma_view) * prior.to(dtype=latents.dtype) + sigma_view * noise.to(
            dtype=latents.dtype
        )
        difference = (target - latents).float() * reliability.to(
            device=latents.device, dtype=latents.dtype
        ).float()
        filtered = apply_band_filter(
            difference,
            effective_gains.to(device=latents.device),
            masks=masks.to(device=latents.device),
        ).to(dtype=latents.dtype)
        active_view = active.to(device=latents.device).view(-1, 1, 1, 1, 1)
        return latents + active_view * filtered

    return after_step


def prefill_action_video_context(
    model,
    first_frame_latents: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    action_horizon: int,
) -> dict:
    """Build the frozen video prefill KV cache for action-only rollout."""
    fuse_flag = bool(
        getattr(model.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    timestep_video = torch.zeros(
        (first_frame_latents.shape[0],),
        dtype=first_frame_latents.dtype,
        device=first_frame_latents.device,
    )
    video_pre = model.video_expert.pre_dit(
        x=first_frame_latents,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=int(action_horizon),
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_pre["tokens"].device,
    )
    video_kv_cache = model.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={
            "context": video_pre["context"],
            "mask": video_pre["context_mask"],
        },
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )
    return {
        "video_kv_cache": video_kv_cache,
        "attention_mask": attention_mask,
        "video_seq_len": video_seq_len,
    }


def denoise_action_from_state(
    model,
    latents_action: torch.Tensor,
    start_sigma,
    steps: int,
    context: Optional[torch.Tensor] = None,
    context_mask: Optional[torch.Tensor] = None,
    video_context: Optional[dict] = None,
    velocity_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    after_step: Optional[Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]] = None,
) -> torch.Tensor:
    """Run ``steps`` Euler action-denoising steps from a memory initial state."""
    batch = int(latents_action.shape[0])
    sigmas, timesteps, deltas = sigma_schedule_from_scheduler(
        model.infer_action_scheduler,
        start_sigma,
        steps,
        batch,
        latents_action.device,
        torch.float32,
    )
    latents_action = latents_action.clone()
    for index in range(int(steps)):
        sigma = sigmas[index].to(device=latents_action.device, dtype=torch.float32)
        if velocity_fn is not None:
            velocity = velocity_fn(latents_action, sigma)
        else:
            if video_context is None or context is None or context_mask is None:
                raise ValueError(
                    "model rollout requires context, context_mask and video_context"
                )
            timestep = timesteps[index].to(
                device=latents_action.device, dtype=latents_action.dtype
            )
            velocity = model._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_context["video_kv_cache"],
                attention_mask=video_context["attention_mask"],
                video_seq_len=int(video_context["video_seq_len"]),
            )
            if model.action_prediction_type == "sample":
                velocity = model._action_x_to_v(velocity, latents_action, timestep)
        latents_action = model.infer_action_scheduler.step(
            velocity,
            deltas[index].to(device=latents_action.device, dtype=latents_action.dtype),
            latents_action,
        )
        if after_step is not None:
            sigma_after = sigmas[index] + deltas[index].to(
                device=latents_action.device, dtype=torch.float32
            )
            latents_action = after_step(latents_action, sigma_after, index)
    return latents_action


def joint_memory_conditioned_rollout(
    model,
    initializer,
    *,
    video_memory: torch.Tensor,
    current_latent: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    first_frame_latents: torch.Tensor,
    action_prior_norm: torch.Tensor,
    action_anchor_norm: torch.Tensor,
    video_reliability: Optional[torch.Tensor] = None,
    video_variance: Optional[torch.Tensor] = None,
    video_band_precision: Optional[torch.Tensor] = None,
    retime: Optional[torch.Tensor] = None,
    retime_frames: int = 9,
    frame_confidence: Optional[torch.Tensor] = None,
    action_weights: Optional[torch.Tensor] = None,
    action_precision: Optional[torch.Tensor] = None,
    behavior: Optional[torch.Tensor] = None,
    active: Optional[torch.Tensor] = None,
    noise_video: Optional[torch.Tensor] = None,
    noise_action: Optional[torch.Tensor] = None,
    num_inference_steps: int = 20,
    velocity_fn_video: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    velocity_fn_action: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    guidance_enabled: bool = True,
    sigma_stop: float = 0.0,
) -> dict:
    """Initialize both branches with coupled memory and co-denoise them.

    ``model`` is the frozen SimWAM model (batch size one in the official
    inference path).  For unit tests or ablations ``velocity_fn_video`` and
    ``velocity_fn_action`` can be provided to bypass the DiT forwards while
    keeping the same schedules and initialization states.
    """
    initialization = initializer.initialize(
        video_memory=video_memory,
        current_latent=current_latent,
        context=context,
        action_prior_norm=action_prior_norm,
        action_anchor_norm=action_anchor_norm,
        video_reliability=video_reliability,
        video_variance=video_variance,
        video_band_precision=video_band_precision,
        retime=retime,
        retime_frames=retime_frames,
        frame_confidence=frame_confidence,
        action_weights=action_weights,
        action_precision=action_precision,
        behavior=behavior,
        active=active,
        noise_video=noise_video,
        noise_action=noise_action,
    )
    outputs = initialization["outputs"]
    latents_video = initialization["video_state"].to(dtype=first_frame_latents.dtype)
    latents_action = initialization["action_state"].to(dtype=first_frame_latents.dtype)
    latents_video = latents_video.clone()
    latents_video[:, :, 0:1] = first_frame_latents
    batch = int(latents_video.shape[0])
    steps = int(num_inference_steps)
    sigmas_video, timesteps_video, deltas_video = sigma_schedule_from_scheduler(
        model.infer_video_scheduler,
        outputs["video_sigma0"].detach(),
        steps,
        batch,
        latents_video.device,
        torch.float32,
    )
    sigmas_action, timesteps_action, deltas_action = sigma_schedule_from_scheduler(
        model.infer_action_scheduler,
        outputs["action_sigma0"].detach(),
        steps,
        batch,
        latents_video.device,
        torch.float32,
    )
    after_step = (
        video_spectral_guidance(
            outputs,
            initialization["noise_video"],
            sigma_stop=sigma_stop,
            use_guidance=guidance_enabled,
        )
        if guidance_enabled
        else None
    )
    fuse_flag = bool(
        getattr(model.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    for index in range(steps):
        timestep_video = timesteps_video[index].to(
            device=latents_video.device, dtype=latents_video.dtype
        )
        timestep_action = timesteps_action[index].to(
            device=latents_action.device, dtype=latents_action.dtype
        )
        if velocity_fn_video is not None or velocity_fn_action is not None:
            if velocity_fn_video is None or velocity_fn_action is None:
                raise ValueError(
                    "provide both video and action velocity callbacks for test rollout"
                )
            pred_video = velocity_fn_video(latents_video, sigmas_video[index])
            pred_action = velocity_fn_action(latents_action, sigmas_action[index])
        else:
            pred_video, pred_action = model._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=None,
            )
            if getattr(model, "action_prediction_type", "velocity") == "sample":
                pred_action = model._action_x_to_v(
                    pred_action, latents_action, timestep_action
                )
        latents_video = model.infer_video_scheduler.step(
            pred_video,
            deltas_video[index].to(
                device=latents_video.device, dtype=latents_video.dtype
            ),
            latents_video,
        )
        latents_action = model.infer_action_scheduler.step(
            pred_action,
            deltas_action[index].to(
                device=latents_action.device, dtype=latents_action.dtype
            ),
            latents_action,
        )
        latents_video = latents_video.clone()
        latents_video[:, :, 0:1] = first_frame_latents
        if after_step is not None:
            sigma_after = sigmas_video[index] + deltas_video[index].to(
                device=latents_video.device, dtype=torch.float32
            )
            latents_video = after_step(latents_video, sigma_after, index)
            latents_video = latents_video.clone()
            latents_video[:, :, 0:1] = first_frame_latents
    return {
        "latents_video": latents_video,
        "latents_action": latents_action,
        "initialization": outputs,
        "video_state": initialization["video_state"],
        "action_state": initialization["action_state"],
        "video_initialization": initialization,
    }


__all__ = [
    "denoise_action_from_state",
    "denoise_from_state",
    "joint_memory_conditioned_rollout",
    "prefill_action_video_context",
    "sigma_schedule_from_scheduler",
    "video_spectral_guidance",
]
