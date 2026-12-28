"""Stage-2 frozen SimWAM rollouts initialized from MAC-Flow prior states."""

from __future__ import annotations

from typing import Optional

import torch

from memwam.injection.action_memory import _action_schedule


@torch.no_grad()
def infer_action_from_state_batch(
    model,
    *,
    input_images: torch.Tensor,
    contexts: torch.Tensor,
    context_masks: torch.Tensor,
    action_state: torch.Tensor,
    start_sigma: float | torch.Tensor,
    proprios: Optional[torch.Tensor] = None,
    num_inference_steps: int = 16,
    tiled: bool = False,
    extra_context_tokens: Optional[torch.Tensor] = None,
    extra_context_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Continue action-only SimWAM denoising from a prior action state.

    ``start_sigma`` may be a scalar or a per-sample tensor ``[B]``.  Optional
    memory-prefix tokens are appended once to the conditioning context and stay
    fixed during denoising (conditioning prior, never per-step guidance).
    """
    model.eval()
    batch_size = int(input_images.shape[0])
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    if input_images.ndim == 3:
        input_images = input_images.unsqueeze(0)
    device = model.device
    dtype = model.torch_dtype
    input_images = input_images.to(device=device, dtype=dtype)
    first_frame_latents = torch.cat(
        [
            model._encode_input_image_latents_tensor(
                input_image=input_images[index : index + 1],
                tiled=tiled,
            )
            for index in range(batch_size)
        ],
        dim=0,
    )
    fuse_flag = bool(
        getattr(model.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    context = contexts.to(device=device, dtype=dtype)
    context_mask = context_masks.to(device=device, dtype=torch.bool)
    if context.ndim == 2:
        context = context.unsqueeze(0)
    if context_mask.ndim == 1:
        context_mask = context_mask.unsqueeze(0)
    if context.shape[0] != batch_size:
        raise ValueError(
            f"context batch {context.shape[0]} != input batch {batch_size}"
        )
    if proprios is not None:
        if proprios.ndim == 1:
            proprios = proprios.unsqueeze(0)
        context, context_mask = model._append_proprio_to_context(
            context=context,
            context_mask=context_mask,
            proprio=proprios.to(device=device, dtype=dtype),
        )
    latents_action = action_state.to(device=device, dtype=dtype)
    if latents_action.ndim == 2:
        latents_action = latents_action.unsqueeze(0)
    if tuple(latents_action.shape[:1]) != (batch_size,):
        raise ValueError(
            f"action state batch {latents_action.shape[0]} != input batch {batch_size}"
        )
    timestep_video = torch.zeros(
        (batch_size,), dtype=first_frame_latents.dtype, device=device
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
    action_horizon = int(latents_action.shape[1])
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=action_horizon,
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
    if extra_context_tokens is not None:
        tokens = extra_context_tokens.to(device=device, dtype=dtype)
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)
        if tokens.shape[0] != batch_size:
            raise ValueError(
                f"memory context batch {tokens.shape[0]} != input batch {batch_size}"
            )
        if tokens.shape[-1] != context.shape[-1]:
            raise ValueError(
                f"memory context dim {tokens.shape[-1]} != context dim {context.shape[-1]}"
            )
        context = torch.cat([context, tokens], dim=1)
        if extra_context_mask is None:
            extra_mask = torch.ones(
                (batch_size, tokens.shape[1]), dtype=torch.bool, device=device
            )
        else:
            extra_mask = extra_context_mask.to(device=device, dtype=torch.bool)
            if extra_mask.ndim == 1:
                extra_mask = extra_mask.unsqueeze(0)
            if extra_mask.shape[0] != batch_size:
                raise ValueError(
                    f"memory context mask batch {extra_mask.shape[0]} != {batch_size}"
                )
        context_mask = torch.cat([context_mask, extra_mask], dim=1)
    if torch.is_tensor(start_sigma):
        from memwam.injection.latent_init.rollout import sigma_schedule_from_scheduler

        _, timesteps, deltas = sigma_schedule_from_scheduler(
            model.infer_action_scheduler,
            start_sigma,
            int(num_inference_steps),
            batch_size,
            device,
            dtype,
        )
    else:
        _, timesteps, deltas, _ = _action_schedule(
            model, float(start_sigma), int(num_inference_steps), device, dtype
        )
    for step_index in range(timesteps.shape[0]):
        timestep_row = timesteps[step_index].to(
            device=device, dtype=latents_action.dtype
        )
        if timestep_row.numel() == 1:
            timestep_action = timestep_row.reshape(1).expand(batch_size)
        else:
            timestep_action = timestep_row.reshape(batch_size)
        delta_row = deltas[step_index].to(
            device=device, dtype=latents_action.dtype
        )
        if delta_row.numel() == 1:
            delta_row = delta_row.reshape(1).expand(batch_size)
        else:
            delta_row = delta_row.reshape(batch_size)
        pred_action = model._predict_action_noise_with_cache(
            latents_action=latents_action,
            timestep_action=timestep_action,
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        if model.action_prediction_type == "sample":
            pred_action = model._action_x_to_v(
                pred_action, latents_action, timestep_action
            )
        latents_action = model.infer_action_scheduler.step(
            pred_action,
            delta_row,
            latents_action,
        )
    return latents_action.detach().to(device="cpu", dtype=torch.float32)
