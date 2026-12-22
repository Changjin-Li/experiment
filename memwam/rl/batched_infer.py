"""Batched action-only SimWAM inference for faster full-split evaluation.

The single-sample helper in :mod:`memwam.injection.action_memory` keeps the video
K/V prefill and 20 action denoising steps under-utilised on a single GPU.  This
module runs the same math for a batch of independent scenes with one shared
video-DiT prefill and one action-expert forward per denoising step.
"""

from __future__ import annotations

from typing import Optional

import torch

from memwam.injection.action_memory import _action_schedule


@torch.no_grad()
def infer_action_batch(
    model,
    *,
    input_images: torch.Tensor,
    contexts: torch.Tensor,
    context_masks: torch.Tensor,
    proprios: Optional[torch.Tensor] = None,
    action_horizon: int,
    prior_norm: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    num_inference_steps: int = 20,
    seed: Optional[int] = None,
    rand_device: str = "cpu",
    tiled: bool = False,
) -> torch.Tensor:
    """Return ``[B, action_horizon, action_dim]`` ego-frame action latents."""
    model.eval()
    batch_size = int(input_images.shape[0])
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    if input_images.ndim == 3:
        input_images = input_images.unsqueeze(0)
    if input_images.ndim != 4 or input_images.shape[1] != 3:
        raise ValueError(
            f"input_images must be [B,3,H,W], got {tuple(input_images.shape)}"
        )
    device = model.device
    dtype = model.torch_dtype
    input_images = input_images.to(device=device, dtype=dtype)
    # The VAE encoder helper in the frozen model accepts one image at a time.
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
    if seed is None:
        noise = torch.randn(
            (batch_size, action_horizon, model.action_expert.action_dim),
            device=rand_device,
            dtype=torch.float32,
        )
    else:
        base_noise = torch.randn(
            (action_horizon, model.action_expert.action_dim),
            generator=torch.Generator(device=rand_device).manual_seed(int(seed)),
            device=rand_device,
            dtype=torch.float32,
        )
        noise = base_noise.unsqueeze(0).repeat(batch_size, 1, 1)
    latents_action = noise.to(device=device, dtype=dtype)
    if prior_norm is not None and beta is not None:
        prior = torch.as_tensor(prior_norm, device=device, dtype=torch.float32).reshape(
            batch_size, action_horizon, model.action_expert.action_dim
        )
        beta_tensor = torch.as_tensor(beta, device=device, dtype=torch.float32).reshape(
            batch_size, 1, 1
        )
        latents_action = (
            beta_tensor * prior + (1.0 - beta_tensor) * latents_action.float()
        ).to(dtype)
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
    _, timesteps, deltas, _ = _action_schedule(
        model, 1.0, int(num_inference_steps), device, dtype
    )
    for step_index in range(timesteps.shape[0]):
        timestep_action = (
            timesteps[step_index]
            .to(device=device, dtype=latents_action.dtype)
            .reshape(1)
            .expand(batch_size)
        )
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
            pred_action, deltas[step_index], latents_action
        )
    return latents_action.detach().to(device="cpu", dtype=torch.float32)
