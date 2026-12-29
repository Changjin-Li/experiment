"""Stage-2 frozen SimWAM rollouts initialized from MAC-Flow prior states."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from memwam.memflow.action_utils import action_schedule, sigma_schedule_from_scheduler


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
        _, timesteps, deltas = sigma_schedule_from_scheduler(
            model.infer_action_scheduler,
            start_sigma,
            int(num_inference_steps),
            batch_size,
            device,
            dtype,
        )
    else:
        _, timesteps, deltas, _ = action_schedule(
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


def video_sigma_schedule(
    model,
    start_sigma,
    steps: int,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample video ``(sigmas, timesteps, deltas)`` of shape [steps, batch]."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    scheduler = model.infer_video_scheduler
    shift = float(scheduler.shift)
    if isinstance(start_sigma, torch.Tensor):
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


def predict_video_velocity(
    model,
    latents: torch.Tensor,
    sigma: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
) -> torch.Tensor:
    """One differentiable velocity prediction of the frozen video DiT."""
    video_expert = model.video_expert
    mot = model.mot
    if not torch.is_tensor(sigma):
        sigma = torch.full(
            (latents.shape[0],),
            float(sigma),
            device=latents.device,
            dtype=torch.float32,
        )
    sigma = sigma.to(device=latents.device, dtype=torch.float32).reshape(-1)
    if sigma.numel() == 1 and latents.shape[0] > 1:
        sigma = sigma.expand(latents.shape[0])
    timestep = (
        sigma * float(model.infer_video_scheduler.num_train_timesteps)
    ).to(device=latents.device, dtype=latents.dtype)
    pre = video_expert.pre_dit(
        x=latents,
        timestep=timestep,
        context=context,
        context_mask=context_mask,
        fuse_vae_embedding_in_latents=True,
    )
    tokens = pre["tokens"]
    seq_len = int(tokens.shape[1])
    mask = video_expert.build_video_to_video_mask(
        seq_len, int(pre["meta"]["tokens_per_frame"]), tokens.device
    )
    for layer_idx in range(mot.num_layers):
        block = video_expert.blocks[layer_idx]
        q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = (
            mot._build_expert_attention_io(
                video_expert, block, tokens, pre["freqs"], pre["t_mod"]
            )
        )
        mixed = mot._mixed_attention(
            q_cat=q, k_cat=k, v_cat=v, attention_mask=mask
        )
        tokens = mot._apply_post_with_optional_checkpoint(
            block=block,
            residual_x=residual_x,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            use_gradient_checkpointing=use_gc,
            mixed_slice=mixed,
            context_payload={
                "context": pre["context"],
                "mask": pre["context_mask"],
            },
        )
    return video_expert.post_dit(tokens, pre)


def denoise_video_from_state(
    model,
    latents: torch.Tensor,
    start_sigma,
    steps: int,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    first_frame: torch.Tensor,
    after_step: Optional[
        Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
    ] = None,
    velocity_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = None,
) -> torch.Tensor:
    """Run ``steps`` Euler steps from ``start_sigma`` and pin frame 0."""
    batch = int(latents.shape[0])
    latents = latents.clone()
    latents[:, :, 0:1] = first_frame
    sigmas, _, deltas = video_sigma_schedule(
        model, start_sigma, steps, batch, latents.device, torch.float32
    )
    for index in range(steps):
        sigma = sigmas[index].to(device=latents.device, dtype=torch.float32)
        if velocity_fn is None:
            velocity = predict_video_velocity(
                model, latents, sigma, context, context_mask
            )
        else:
            velocity = velocity_fn(latents, sigma)
        latents = model.infer_video_scheduler.step(
            velocity,
            deltas[index].to(device=latents.device, dtype=latents.dtype),
            latents,
        )
        latents = latents.clone()
        latents[:, :, 0:1] = first_frame
        if after_step is not None:
            sigma_after = sigma + deltas[index].to(
                device=latents.device, dtype=torch.float32
            )
            latents = after_step(latents, sigma_after, index)
            latents = latents.clone()
            latents[:, :, 0:1] = first_frame
    return latents
