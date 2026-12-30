"""Frozen SimWAM rollout initialized from memory-conditioned latent states."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from memwam.data.action_utils import sigma_schedule_from_scheduler


@dataclass
class SimWAMActionCondition:
    """Frozen video-cache conditioning shared by action rollout steps."""

    context: torch.Tensor
    context_mask: torch.Tensor
    video_kv_cache: list[dict[str, torch.Tensor]]
    attention_mask: torch.Tensor
    video_seq_len: int
    action_seq_len: int
    fuse_flag: bool


@torch.no_grad()
def build_action_condition(
    simwam,
    *,
    contexts: torch.Tensor,
    context_masks: torch.Tensor,
    input_images: torch.Tensor | None = None,
    first_frame_latents: torch.Tensor | None = None,
    proprios: torch.Tensor | None = None,
    action_horizon: int = 8,
    tiled: bool = False,
) -> SimWAMActionCondition:
    """Encode the condition frame and prefill the frozen video KV cache."""
    device = simwam.device
    dtype = simwam.torch_dtype
    if first_frame_latents is None:
        if input_images is None:
            raise ValueError(
                "either input_images or first_frame_latents is required"
            )
        if input_images.ndim == 3:
            input_images = input_images.unsqueeze(0)
        input_images = input_images.to(device=device, dtype=dtype)
        batch_size = int(input_images.shape[0])
        first_frame_latents = torch.cat(
            [
                simwam._encode_input_image_latents_tensor(
                    input_image=input_images[index : index + 1],
                    tiled=tiled,
                )
                for index in range(batch_size)
            ],
            dim=0,
        )
    else:
        first_frame_latents = first_frame_latents.to(
            device=device, dtype=dtype
        )
        batch_size = int(first_frame_latents.shape[0])
    context = contexts.to(device=device, dtype=dtype)
    context_mask = context_masks.to(device=device, dtype=torch.bool)
    if context.ndim == 2:
        context = context.unsqueeze(0)
    if context_mask.ndim == 1:
        context_mask = context_mask.unsqueeze(0)
    if context.shape[0] == 1 and batch_size > 1:
        context = context.expand(batch_size, -1, -1)
    if context_mask.shape[0] == 1 and batch_size > 1:
        context_mask = context_mask.expand(batch_size, -1)
    if context.shape[0] != batch_size:
        raise ValueError(
            f"context batch {context.shape[0]} != condition batch {batch_size}"
        )
    if proprios is not None:
        if proprios.ndim == 1:
            proprios = proprios.unsqueeze(0)
        context, context_mask = simwam._append_proprio_to_context(
            context=context,
            context_mask=context_mask,
            proprio=proprios.to(device=device, dtype=dtype),
        )
    fuse_flag = bool(
        getattr(simwam.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    timestep_video = torch.zeros(
        (batch_size,), dtype=first_frame_latents.dtype, device=device
    )
    video_pre = simwam.video_expert.pre_dit(
        x=first_frame_latents,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = simwam._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=int(action_horizon),
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_pre["tokens"].device,
    )
    video_kv_cache = simwam.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={
            "context": video_pre["context"],
            "mask": video_pre["context_mask"],
        },
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )
    return SimWAMActionCondition(
        context=context,
        context_mask=context_mask,
        video_kv_cache=video_kv_cache,
        attention_mask=attention_mask,
        video_seq_len=video_seq_len,
        action_seq_len=int(action_horizon),
        fuse_flag=fuse_flag,
    )


def memory_action_state(
    candidate: torch.Tensor,
    handoff_sigma: float | torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Interpolate a memory action prior with noise at handoff sigma."""
    sigma = handoff_sigma
    if torch.is_tensor(sigma):
        sigma = sigma.to(
            device=candidate.device, dtype=candidate.dtype
        ).reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(candidate.shape[0])
        sigma = sigma.view(
            (sigma.shape[0],) + (1,) * (candidate.ndim - 1)
        )
    else:
        sigma = float(sigma)
    return (1.0 - sigma) * candidate + sigma * noise.to(
        device=candidate.device, dtype=candidate.dtype
    )


def predict_action_output(
    simwam,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    condition: SimWAMActionCondition,
) -> torch.Tensor:
    """Run one frozen SimWAM action-expert step with cached video tokens."""
    action_pre = simwam.action_expert.pre_dit(
        action_tokens=latents_action,
        timestep=timestep_action,
        context=condition.context,
        context_mask=condition.context_mask,
    )
    tokens_out = simwam.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"],
        action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload={
            "context": action_pre["context"],
            "mask": action_pre["context_mask"],
        },
        video_kv_cache=condition.video_kv_cache,
        attention_mask=condition.attention_mask,
        video_seq_len=condition.video_seq_len,
    )
    return simwam.action_expert.post_dit(tokens_out, action_pre)


def action_clean_prediction(
    simwam,
    model_output: torch.Tensor,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
) -> torch.Tensor:
    """Convert a SimWAM action output into a clean action estimate."""
    if simwam.action_prediction_type == "sample":
        return model_output.float()
    sigma = (
        timestep_action.to(device=latents_action.device).float()
        / float(simwam.infer_action_scheduler.num_train_timesteps)
    )
    sigma = sigma.reshape(-1, *([1] * (latents_action.ndim - 1)))
    return latents_action.float() - sigma * model_output.float()


def rollout_action_latents(
    simwam,
    latents_action: torch.Tensor,
    start_sigma: float | torch.Tensor,
    num_inference_steps: int,
    condition: SimWAMActionCondition,
) -> torch.Tensor:
    """Continue frozen SimWAM action denoising from a memory state."""
    if int(num_inference_steps) <= 0:
        raise ValueError("num_inference_steps must be positive")
    device = simwam.device
    dtype = simwam.torch_dtype
    latents = latents_action.to(device=device, dtype=dtype)
    batch_size = int(latents.shape[0])
    _, timesteps, deltas = sigma_schedule_from_scheduler(
        simwam.infer_action_scheduler,
        start_sigma,
        int(num_inference_steps),
        batch_size,
        device,
        dtype,
    )
    for step_index in range(timesteps.shape[0]):
        timestep = timesteps[step_index].to(
            device=device, dtype=latents.dtype
        )
        model_output = predict_action_output(
            simwam, latents, timestep, condition
        )
        if simwam.action_prediction_type == "sample":
            model_output = simwam._action_x_to_v(
                model_output, latents, timestep
            )
        delta = deltas[step_index].to(
            device=device, dtype=latents.dtype
        )
        latents = simwam.infer_action_scheduler.step(
            model_output, delta, latents
        )
    return latents.float()


def memory_video_state(
    memory_latent: torch.Tensor,
    first_frame_latent: torch.Tensor,
    handoff_sigma: float | torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Interpolate memory video latents and pin the condition frame."""
    candidate = memory_latent.to(dtype=noise.dtype)
    first_frame = first_frame_latent.to(
        device=candidate.device, dtype=candidate.dtype
    )
    state = memory_action_state(candidate, handoff_sigma, noise)
    state = state.clone()
    state[:, :, 0:1] = first_frame[:, :, 0:1]
    return state


def _video_tokens_with_mot(simwam, video_pre: dict) -> torch.Tensor:
    """Run frozen video-expert tokens through self-attention and context."""
    motif = simwam.mot
    expert = motif.mixtures["video"]
    tokens = video_pre["tokens"]
    video_seq_len = int(tokens.shape[1])
    attention_mask = simwam.video_expert.build_video_to_video_mask(
        video_seq_len=video_seq_len,
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=tokens.device,
    )
    context_payload = {
        "context": video_pre["context"],
        "mask": video_pre["context_mask"],
    }
    x = tokens
    for layer_index in range(motif.num_layers):
        block = expert.blocks[layer_index]
        (
            q,
            k,
            v,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        ) = motif._build_expert_attention_io(
            expert=expert,
            block=block,
            x=x,
            freqs=video_pre["freqs"],
            t_mod=video_pre["t_mod"],
        )
        mixed = motif._mixed_attention(
            q_cat=q,
            k_cat=k,
            v_cat=v,
            attention_mask=attention_mask,
        )
        x = motif._apply_post_with_optional_checkpoint(
            block=block,
            residual_x=residual_x,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            use_gradient_checkpointing=use_gradient_checkpointing,
            mixed_slice=mixed,
            context_payload=context_payload,
        )
    return x


def predict_video_output(
    simwam,
    latents_video: torch.Tensor,
    timestep_video: torch.Tensor,
    contexts: torch.Tensor,
    context_masks: torch.Tensor,
    fuse_flag: bool,
) -> torch.Tensor:
    """Run one frozen SimWAM video-expert step for a video latent state."""
    video_pre = simwam.video_expert.pre_dit(
        x=latents_video,
        timestep=timestep_video,
        context=contexts,
        context_mask=context_masks,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    tokens_out = _video_tokens_with_mot(simwam, video_pre)
    return simwam.video_expert.post_dit(tokens_out, video_pre)


@torch.no_grad()
def rollout_video_latents_curve(
    simwam,
    latents_video: torch.Tensor,
    start_sigma: float | torch.Tensor,
    step_counts: list[int],
    contexts: torch.Tensor,
    context_masks: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """Continue frozen SimWAM video denoising and record requested steps."""
    steps = sorted({int(value) for value in step_counts})
    if not steps or steps[0] <= 0:
        raise ValueError("step_counts must contain positive integers")
    device = simwam.device
    dtype = simwam.torch_dtype
    latents = latents_video.to(device=device, dtype=dtype)
    batch_size = int(latents.shape[0])
    context = contexts.to(device=device, dtype=dtype)
    context_mask = context_masks.to(device=device, dtype=torch.bool)
    if context.ndim == 2:
        context = context.unsqueeze(0)
    if context_mask.ndim == 1:
        context_mask = context_mask.unsqueeze(0)
    if context.shape[0] == 1 and batch_size > 1:
        context = context.expand(batch_size, -1, -1)
    if context_mask.shape[0] == 1 and batch_size > 1:
        context_mask = context_mask.expand(batch_size, -1)
    fuse_flag = bool(
        getattr(simwam.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    _, timesteps, deltas = sigma_schedule_from_scheduler(
        simwam.infer_video_scheduler,
        start_sigma,
        int(steps[-1]),
        batch_size,
        device,
        dtype,
    )
    timeline: dict[int, torch.Tensor] = {}
    target_steps = set(steps)
    for step_index in range(timesteps.shape[0]):
        timestep = timesteps[step_index].to(
            device=device, dtype=latents.dtype
        )
        if timestep.numel() == 1:
            timestep = timestep.reshape(1).expand(batch_size)
        model_output = predict_video_output(
            simwam,
            latents,
            timestep,
            context,
            context_mask,
            fuse_flag,
        )
        delta = deltas[step_index].to(
            device=device, dtype=latents.dtype
        )
        latents = simwam.infer_video_scheduler.step(
            model_output, delta, latents
        )
        current = step_index + 1
        if current in target_steps:
            timeline[current] = latents.float()
    return timeline


@torch.no_grad()
def rollout_video_latents(
    simwam,
    latents_video: torch.Tensor,
    start_sigma: float | torch.Tensor,
    num_inference_steps: int,
    contexts: torch.Tensor,
    context_masks: torch.Tensor,
) -> torch.Tensor:
    """Continue frozen SimWAM video denoising from a memory state."""
    if int(num_inference_steps) <= 0:
        raise ValueError("num_inference_steps must be positive")
    timeline = rollout_video_latents_curve(
        simwam,
        latents_video,
        start_sigma,
        [int(num_inference_steps)],
        contexts,
        context_masks,
    )
    return timeline[int(num_inference_steps)]
