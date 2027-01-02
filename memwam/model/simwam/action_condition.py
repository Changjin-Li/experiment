"""Frozen SimWAM action conditioning with cached video keys and values."""

from __future__ import annotations

from dataclasses import dataclass

import torch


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
    video_tokens: torch.Tensor | None = None
    context_logit_bias: torch.Tensor | None = None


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
        video_tokens=video_pre["tokens"].detach(),
    )
