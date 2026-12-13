"""Two-layer KV memory for the frozen SimWAM video world model.

The host runs SimWAM with ``mot_attention_mask_mode="isolated"``: video tokens
never attend to action tokens.  Therefore the video branch of ``infer_joint`` can
be replayed on its own, which is what this module does.  Replaying it ourselves
lets us concatenate extra K/V pairs into every video self-attention layer without
touching the frozen weights or the third-party source.

Two memory sources share the same machinery:

* **current-episode** - K/V prefilled from a prefix chunk already generated in
  this rollout (a rolling cache);
* **historical** - K/V prefilled from a chunk retrieved from another episode.

Both caches are produced by the same frozen video DiT at a fixed clean timestep,
so the only new degree of freedom is a scalar relevance gate per memory layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch


@dataclass
class VideoKV:
    """Per-layer video K/V cache plus a scalar relevance gate."""

    layers: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    gate: float = 1.0
    tag: str = ""

    def to(self, device: torch.device) -> "VideoKV":
        self.layers = [
            {name: tensor.to(device) for name, tensor in layer.items()}
            for layer in self.layers
        ]
        return self

    @property
    def n_tokens(self) -> int:
        return int(self.layers[0]["k"].shape[1]) if self.layers else 0


@torch.no_grad()
def prefill_video_kv(
    model,
    latents: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    timestep_value: float = 0.0,
) -> VideoKV:
    """Run a clean latent chunk through the frozen video DiT and cache K/V.

    Args:
        model: loaded ``SimWAM`` instance (frozen).
        latents: clean memory chunk, shape [1, C, T, h, w] in VAE latent space.
        context / context_mask: same condition used for the current rollout.
        timestep_value: timestep used to evaluate the memory chunk (0 = clean).

    Returns:
        ``VideoKV`` with one ``{"k","v"}`` entry per video DiT layer.
    """
    ve = model.video_expert
    mot = model.mot
    timestep = torch.full(
        (latents.shape[0],), float(timestep_value), device=latents.device, dtype=latents.dtype
    )
    pre = ve.pre_dit(
        x=latents,
        timestep=timestep,
        context=context,
        context_mask=context_mask,
        fuse_vae_embedding_in_latents=True,
    )
    seq_len = int(pre["tokens"].shape[1])
    mask = ve.build_video_to_video_mask(
        seq_len, int(pre["meta"]["tokens_per_frame"]), pre["tokens"].device
    )
    x = pre["tokens"]
    layers: List[Dict[str, torch.Tensor]] = []
    for layer_idx in range(mot.num_layers):
        block = ve.blocks[layer_idx]
        q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = (
            mot._build_expert_attention_io(ve, block, x, pre["freqs"], pre["t_mod"])
        )
        mixed = mot._mixed_attention(q, k, v, mask)
        x = mot._apply_post_with_optional_checkpoint(
            block=block,
            residual_x=residual_x,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            use_gradient_checkpointing=use_gc,
            mixed_slice=mixed,
            context_payload={"context": pre["context"], "mask": pre["context_mask"]},
        )
        layers.append({"k": k.detach(), "v": v.detach()})
    return VideoKV(layers=layers, gate=1.0)


def encode_clip_latents(
    model,
    frames: Sequence[torch.Tensor],
    num_frames: int,
) -> torch.Tensor:
    """VAE-encode a memory clip from preprocessed frames [3, H, W] to [1, C, T, h, w]."""
    tensors = list(frames)
    while len(tensors) < num_frames:
        tensors.append(tensors[-1])
    video = torch.stack(tensors[:num_frames], dim=1)
    video = video.to(device=getattr(model, "device", video.device), dtype=getattr(model, "torch_dtype", video.dtype))
    with torch.no_grad():
        latent = model._encode_video_latents([video])
    if isinstance(latent, list):
        latent = latent[0]
    if latent.ndim == 4:
        latent = latent.unsqueeze(0)
    return latent.to(dtype=torch.bfloat16)


def prefill_memory_batch(
    model,
    clips: Sequence[torch.Tensor],
    context: torch.Tensor,
    context_mask: torch.Tensor,
) -> List[Dict[str, torch.Tensor]]:
    """Prefill one memory clip per sample and stack the K/V along the batch axis.

    ``clips[i]`` is a clean latent chunk [1, C, T, h, w]; the returned list has
    one ``{"k", "v"}`` entry per video DiT layer with shape [B, S, D].
    """
    stacks = []
    for index in range(len(clips)):
        cached = prefill_video_kv(
            model, clips[index], context[index : index + 1], context_mask[index : index + 1]
        )
        stacks.append(cached.layers)
    return [
        {
            "k": torch.cat([layers[layer]["k"] for layers in stacks], dim=0),
            "v": torch.cat([layers[layer]["v"] for layers in stacks], dim=0),
        }
        for layer in range(len(stacks[0]))
    ]


@torch.no_grad()
def denoise_video(
    model,
    first_frame_latents: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    memory: Optional[Sequence[VideoKV]] = None,
    context_latents: Optional[torch.Tensor] = None,
    num_inference_steps: int = 10,
    seed: int = 0,
    rand_device: str = "cpu",
    sigma_shift: Optional[float] = None,
    return_latents: bool = False,
):
    """Video-only denoising loop, optionally attending to memory K/V.

    Mirrors the video branch of ``SimWAM.infer_joint`` (isolated attention mode)
    and appends gated memory K/V to every self-attention layer.

    ``context_latents`` is the earlier visit's clip ``[1, C, T, h, w]`` in VAE
    latent space. It is prefilled once at timestep 0 and appended as *fixed*
    context columns, so every generated frame attends the remembered clip but the
    clip itself is never updated. The memory frames cannot be prepended as extra
    latents: ``pre_dit`` hardcodes timestep 0 and the VAE-embedding fusion to
    latent frame 0, which must stay the current observation.
    """
    ve = model.video_expert
    mot = model.mot
    vae = model.vae
    device = first_frame_latents.device
    dtype = first_frame_latents.dtype

    latent_t = (num_frames - 1) // vae.temporal_downsample_factor + 1
    latent_h = height // vae.upsampling_factor
    latent_w = width // vae.upsampling_factor

    generator = torch.Generator(device=rand_device).manual_seed(seed)
    latents = torch.randn(
        (1, vae.model.z_dim, latent_t, latent_h, latent_w),
        generator=generator,
        device=rand_device,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    latents[:, :, 0:1] = first_frame_latents.clone()

    active_memory = [m for m in (memory or []) if m is not None and m.gate > 0.0]
    if context_latents is not None:
        active_memory = active_memory + [
            prefill_video_kv(model, context_latents, context, context_mask)
        ]
    timesteps, deltas = model.infer_video_scheduler.build_inference_schedule(
        num_inference_steps=num_inference_steps,
        device=device,
        dtype=latents.dtype,
        shift_override=sigma_shift,
    )
    for step_t, step_delta in zip(timesteps, deltas):
        timestep = step_t.unsqueeze(0).to(dtype=dtype, device=device)
        pre = ve.pre_dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
        )
        x = pre["tokens"]
        seq_len = int(x.shape[1])
        mask = ve.build_video_to_video_mask(
            seq_len, int(pre["meta"]["tokens_per_frame"]), x.device
        )
        for layer_idx in range(mot.num_layers):
            block = ve.blocks[layer_idx]
            q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = (
                mot._build_expert_attention_io(ve, block, x, pre["freqs"], pre["t_mod"])
            )
            if active_memory:
                keys = [k] + [m.layers[layer_idx]["k"].to(device) * m.gate for m in active_memory]
                values = [v] + [m.layers[layer_idx]["v"].to(device) * m.gate for m in active_memory]
                k_all = torch.cat(keys, dim=1)
                v_all = torch.cat(values, dim=1)
                mem_len = sum(int(m.layers[layer_idx]["k"].shape[1]) for m in active_memory)
                mem_mask = torch.ones(
                    (seq_len, mem_len), dtype=torch.bool, device=device
                )
                mask_all = torch.cat([mask, mem_mask], dim=1)
            else:
                k_all, v_all, mask_all = k, v, mask
            mixed = mot._mixed_attention(
                q_cat=q, k_cat=k_all, v_cat=v_all, attention_mask=mask_all
            )
            x = mot._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gc,
                mixed_slice=mixed,
                context_payload={"context": pre["context"], "mask": pre["context_mask"]},
            )
        pred = ve.post_dit(x, pre)
        latents = model.infer_video_scheduler.step(pred, step_delta, latents)
        latents[:, :, 0:1] = first_frame_latents.clone()

    if return_latents:
        return latents
    return model._decode_latents(latents)
