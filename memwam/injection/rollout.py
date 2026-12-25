"""Frozen SimWAM video rollout and memory-conditioned injection pipeline."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from memwam.injection.adapter import SpectralMemoryAdapter
from memwam.injection.spectral import apply_band_filter, radial_band_masks


def sigma_schedule(
    model,
    start_sigma,
    steps: int,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample ``(sigmas, timesteps, deltas)`` of shape ``[steps, batch]``."""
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


def predict_velocity(
    model,
    latents: torch.Tensor,
    sigma: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
) -> torch.Tensor:
    """One differentiable velocity prediction of the frozen video DiT."""
    ve = model.video_expert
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
    timestep = (sigma * float(model.infer_video_scheduler.num_train_timesteps)).to(
        device=latents.device, dtype=latents.dtype
    )
    pre = ve.pre_dit(
        x=latents,
        timestep=timestep,
        context=context,
        context_mask=context_mask,
        fuse_vae_embedding_in_latents=True,
    )
    tokens = pre["tokens"]
    seq_len = int(tokens.shape[1])
    mask = ve.build_video_to_video_mask(
        seq_len, int(pre["meta"]["tokens_per_frame"]), tokens.device
    )
    for layer_idx in range(mot.num_layers):
        block = ve.blocks[layer_idx]
        q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = (
            mot._build_expert_attention_io(
                ve, block, tokens, pre["freqs"], pre["t_mod"]
            )
        )
        mixed = mot._mixed_attention(q_cat=q, k_cat=k, v_cat=v, attention_mask=mask)
        tokens = mot._apply_post_with_optional_checkpoint(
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
    return ve.post_dit(tokens, pre)


def denoise_from_state(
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
    velocity_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """Run ``steps`` Euler steps from ``start_sigma`` and pin frame 0."""
    batch = int(latents.shape[0])
    latents = latents.clone()
    latents[:, :, 0:1] = first_frame
    sigmas, _, deltas = sigma_schedule(
        model, start_sigma, steps, batch, latents.device, torch.float32
    )
    for index in range(steps):
        sigma = sigmas[index].to(device=latents.device, dtype=torch.float32)
        if velocity_fn is None:
            velocity = predict_velocity(model, latents, sigma, context, context_mask)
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


def memory_conditioned_rollout(
    model,
    adapter: SpectralMemoryAdapter,
    memory: torch.Tensor,
    current: torch.Tensor,
    context_features: torch.Tensor,
    noise: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    steps: int,
    *,
    retime: Optional[torch.Tensor] = None,
    retime_frames: int = 9,
    frame_confidence: Optional[torch.Tensor] = None,
    memory_reliability: Optional[torch.Tensor] = None,
    memory_variance: Optional[torch.Tensor] = None,
    memory_band_precision: Optional[torch.Tensor] = None,
    use_guidance: bool = True,
    sigma_stop: float = 0.0,
    velocity_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Memory-conditioned initialization plus optional spectral guidance."""
    dtype = noise.dtype
    encoded = adapter(
        memory,
        current,
        context_features,
        retime=retime,
        retime_frames=retime_frames,
        frame_confidence=frame_confidence,
        memory_reliability=memory_reliability,
        memory_variance=memory_variance,
        memory_band_precision=memory_band_precision,
    )
    memory_prior = encoded["memory_prior"]
    band_gains = encoded["band_gains"]
    band_gain_map = encoded.get("band_gain_map")
    beta = encoded["beta"]
    reliability = encoded.get("memory_reliability")
    reliability_map = None
    if reliability is not None:
        reliability_map = reliability.to(
            device=noise.device, dtype=torch.float32
        ).unsqueeze(1)
    initial_state = adapter.make_initial_state(
        memory_prior, noise, beta, current, reliability=reliability
    ).to(dtype)
    start_sigma = encoded["sigma0"].to(device=noise.device, dtype=torch.float32)
    masks = radial_band_masks(
        int(memory.shape[-2]),
        int(memory.shape[-1]),
        int(band_gains.shape[1]),
        noise.device,
    )
    prior_cast = memory_prior.to(dtype)
    noise_cast = noise.to(dtype)
    # Both the initialization and the per-step guidance are scaled by the same
    # learned confidence beta so that beta=0 is an exact base-model fallback.
    if band_gain_map is not None:
        effective_gains = band_gain_map.float() * beta.float().view(-1, 1, 1, 1, 1)
    else:
        effective_gains = band_gains.float() * beta.float().view(-1, 1, 1)

    def after_step(
        latents: torch.Tensor, sigma_after: torch.Tensor, _: int
    ) -> torch.Tensor:
        if not use_guidance:
            return latents
        active = (sigma_after > float(sigma_stop)).to(latents.dtype)
        sigma_view = sigma_after.to(latents.dtype).view(-1, 1, 1, 1, 1)
        target = (1.0 - sigma_view) * prior_cast + sigma_view * noise_cast
        difference = (target - latents).float()
        if reliability_map is not None:
            difference = difference * reliability_map.to(difference.dtype)
        filtered = apply_band_filter(difference, effective_gains, masks=masks)
        filtered = filtered.to(latents.dtype)
        active_view = active.view(-1, 1, 1, 1, 1)
        return latents + active_view * filtered

    latents = denoise_from_state(
        model,
        initial_state,
        start_sigma,
        steps,
        context,
        context_mask,
        current.to(dtype),
        after_step=after_step,
        velocity_fn=velocity_fn,
    )
    return {
        "latents": latents,
        "memory_prior": memory_prior,
        "memory_anchored": encoded["memory_anchored"],
        "delta": encoded["delta"],
        "band_gains": band_gains,
        "band_gain_map": band_gain_map,
        "beta": beta,
        "sigma0": encoded["sigma0"],
        "initial_state": initial_state,
    }
