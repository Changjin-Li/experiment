"""Video rollout of the frozen world model from an arbitrary noise level.

The base model always starts at ``sigma = 1`` (pure noise).  Memory initialisation
starts at ``sigma = 1 - lambda < 1`` from a state that already contains the
remembered clip, so the schedule has to be rebuilt rather than reused: the
inference grid is expressed in the scheduler's own ``u`` parametrisation
(``sigma = shift * u / (1 + (shift - 1) * u)``) and re-parameterised between
``u(start_sigma)`` and 0.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch


def sigma_schedule(
    model,
    start_sigma: float,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sigmas, timesteps, deltas)`` for ``steps`` Euler steps to zero.

    ``sigmas[i]`` is the noise level entering step ``i`` and ``timesteps[i]`` the
    value the frozen model expects (``sigma * 1000``).  ``start_sigma = 1``
    reproduces the scheduler's own inference grid, so the memory path and the base
    path share one integrator and differ only in where they start.
    """
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    scheduler = model.infer_video_scheduler
    shift = float(scheduler.shift)
    sigma0 = float(min(max(start_sigma, 1e-3), 1.0))
    u0 = sigma0 / (shift - (shift - 1.0) * sigma0)
    u = torch.linspace(u0, 0.0, steps + 1, device=device, dtype=torch.float32)
    sigma = shift * u / (1.0 + (shift - 1.0) * u)
    timesteps = sigma[:-1] * float(scheduler.num_train_timesteps)
    deltas = sigma[1:] - sigma[:-1]
    return sigma[:-1].to(dtype), timesteps.to(dtype), deltas.to(dtype)


def predict_velocity(
    model,
    latents: torch.Tensor,
    sigma: float,
    context: torch.Tensor,
    context_mask: torch.Tensor,
) -> torch.Tensor:
    """One differentiable forward pass of the frozen video DiT.

    Returns the flow velocity ``v = eps - z0``.  The timestep is built from
    ``sigma`` without a gradient: the gate is trained through the *state*, which
    carries the same information, and differentiating through the sinusoidal
    timestep embedding adds noise at bf16 for no benefit.
    """
    ve = model.video_expert
    mot = model.mot
    timestep = torch.full(
        (latents.shape[0],),
        float(sigma) * float(model.infer_video_scheduler.num_train_timesteps),
        device=latents.device,
        dtype=latents.dtype,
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
            mot._build_expert_attention_io(ve, block, tokens, pre["freqs"], pre["t_mod"])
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
            context_payload={"context": pre["context"], "mask": pre["context_mask"]},
        )
    return ve.post_dit(tokens, pre)


def memory_guidance(
    memory: torch.Tensor, noise: torch.Tensor, weight: float
) -> Callable[[torch.Tensor, float, int], torch.Tensor]:
    """After-step correction that re-applies the memory prior at every Euler step.

    The same mixing rule as the start state, ``lambda * memory + (1 - lambda) *
    noise``, but expressed at the *current* noise level and applied to the state
    the integrator is holding, ``x <- x + weight * ((1 - sigma) m + sigma eps - x)``.
    A start state at ``sigma = 1 - lambda`` is largely overwritten by four Euler
    steps; re-applying it keeps the prior alive to the end of the schedule, which
    is where the measured gain is (see ``docs/RF-WM-Implementation.md``).
    """
    def correction(
        latents: torch.Tensor, sigma_after: float, _index: int
    ) -> torch.Tensor:
        target = (1.0 - sigma_after) * memory + sigma_after * noise
        return latents + weight * (target - latents)

    return correction


def denoise_video(
    model,
    latents: torch.Tensor,
    start_sigma: float,
    steps: int,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    first_frame: torch.Tensor,
    after_step: Optional[Callable[[torch.Tensor, float, int], torch.Tensor]] = None,
) -> torch.Tensor:
    """Run ``steps`` Euler steps from ``start_sigma`` and pin frame 0 every step.

    ``after_step(state, sigma_after, index)`` may rewrite the state after each
    step; it is how the rollout is pulled toward a known future (or toward the
    remembered clip) during the *whole* trajectory instead of only at the start.
    """
    sigmas, _, deltas = sigma_schedule(
        model, start_sigma, steps, latents.device, latents.dtype
    )
    for index, (sigma, delta) in enumerate(zip(sigmas, deltas)):
        velocity = predict_velocity(model, latents, float(sigma), context, context_mask)
        latents = model.infer_video_scheduler.step(velocity, delta, latents)
        latents = latents.clone()
        latents[:, :, 0:1] = first_frame
        if after_step is not None:
            latents = after_step(latents, float(sigmas[index] + delta), index)
            latents = latents.clone()
            latents[:, :, 0:1] = first_frame
    return latents
