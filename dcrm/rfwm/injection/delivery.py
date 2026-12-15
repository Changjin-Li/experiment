"""Shared delivery of a remembered clip into the frozen video rollout.

Gate label generation, gate training and every evaluation path call this module,
so the strength ``lambda`` predicted by the gate always meets the same operator
it was calibrated against:

* per-step guidance after each Euler step, ``x <- x + w (target(sigma) - x)``
  with ``target(sigma) = (1 - sigma) memory + sigma noise``;
* ``lambda`` is the total memory retention of the guided steps, not the weight
  of each step.  With ``K`` active steps the per-step weight is
  ``1 - (1 - lambda) ** (1 / K)`` (the previous constant-per-step rule used
  ``lambda`` at every step, reaching ``1 - (1 - lambda) ** T`` -- about 0.8 at
  lambda=0.33 over four steps);
* guidance can be switched off once ``sigma_after <= sigma_stop``; a negative
  threshold (the default) disables the cutoff and keeps every step active.  With
  four Euler steps the final step carries most of the denoising, so cutting it
  leaves almost no memory effect; budgeting across all steps keeps the final
  pull small instead of overwriting the finished sample;
* ``lambda = 0`` is an exact no-op, which lets the gate abstain.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from dcrm.rollout.video import denoise_video, sigma_schedule

SCHEDULES = ("budget", "constant")


def _strength_vector(strength, batch: int, device: torch.device) -> torch.Tensor:
    if isinstance(strength, torch.Tensor):
        values = strength.to(device=device, dtype=torch.float32).reshape(-1)
        if values.numel() == 1 and batch > 1:
            values = values.expand(batch)
    else:
        values = torch.full((batch,), float(strength), device=device, dtype=torch.float32)
    if values.numel() != batch:
        raise ValueError(f"strength has {values.numel()} values for batch {batch}")
    if bool((values < 0).any() or (values > 1).any()):
        raise ValueError("memory strength must lie in [0, 1]")
    return values


def guidance_weights(
    strength,
    sigma_after: Sequence[float],
    *,
    batch: int = 1,
    device: Optional[torch.device] = None,
    schedule: str = "budget",
    sigma_stop: float = -1.0,
) -> list[torch.Tensor]:
    """Per-step guidance weights ``[batch]`` for each Euler step.

    Steps with ``sigma_after <= sigma_stop`` get weight zero and are ignored by
    the budget; a negative ``sigma_stop`` keeps every step active.  ``budget``
    splits ``lambda`` over the active steps so that ``1 - prod(1 - w_i) = lambda``;
    ``constant`` uses ``lambda`` on every active step (the previous rule, kept for
    diagnostics).
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown guidance schedule: {schedule}")
    lam = _strength_vector(strength, batch, device or torch.device("cpu"))
    sigma = torch.as_tensor(list(sigma_after), dtype=torch.float64)
    active = sigma > float(sigma_stop)
    weights = [torch.zeros_like(lam) for _ in range(len(sigma))]
    if schedule == "constant":
        for index in range(len(sigma)):
            if bool(active[index]):
                weights[index] = lam
        return weights
    count = int(active.sum())
    if count == 0:
        return weights
    per_step = 1.0 - (1.0 - lam) ** (1.0 / count)
    for index in range(len(sigma)):
        if bool(active[index]):
            weights[index] = per_step
    return weights


def build_guidance(
    memory: torch.Tensor,
    noise: torch.Tensor,
    strength,
    sigma_after: Sequence[float],
    *,
    schedule: str = "budget",
    sigma_stop: float = -1.0,
) -> Callable[[torch.Tensor, float, int], torch.Tensor]:
    """Guidance callback for :func:`dcrm.rollout.video.denoise_video`."""
    weights = guidance_weights(
        strength,
        sigma_after,
        batch=int(memory.shape[0]),
        device=memory.device,
        schedule=schedule,
        sigma_stop=sigma_stop,
    )

    def correction(
        latents: torch.Tensor, sigma_after_step: float, index: int
    ) -> torch.Tensor:
        weight = weights[index].to(device=latents.device, dtype=latents.dtype)
        if not bool((weight != 0).any()):
            return latents
        target = (1.0 - sigma_after_step) * memory + sigma_after_step * noise
        weight = weight.reshape(-1, 1, 1, 1, 1)
        return latents + weight * (target - latents)

    return correction


def denoise_with_memory(
    model,
    memory: torch.Tensor,
    noise: torch.Tensor,
    first_frame: torch.Tensor,
    strength,
    steps: int,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    *,
    schedule: str = "budget",
    sigma_stop: float = -1.0,
    delta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Roll out the frozen model with ``memory`` delivered by the shared operator.

    ``delta`` is the optional low-frequency gate correction added to the memory
    target before guidance.
    """
    if delta is not None:
        memory = memory + delta.to(device=memory.device, dtype=memory.dtype)
    sigmas, _, deltas = sigma_schedule(model, 1.0, steps, noise.device, noise.dtype)
    sigma_after = [float(sigma + step) for sigma, step in zip(sigmas, deltas)]
    after_step = build_guidance(
        memory,
        noise,
        strength,
        sigma_after,
        schedule=schedule,
        sigma_stop=sigma_stop,
    )
    return denoise_video(
        model,
        noise.clone(),
        1.0,
        steps,
        context,
        context_mask,
        first_frame,
        after_step=after_step,
    )
