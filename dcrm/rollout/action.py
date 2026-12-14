"""Action-only rollout of the frozen action expert from an arbitrary noise level.

The released planner samples actions with ``SimWAM.infer_action``: Gaussian noise
at ``sigma = 1``, 20 Euler steps, video prefill from the current frame only.  A
memory initialisation replaces the pure noise by

    x = lambda * a_mem + (1 - lambda) * eps,   start_sigma = 1 - lambda,

i.e. the action branch starts from a state that already contains the remembered
trajectory, exactly like the video branch starts from a remembered clip.  That is
the only change: the model, the mask mode, the context, the scheduler and the
number of steps stay the official ones, so a memory-gated run and the base run
differ in the start state alone.

``denoise_action(..., strength=0.0)`` must reproduce ``model.infer_action`` for
the same seed; ``scripts/build_action_pairs.py`` verifies that on real scenes.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

# ``NavSimVideoDataset.norm_odo``: the frozen action expert predicts min-max
# normalised x, y and heading; PDM scoring needs metres and radians.
X_BIAS, X_RANGE = 1.57, 66.74
Y_BIAS, Y_RANGE = 19.68, 42.00
H_BIAS, H_RANGE = 1.67, 3.53


def normalize_poses(poses: np.ndarray) -> np.ndarray:
    """[T, 3] ego-frame (x, y, heading) in metres/radians -> normalised action."""
    poses = np.asarray(poses, dtype=np.float64)
    x = 2.0 * (poses[..., 0] + X_BIAS) / X_RANGE - 1.0
    y = 2.0 * (poses[..., 1] + Y_BIAS) / Y_RANGE - 1.0
    h = 2.0 * (poses[..., 2] + H_BIAS) / H_RANGE - 1.0
    return np.stack([x, y, h], axis=-1).astype(np.float32)


def denormalize_action(action: np.ndarray) -> np.ndarray:
    """Normalised action [T, 3] -> ego-frame (x, y, heading) in metres/radians."""
    action = np.asarray(action, dtype=np.float64)
    x = (action[..., 0] + 1.0) / 2.0 * X_RANGE - X_BIAS
    y = (action[..., 1] + 1.0) / 2.0 * Y_RANGE - Y_BIAS
    h = (action[..., 2] + 1.0) / 2.0 * H_RANGE - H_BIAS
    return np.stack([x, y, h], axis=-1).astype(np.float64)


def action_schedule(
    model,
    start_sigma: float,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sigmas, timesteps, deltas)`` for ``steps`` Euler steps to zero.

    Uses the action scheduler's own ``u`` parametrisation
    (``sigma = shift * u / (1 + (shift - 1) * u)``); ``start_sigma = 1``
    reproduces the scheduler's inference grid, so base and memory paths share the
    integrator and differ only in where they start.
    """
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    scheduler = model.infer_action_scheduler
    shift = float(scheduler.shift)
    sigma0 = float(min(max(start_sigma, 1e-3), 1.0))
    u0 = sigma0 / (shift - (shift - 1.0) * sigma0)
    u = torch.linspace(u0, 0.0, steps + 1, device=device, dtype=torch.float32)
    sigma = shift * u / (1.0 + (shift - 1.0) * u)
    timesteps = sigma[:-1] * float(scheduler.num_train_timesteps)
    deltas = sigma[1:] - sigma[:-1]
    return sigma[:-1].to(dtype), timesteps.to(dtype), deltas.to(dtype)


def sample_noise(
    shape: Tuple[int, ...],
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    rand_device: str = "cpu",
) -> torch.Tensor:
    """Match ``infer_action``'s noise: ``torch.randn`` from a seeded CPU generator."""
    noise = torch.randn(
        shape,
        generator=torch.Generator(device=rand_device).manual_seed(int(seed)),
        device=rand_device,
        dtype=torch.float32,
    )
    return noise.to(device=device, dtype=dtype)


@torch.no_grad()
def denoise_action(
    model,
    *,
    input_image: torch.Tensor,
    proprio: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    action_horizon: int = 8,
    steps: int = 20,
    seed: int = 0,
    init_action: Optional[torch.Tensor] = None,
    strength: float = 0.0,
    rand_device: str = "cpu",
) -> torch.Tensor:
    """Denoise one trajectory, optionally starting from a memory prior.

    ``init_action`` is ``[T, 3]`` normalised action; ``strength`` is ``lambda``
    in the mixing rule above (``0`` = pure noise = the base model).
    """
    if input_image.ndim == 3:
        input_image = input_image.unsqueeze(0)
    device = input_image.device
    dtype = input_image.dtype
    action_dim = int(model.action_expert.action_dim)
    strength = float(min(max(strength, 0.0), 1.0))

    if init_action is None:
        strength = 0.0
    if init_action is not None and strength > 0.0:
        prior = init_action.to(device=device, dtype=dtype).reshape(1, action_horizon, action_dim)
        noise = sample_noise(
            (1, action_horizon, action_dim), seed, device, dtype, rand_device
        ).to(dtype)
        latents_action = strength * prior + (1.0 - strength) * noise
        start_sigma = 1.0 - strength
    else:
        latents_action = sample_noise(
            (1, action_horizon, action_dim), seed, device, dtype, rand_device
        )
        start_sigma = 1.0

    first_frame_latents = model._encode_input_image_latents_tensor(
        input_image=input_image, tiled=False
    )
    context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)

    video_pre = model.video_expert.pre_dit(
        x=first_frame_latents,
        timestep=torch.zeros(
            (first_frame_latents.shape[0],), dtype=first_frame_latents.dtype, device=device
        ),
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=bool(
            getattr(model.video_expert, "fuse_vae_embedding_in_latents", False)
        ),
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=latents_action.shape[1],
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=device,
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

    _, timesteps, deltas = action_schedule(
        model, start_sigma, steps, device, latents_action.dtype
    )
    for timestep, delta in zip(timesteps, deltas):
        timestep = timestep.reshape(1).to(dtype=latents_action.dtype)
        pred_action = model._predict_action_noise_with_cache(
            latents_action=latents_action,
            timestep_action=timestep.expand(latents_action.shape[0]),
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        if model.action_prediction_type == "sample":
            pred_action = model._action_x_to_v(pred_action, latents_action, timestep)
        latents_action = model.infer_action_scheduler.step(
            pred_action, delta, latents_action
        )

    return latents_action[0].detach().to(device="cpu", dtype=torch.float32)
