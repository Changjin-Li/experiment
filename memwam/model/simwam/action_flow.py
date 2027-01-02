"""Frozen SimWAM action flow helpers around the learned action context."""

from __future__ import annotations

import torch

from memwam.data.action_utils import sigma_schedule_from_scheduler
from .action_condition import SimWAMActionCondition


def flow_action_state(
    prior: torch.Tensor,
    sigma: float | torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Interpolate an action prior with flow noise at handoff sigma."""
    if torch.is_tensor(sigma):
        sigma = sigma.to(
            device=prior.device, dtype=prior.dtype
        ).reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(prior.shape[0])
        sigma = sigma.reshape(
            (sigma.shape[0],) + (1,) * (prior.ndim - 1)
        )
    else:
        sigma = float(sigma)
    return (1.0 - sigma) * prior + sigma * noise.to(
        device=prior.device, dtype=prior.dtype
    )


def predict_action_output(
    simwam,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    condition: SimWAMActionCondition,
    memory_payload: dict | None = None,
) -> torch.Tensor:
    """Run one frozen action-expert step with a prepared scene condition."""
    action_pre = simwam.action_expert.pre_dit(
        action_tokens=latents_action,
        timestep=timestep_action,
        context=condition.context,
        context_mask=condition.context_mask,
        context_logit_bias=condition.context_logit_bias,
    )
    tokens_out = simwam.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"],
        action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload={
            "context": action_pre["context"],
            "mask": action_pre["context_mask"],
            "logit_bias": action_pre.get("context_logit_bias"),
        },
        video_kv_cache=condition.video_kv_cache,
        attention_mask=condition.attention_mask,
        video_seq_len=condition.video_seq_len,
        memory_payload=memory_payload,
    )
    prediction = simwam.action_expert.post_dit(tokens_out, action_pre)
    if simwam.action_prediction_type == "sample":
        return simwam._action_x_to_v(
            prediction, latents_action, timestep_action
        ).to(dtype=latents_action.dtype)
    return prediction


@torch.no_grad()
def rollout_action_latents(
    simwam,
    latents_action: torch.Tensor,
    start_sigma: float | torch.Tensor,
    num_inference_steps: int,
    condition: SimWAMActionCondition,
    memory_payload: dict | None = None,
) -> torch.Tensor:
    """Denoise a trajectory with the frozen action expert and conditioning."""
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
            simwam,
            latents,
            timestep,
            condition,
            memory_payload=memory_payload,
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
