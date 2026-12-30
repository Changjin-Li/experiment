"""Memory-conditioned action flow denoising for the frozen SimWAM host."""

from __future__ import annotations

import torch
import torch.nn as nn

from memwam.data.action_utils import sigma_schedule_from_scheduler
from ..blocks import ConditionBlock, TimestepEmbedder


class FlowLoRALinear(nn.Module):
    """Low-rank adapter whose branch is computed in float32."""

    def __init__(
        self, base: nn.Linear, rank: int = 8, alpha: float = 16.0
    ) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(float(rank), 1.0)
        self.down = nn.Linear(
            base.in_features, self.rank, bias=False
        ).to(device=base.weight.device)
        self.up = nn.Linear(
            self.rank, base.out_features, bias=False
        ).to(device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        delta = self.up(self.down(inputs.float())) * self.scaling
        return output + delta.to(dtype=output.dtype, device=output.device)


def apply_flow_lora(
    action_expert: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    suffixes: tuple[str, ...] = (
        ".q",
        ".k",
        ".v",
        ".o",
        ".ffn.0",
        ".ffn.2",
    ),
) -> int:
    """Patch action-expert block projections with zero-initialized LoRA."""

    def _patch(module: nn.Module, prefix: str) -> int:
        count = 0
        for child_name, child in list(module.named_children()):
            full = f"{prefix}.{child_name}" if prefix else child_name
            if (
                isinstance(child, nn.Linear)
                and full.startswith("blocks.")
                and any(full.endswith(suffix) for suffix in suffixes)
            ):
                setattr(
                    module,
                    child_name,
                    FlowLoRALinear(child, rank=rank, alpha=alpha),
                )
                count += 1
            else:
                count += _patch(child, full)
        return count

    return _patch(action_expert, "")


class MemoryContextProjector(nn.Module):
    """Project memory hypothesis tokens into the text-context space.

    Memory tokens are projected into SimWAM's native text-context width so
    they pass through the frozen action-expert text embedding together with
    the prompt/proprio tokens instead of entering as out-of-distribution
    hidden states.
    """

    def __init__(
        self,
        d_model: int = 128,
        action_text_dim: int = 4096,
        hidden_dim: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), int(hidden_dim)),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(int(hidden_dim), int(action_text_dim)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.net(tokens.float())


def build_action_pre_with_memory(
    simwam,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    condition,
    memory_embeddings: torch.Tensor | None = None,
    memory_mask: torch.Tensor | None = None,
) -> dict:
    context = condition.context
    context_mask = condition.context_mask
    if (
        memory_embeddings is not None
        and memory_embeddings.ndim == 3
        and memory_embeddings.shape[1] > 0
    ):
        memory = memory_embeddings.to(
            device=context.device, dtype=context.dtype
        )
        context = torch.cat([context, memory], dim=1)
        if memory_mask is None:
            memory_mask = torch.ones(
                memory.shape[:2], device=memory.device, dtype=torch.bool
            )
        memory_mask = memory_mask.bool().to(device=context_mask.device)
        context_mask = torch.cat([context_mask, memory_mask], dim=1)
    return simwam.action_expert.pre_dit(
        action_tokens=latents_action,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
    )


def predict_action_output_with_memory(
    simwam,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    condition,
    memory_embeddings: torch.Tensor | None = None,
    memory_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one action-expert step conditioned on memory context tokens."""
    action_pre = build_action_pre_with_memory(
        simwam,
        latents_action,
        timestep_action,
        condition,
        memory_embeddings,
        memory_mask,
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


class MemoryResidualVelocityNet(nn.Module):
    """Predict a memory-conditioned residual velocity for flow denoising."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        action_horizon: int = 8,
        action_dim: int = 3,
        blocks: int = 2,
        timestep_dim: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(self.action_dim),
            nn.Linear(self.action_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.base_encoder = nn.Sequential(
            nn.LayerNorm(self.action_dim),
            nn.Linear(self.action_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.time_embedding = TimestepEmbedder(
            self.d_model, frequency_dim=int(timestep_dim)
        )
        self.position = nn.Parameter(
            torch.randn(1, self.action_horizon, self.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    heads,
                    ffn_dim=2 * self.d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(blocks), 1))
            ]
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.action_dim),
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(
        self,
        noisy_action: torch.Tensor,
        base_velocity: torch.Tensor,
        timestep: torch.Tensor,
        memory_tokens: torch.Tensor | None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = (
            self.action_encoder(noisy_action.float())
            + self.base_encoder(base_velocity.float())
            + self.position[:, : noisy_action.shape[1]]
        )
        time = self.time_embedding(timestep.float().reshape(-1) / 1000.0)
        tokens = tokens + time[:, None, :]
        if memory_tokens is not None:
            for block in self.blocks:
                tokens = block(
                    tokens,
                    memory_tokens=memory_tokens.float(),
                    memory_mask=memory_mask,
                )
        else:
            for block in self.blocks:
                tokens = block(tokens)
        return self.decoder(tokens)


def _base_velocity(
    simwam,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    condition,
) -> torch.Tensor:
    output = simwam.action_expert.pre_dit(
        action_tokens=latents_action,
        timestep=timestep_action,
        context=condition.context,
        context_mask=condition.context_mask,
    )
    tokens_out = simwam.mot.forward_action_with_video_cache(
        action_tokens=output["tokens"],
        action_freqs=output["freqs"],
        action_t_mod=output["t_mod"],
        action_context_payload={
            "context": output["context"],
            "mask": output["context_mask"],
        },
        video_kv_cache=condition.video_kv_cache,
        attention_mask=condition.attention_mask,
        video_seq_len=condition.video_seq_len,
    )
    prediction = simwam.action_expert.post_dit(tokens_out, output)
    if simwam.action_prediction_type == "sample":
        return simwam._action_x_to_v(
            prediction, latents_action, timestep_action
        ).float()
    return prediction.float()


@torch.no_grad()
def predict_action_velocity_with_residual(
    simwam,
    residual_net: MemoryResidualVelocityNet,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    condition,
    memory_tokens: torch.Tensor | None = None,
    memory_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    base_velocity = _base_velocity(
        simwam, latents_action, timestep_action, condition
    )
    if memory_tokens is None:
        return base_velocity
    return base_velocity + residual_net(
        latents_action.float(),
        base_velocity,
        timestep_action.float(),
        memory_tokens,
        memory_mask,
    )


@torch.no_grad()
def rollout_action_latents_with_residual(
    simwam,
    residual_net: MemoryResidualVelocityNet,
    latents_action: torch.Tensor,
    start_sigma: float | torch.Tensor,
    num_inference_steps: int,
    condition,
    memory_tokens: torch.Tensor | None = None,
    memory_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Denoise from a state with a memory-conditioned residual velocity."""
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
        velocity = predict_action_velocity_with_residual(
            simwam,
            residual_net,
            latents,
            timestep,
            condition,
            memory_tokens,
            memory_mask,
        ).to(dtype=latents.dtype)
        delta = deltas[step_index].to(
            device=device, dtype=latents.dtype
        )
        latents = simwam.infer_action_scheduler.step(
            velocity, delta, latents
        )
    return latents.float()


@torch.no_grad()
def rollout_action_latents_with_memory(
    simwam,
    latents_action: torch.Tensor,
    start_sigma: float | torch.Tensor,
    num_inference_steps: int,
    condition,
    memory_embeddings: torch.Tensor | None = None,
    memory_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Denoise a trajectory while conditioning every step on memory tokens."""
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
        model_output = predict_action_output_with_memory(
            simwam,
            latents,
            timestep,
            condition,
            memory_embeddings,
            memory_mask,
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
