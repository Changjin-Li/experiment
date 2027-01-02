"""Memory KV injection for the frozen SimWAM action flow planner."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from memwam.data.action_utils import sigma_schedule_from_scheduler
from .action_condition import SimWAMActionCondition


class MemoryKVCacheProjector(nn.Module):
    """Project memory tokens into per-layer attention keys and values.

    A shared low-rank content encoder feeds per-layer expansions so gradients
    from all frozen action-expert layers agree on the memory representation
    while each layer keeps its own key/value basis. Keys and values are
    normalized per attention head to the frozen video-token scale so memory
    tokens receive meaningful softmax weight, and learnable per-layer gains
    let the planner strengthen or suppress memory for each layer.
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        num_layers: int = 30,
        attn_dim: int = 3072,
        head_dim: int = 128,
        dropout: float = 0.0,
        rank: int = 8,
        key_scale_init: float = 1.0,
        value_scale_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.attn_dim = int(attn_dim)
        self.head_dim = int(head_dim)
        if self.attn_dim % self.head_dim != 0:
            raise ValueError(
                f"attn_dim={self.attn_dim} not divisible by head_dim={self.head_dim}"
            )
        self.num_heads = self.attn_dim // self.head_dim
        self.rank = max(int(rank), 1)
        self.norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.content_down = nn.Linear(self.d_model, self.rank)
        nn.init.xavier_uniform_(self.content_down.weight)
        nn.init.zeros_(self.content_down.bias)
        self.layer_up = nn.Parameter(
            torch.randn(self.num_layers, 2 * self.attn_dim, self.rank)
            / math.sqrt(self.rank)
        )
        self.key_scale = nn.Parameter(
            torch.full((self.num_layers,), float(key_scale_init))
        )
        self.value_scale = nn.Parameter(
            torch.full((self.num_layers,), float(value_scale_init))
        )

    def _normalize_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = tensor.shape
        heads = tensor.reshape(
            batch, tokens, self.num_heads, self.head_dim
        )
        heads = F.normalize(heads, dim=-1) * math.sqrt(self.head_dim)
        return heads.reshape(batch, tokens, self.attn_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        dtype: torch.dtype | None = None,
        token_gate: torch.Tensor | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        hidden = self.dropout(self.norm(tokens.float()))
        if mask is not None:
            hidden = hidden * mask.bool().unsqueeze(-1).float()
        content = self.content_down(hidden)
        if token_gate is not None:
            content = content * token_gate.float().unsqueeze(-1)
        cache = []
        for layer in range(self.num_layers):
            kv = torch.einsum(
                "bqr,cr->bqc", content, self.layer_up[layer]
            )
            key, value = kv.chunk(2, dim=-1)
            key = self._normalize_heads(key) * self.key_scale[layer]
            value = self._normalize_heads(value) * self.value_scale[layer]
            if dtype is not None:
                key = key.to(dtype=dtype)
                value = value.to(dtype=dtype)
            cache.append({"k": key, "v": value})
        return cache


def attach_memory_kv(
    condition: SimWAMActionCondition,
    memory_kv_cache: list[dict[str, torch.Tensor]],
) -> SimWAMActionCondition:
    """Append memory K/V slots to a scene condition's cached video K/V."""
    if not memory_kv_cache:
        return condition
    video_len = int(condition.video_seq_len)
    action_len = int(condition.action_seq_len)
    memory_len = int(memory_kv_cache[0]["k"].shape[1])
    if len(memory_kv_cache) != len(condition.video_kv_cache):
        raise ValueError(
            "memory_kv_cache layers must match video_kv_cache layers: "
            f"{len(memory_kv_cache)} vs {len(condition.video_kv_cache)}"
        )
    extended_cache = []
    for video_entry, memory_entry in zip(
        condition.video_kv_cache, memory_kv_cache
    ):
        extended_cache.append(
            {
                "k": torch.cat(
                    [video_entry["k"], memory_entry["k"]], dim=1
                ),
                "v": torch.cat(
                    [video_entry["v"], memory_entry["v"]], dim=1
                ),
            }
        )
    old_mask = condition.attention_mask
    total = video_len + memory_len + action_len
    mask = torch.zeros(
        (total, total), dtype=torch.bool, device=old_mask.device
    )
    mask[:video_len, :video_len] = old_mask[:video_len, :video_len]
    action_rows = slice(video_len + memory_len, total)
    mask[action_rows, :video_len] = old_mask[
        video_len : video_len + action_len, :video_len
    ]
    mask[action_rows, video_len : video_len + memory_len] = True
    mask[action_rows, video_len + memory_len :] = old_mask[
        video_len : video_len + action_len,
        video_len : video_len + action_len,
    ]
    return SimWAMActionCondition(
        context=condition.context,
        context_mask=condition.context_mask,
        video_kv_cache=extended_cache,
        attention_mask=mask,
        video_seq_len=video_len + memory_len,
        action_seq_len=action_len,
        fuse_flag=condition.fuse_flag,
        video_tokens=condition.video_tokens,
    )


def predict_memory_action_output(
    simwam,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    condition: SimWAMActionCondition,
) -> torch.Tensor:
    """Run one action-expert step with memory slots in the scene KV cache."""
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
    )
    prediction = simwam.action_expert.post_dit(tokens_out, action_pre)
    if simwam.action_prediction_type == "sample":
        return simwam._action_x_to_v(
            prediction, latents_action, timestep_action
        ).to(dtype=latents_action.dtype)
    return prediction


@torch.no_grad()
def rollout_memory_action_latents(
    simwam,
    latents_action: torch.Tensor,
    start_sigma: float | torch.Tensor,
    num_inference_steps: int,
    condition: SimWAMActionCondition,
) -> torch.Tensor:
    """Denoise a trajectory with memory-conditioned scene KV slots."""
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
        model_output = predict_memory_action_output(
            simwam,
            latents,
            timestep,
            condition,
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
