"""Memory token adapter for the SimWAM action expert.

The adapter encodes a scene memory feature vector into a small set of memory
tokens and injects them into every action DiT block through a residual
cross-attention branch.  The output projection of the side attention branch is
zero initialized, so the adapter is an exact identity at initialization while
still receiving gradients on the first update.  Memory tokens are zeroed for
scenes without retrieved memory, which makes those scenes follow the frozen
base policy exactly.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_ADAPTER_CONFIG = {
    "feature_dim": 7055,
    "num_tokens": 4,
    "bottleneck": 256,
    "attn_heads": 8,
    "attn_head_dim": 64,
    "dropout": 0.0,
}


class MemoryTokenAdapter(nn.Module):
    """Encode memory features into tokens and attend to them per action block."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_layers: int,
        feature_dim: int = 7055,
        num_tokens: int = 4,
        bottleneck: int = 256,
        attn_heads: int = 8,
        attn_head_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_layers <= 0:
            raise ValueError(
                f"hidden_dim and num_layers must be positive, got {hidden_dim}, {num_layers}"
            )
        if attn_heads * attn_head_dim <= 0 or attn_heads <= 0 or attn_head_dim <= 0:
            raise ValueError(
                f"invalid attention shape: heads={attn_heads}, head_dim={attn_head_dim}"
            )
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.feature_dim = int(feature_dim)
        self.num_tokens = int(num_tokens)
        self.bottleneck = int(bottleneck)
        self.attn_heads = int(attn_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_hidden_dim = self.attn_heads * self.attn_head_dim
        self.dropout = float(dropout)
        self.register_buffer("feature_mean", torch.zeros(self.feature_dim))
        self.register_buffer("feature_std", torch.ones(self.feature_dim))
        self.lora_feature_in = nn.Linear(self.feature_dim, self.bottleneck)
        self.lora_feature_out = nn.Linear(
            self.bottleneck, self.num_tokens * self.hidden_dim
        )
        self.lora_token_embedding = nn.Parameter(
            torch.randn(1, self.num_tokens, self.hidden_dim) * 0.02
        )
        self.lora_token_norm = nn.LayerNorm(self.hidden_dim, eps=1e-6)
        self.lora_q = nn.Linear(self.hidden_dim, self.attn_hidden_dim, bias=False)
        self.lora_k = nn.Linear(self.hidden_dim, self.attn_hidden_dim, bias=False)
        self.lora_v = nn.Linear(self.hidden_dim, self.attn_hidden_dim, bias=False)
        self.lora_o = nn.Linear(self.attn_hidden_dim, self.hidden_dim, bias=False)
        self.lora_layer_scale = nn.Parameter(torch.ones(self.num_layers))
        self.lora_feature_dropout = (
            nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()
        )
        nn.init.xavier_uniform_(self.lora_feature_in.weight)
        nn.init.zeros_(self.lora_feature_in.bias)
        nn.init.xavier_uniform_(self.lora_feature_out.weight)
        nn.init.zeros_(self.lora_feature_out.bias)
        nn.init.zeros_(self.lora_o.weight)
        self._active_tokens: Optional[torch.Tensor] = None

    def config(self) -> Dict[str, int]:
        return {
            "feature_dim": self.feature_dim,
            "num_tokens": self.num_tokens,
            "bottleneck": self.bottleneck,
            "attn_heads": self.attn_heads,
            "attn_head_dim": self.attn_head_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
        }

    def set_feature_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        mean = mean.to(device="cpu", dtype=torch.float32).reshape(-1)
        std = std.to(device="cpu", dtype=torch.float32).reshape(-1)
        if mean.numel() != self.feature_dim or std.numel() != self.feature_dim:
            raise ValueError(
                "feature normalization size mismatch: "
                f"mean={mean.numel()} std={std.numel()} feature_dim={self.feature_dim}"
            )
        self.feature_mean.copy_(mean.to(self.feature_mean.device))
        self.feature_std.copy_(std.clamp_min(1e-3).to(self.feature_std.device))

    def encode(
        self,
        features: torch.Tensor,
        active: torch.Tensor,
        quality: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return memory tokens ``[B, K, hidden_dim]`` with inactive rows zeroed."""
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"features must be [B,{self.feature_dim}], got {tuple(features.shape)}"
            )
        batch = int(features.shape[0])
        if active.ndim != 1 or active.shape[0] != batch:
            raise ValueError(
                f"active mask must be [B], got {tuple(active.shape)} for batch={batch}"
            )
        normalized = torch.nan_to_num(
            features.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        mean = self.feature_mean.float().to(normalized.device)
        std = self.feature_std.float().clamp_min(1e-3).to(normalized.device)
        normalized = ((normalized - mean) / std).clamp(-10.0, 10.0)
        param_dtype = self.lora_feature_in.weight.dtype
        hidden = self.lora_feature_in(normalized.to(dtype=param_dtype))
        hidden = F.gelu(hidden)
        hidden = self.lora_feature_dropout(hidden)
        tokens = self.lora_feature_out(hidden).view(
            batch, self.num_tokens, self.hidden_dim
        )
        tokens = tokens + self.lora_token_embedding.to(dtype=tokens.dtype)
        tokens = self.lora_token_norm(tokens)
        scale = active.to(device=tokens.device, dtype=tokens.dtype).view(batch, 1, 1)
        if quality is not None:
            quality_values = torch.nan_to_num(
                quality.float(), nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(0.0, 1.0)
            scale = scale * quality_values.to(
                device=tokens.device, dtype=tokens.dtype
            ).view(batch, 1, 1)
        return tokens * scale

    @contextlib.contextmanager
    def activate(
        self,
        features: torch.Tensor,
        active: torch.Tensor,
        quality: Optional[torch.Tensor] = None,
    ):
        tokens = self.encode(features, active, quality)
        previous = self._active_tokens
        self._active_tokens = tokens
        try:
            yield tokens
        finally:
            self._active_tokens = previous

    def has_active_tokens(self) -> bool:
        return self._active_tokens is not None

    def attend(self, query: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Residual memory cross-attention for one action DiT block."""
        tokens = self._active_tokens
        if tokens is None:
            raise RuntimeError("memory adapter attention called without active tokens")
        if tokens.shape[0] != query.shape[0]:
            raise ValueError(
                f"token batch {tokens.shape[0]} != query batch {query.shape[0]}"
            )
        batch, seq_len, _ = query.shape
        q = self.lora_q(query).view(
            batch, seq_len, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        k = self.lora_k(tokens).view(
            batch, self.num_tokens, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        v = self.lora_v(tokens).view(
            batch, self.num_tokens, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(
            batch, seq_len, self.attn_hidden_dim
        )
        attended = self.lora_o(attended)
        scale = self.lora_layer_scale[layer_idx].to(dtype=attended.dtype)
        return attended * scale


class MemoryAdapterRuntime:
    """Per-model lookup state shared by trainer and evaluation hooks."""

    def __init__(self, memory_bank: Optional[Dict[str, Any]] = None) -> None:
        self.memory_bank = memory_bank
        self._pending_tokens: Optional[List[str]] = None
        self.eval_features: Optional[torch.Tensor] = None
        self.eval_mask: Optional[torch.Tensor] = None
        self.eval_quality: Optional[torch.Tensor] = None

    def set_pending_tokens(self, tokens: Iterable[str]) -> None:
        self._pending_tokens = [str(token) for token in tokens]

    def consume_pending_tokens(self) -> Optional[List[str]]:
        tokens = self._pending_tokens
        self._pending_tokens = None
        return tokens

    def set_eval_memory(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        quality: Optional[torch.Tensor] = None,
    ) -> None:
        self.eval_features = features
        self.eval_mask = mask
        self.eval_quality = quality

    def set_eval_tokens(self, tokens: Iterable[str], device) -> None:
        if self.memory_bank is None:
            return
        features, mask, quality = lookup_memory_bank(
            self.memory_bank, [str(token) for token in tokens], device
        )
        self.set_eval_memory(features, mask, quality)

    def clear_eval_memory(self) -> None:
        self.eval_features = None
        self.eval_mask = None
        self.eval_quality = None


def load_memory_bank(path: str) -> Dict[str, Any]:
    """Load a memory feature npz into a token-indexed lookup bank."""
    with np.load(path, allow_pickle=True) as data:
        keys = set(data.files)
        if "tokens" not in keys or "features" not in keys:
            raise ValueError(f"memory feature cache must contain tokens/features: {path}")
        tokens = data["tokens"].astype(str).tolist()
        features = torch.from_numpy(data["features"].astype(np.float32))
        if "quality" in keys:
            quality = torch.from_numpy(data["quality"].astype(np.float32))
        else:
            quality = torch.ones(len(tokens), dtype=torch.float32)
    if features.ndim != 2 or features.shape[0] != len(tokens):
        raise ValueError(
            f"invalid memory feature shape {tuple(features.shape)} for {len(tokens)} tokens"
        )
    if quality.numel() != len(tokens):
        raise ValueError(
            f"memory quality length {quality.numel()} != token count {len(tokens)}"
        )
    index = {token: position for position, token in enumerate(tokens)}
    return {
        "tokens": tokens,
        "index": index,
        "features": features,
        "quality": quality,
    }


def lookup_memory_bank(
    bank: Dict[str, Any], tokens: Iterable[str], device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token_list = [str(token) for token in tokens]
    batch = len(token_list)
    feature_dim = int(bank["features"].shape[1])
    features = torch.zeros((batch, feature_dim), dtype=torch.float32)
    mask = torch.zeros((batch,), dtype=torch.bool)
    quality = torch.zeros((batch,), dtype=torch.float32)
    index = bank["index"]
    bank_features = bank["features"]
    bank_quality = bank["quality"]
    for row, token in enumerate(token_list):
        position = index.get(token)
        if position is None:
            continue
        features[row] = bank_features[position]
        mask[row] = True
        quality[row] = bank_quality[position]
    return (
        features.to(device=device),
        mask.to(device=device),
        quality.to(device=device),
    )


def attach_memory_adapter(
    model: nn.Module,
    adapter: MemoryTokenAdapter,
    memory_bank: Optional[Dict[str, Any]] = None,
    *,
    enable_training_hooks: bool = True,
    enable_eval_hooks: bool = True,
) -> MemoryAdapterRuntime:
    """Attach the adapter to ``model.action_expert`` and install runtime hooks."""
    action_expert = model.action_expert
    if getattr(action_expert, "lora_memory_adapter", None) is not None:
        raise RuntimeError("model already has an attached memory token adapter")
    action_expert.lora_memory_adapter = adapter
    runtime = MemoryAdapterRuntime(memory_bank=memory_bank)
    model._memory_adapter_runtime = runtime
    action_blocks = list(action_expert.blocks)
    block_index = {id(block): idx for idx, block in enumerate(action_blocks)}
    mot = model.mot
    original_post = mot._apply_expert_post_block

    def post_with_memory(
        block,
        residual_x,
        mixed_attn_out,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
        context_payload,
    ):
        x = original_post(
            block=block,
            residual_x=residual_x,
            mixed_attn_out=mixed_attn_out,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            context_payload=context_payload,
        )
        layer_idx = block_index.get(id(block))
        if layer_idx is not None and adapter.has_active_tokens():
            side = adapter.attend(block.norm3(x), layer_idx)
            x = x + side.to(dtype=x.dtype)
        return x

    mot._apply_expert_post_block = post_with_memory
    if enable_training_hooks and hasattr(model, "build_action_condition"):
        original_build = model.build_action_condition

        @torch.no_grad()
        def build_action_condition_with_memory(
            input_image,
            action_horizon,
            context,
            context_mask,
            proprio=None,
            tiled=False,
        ):
            cond = original_build(
                input_image,
                action_horizon,
                context,
                context_mask,
                proprio=proprio,
                tiled=tiled,
            )
            tokens = runtime.consume_pending_tokens()
            if tokens is not None and memory_bank is not None:
                features, mask, quality = lookup_memory_bank(
                    memory_bank, tokens, model.device
                )
                cond["memory_features"] = features
                cond["memory_mask"] = mask
                cond["memory_quality"] = quality
            return cond

        model.build_action_condition = build_action_condition_with_memory
        original_expand = model.expand_condition

        def expand_condition_with_memory(cond, group_size):
            expanded = original_expand(cond, group_size)
            repeat = int(group_size)
            for key in ("memory_features", "memory_mask", "memory_quality"):
                if key in cond:
                    expanded[key] = cond[key].repeat_interleave(repeat, dim=0)
            return expanded

        model.expand_condition = expand_condition_with_memory
        if hasattr(model, "action_velocity"):
            original_velocity = model.action_velocity

            def action_velocity_with_memory(
                latents_action, timestep_action, cond, use_ref=False
            ):
                if use_ref:
                    return original_velocity(
                        latents_action, timestep_action, cond, use_ref=True
                    )
                features = cond.get("memory_features")
                mask = cond.get("memory_mask")
                if (
                    features is None
                    or mask is None
                    or not bool(mask.any().item())
                ):
                    return original_velocity(
                        latents_action, timestep_action, cond, use_ref=False
                    )
                with adapter.activate(features, mask, cond.get("memory_quality")):
                    return original_velocity(
                        latents_action, timestep_action, cond, use_ref=False
                    )

            model.action_velocity = action_velocity_with_memory
    if enable_eval_hooks and hasattr(model, "_predict_action_noise_with_cache"):
        original_predict = model._predict_action_noise_with_cache

        @torch.no_grad()
        def predict_action_noise_with_cache_memory(*args, **kwargs):
            features = runtime.eval_features
            mask = runtime.eval_mask
            if (
                features is None
                or mask is None
                or not bool(mask.any().item())
            ):
                return original_predict(*args, **kwargs)
            with adapter.activate(features, mask, runtime.eval_quality):
                return original_predict(*args, **kwargs)

        model._predict_action_noise_with_cache = predict_action_noise_with_cache_memory
    return runtime
