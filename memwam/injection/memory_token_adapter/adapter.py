"""Memory token adapter for the SimWAM action expert.

The adapter encodes the global scene memory feature into contextual memory
tokens, builds horizon-aligned tokens from the retrieved memory action prior,
and injects them into every action DiT block through a per-layer residual
memory cross-attention branch.  Each branch output is smoothly bounded by
``max_residual`` and modulated by a per-scene reliability factor, so the
accumulated residual over all blocks stays controlled.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_ADAPTER_CONFIG = {
    "feature_dim": 7055,
    "num_tokens": 8,
    "prior_max_horizon": 8,
    "encoder_hidden": 1024,
    "encoder_blocks": 2,
    "token_blocks": 2,
    "attn_heads": 8,
    "attn_head_dim": 64,
    "dropout": 0.0,
    "max_residual": 0.0005,
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        scale = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * scale).to(dtype=self.weight.dtype) * self.weight


class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(x)
        hidden = F.gelu(self.fc1(hidden), approximate="tanh")
        hidden = self.dropout(hidden)
        hidden = self.fc2(hidden)
        return x + self.dropout(hidden)


class TokenTransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        attn_heads: int,
        attn_head_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.attn_heads = int(attn_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_hidden_dim = self.attn_heads * self.attn_head_dim
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.q_proj = nn.Linear(hidden_dim, self.attn_hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.attn_hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.attn_hidden_dim, bias=False)
        self.o_proj = nn.Linear(self.attn_hidden_dim, hidden_dim, bias=False)
        self.q_norm = RMSNorm(self.attn_hidden_dim)
        self.k_norm = RMSNorm(self.attn_hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        hidden = self.norm1(x)
        q = self.q_norm(self.q_proj(hidden)).view(
            batch, seq_len, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden)).view(
            batch, seq_len, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        v = self.v_proj(hidden).view(
            batch, seq_len, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(
            batch, seq_len, self.attn_hidden_dim
        )
        x = x + self.dropout(self.o_proj(attended))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class LayerMemoryCrossAttention(nn.Module):
    """Per-block memory-token cross-attention."""

    def __init__(
        self,
        hidden_dim: int,
        attn_heads: int,
        attn_head_dim: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.attn_heads = int(attn_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_hidden_dim = self.attn_heads * self.attn_head_dim
        self.q_proj = nn.Linear(hidden_dim, self.attn_hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.attn_hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.attn_hidden_dim, bias=False)
        self.o_proj = nn.Linear(self.attn_hidden_dim, hidden_dim, bias=False)
        self.q_norm = RMSNorm(self.attn_hidden_dim, eps=eps)
        self.k_norm = RMSNorm(self.attn_hidden_dim, eps=eps)

    def forward(self, query: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = query.shape
        token_count = int(tokens.shape[1])
        param_dtype = self.q_proj.weight.dtype
        query = query.to(dtype=param_dtype)
        tokens = tokens.to(dtype=param_dtype)
        q = self.q_norm(self.q_proj(query)).view(
            batch, seq_len, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        k = self.k_norm(self.k_proj(tokens)).view(
            batch, token_count, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        v = self.v_proj(tokens).view(
            batch, token_count, self.attn_heads, self.attn_head_dim
        ).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(
            batch, seq_len, self.attn_hidden_dim
        )
        return self.o_proj(attended)


class MemoryTokenAdapter(nn.Module):
    """Encode memory features and memory action priors into attention tokens."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_layers: int,
        feature_dim: int = 7055,
        num_tokens: int = 8,
        prior_max_horizon: int = 8,
        encoder_hidden: int = 1024,
        encoder_blocks: int = 2,
        token_blocks: int = 2,
        attn_heads: int = 8,
        attn_head_dim: int = 64,
        dropout: float = 0.0,
        max_residual: float = 0.0005,
        initial_layer_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_layers <= 0:
            raise ValueError(
                f"hidden_dim and num_layers must be positive, got {hidden_dim}, {num_layers}"
            )
        if attn_heads <= 0 or attn_head_dim <= 0:
            raise ValueError(
                f"invalid attention shape: heads={attn_heads}, head_dim={attn_head_dim}"
            )
        if max_residual <= 0.0:
            raise ValueError(f"max_residual must be positive, got {max_residual}")
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.feature_dim = int(feature_dim)
        self.num_tokens = int(num_tokens)
        self.prior_max_horizon = int(prior_max_horizon)
        self.encoder_hidden = int(encoder_hidden)
        self.encoder_blocks = int(encoder_blocks)
        self.token_blocks = int(token_blocks)
        self.attn_heads = int(attn_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.dropout = float(dropout)
        self.max_residual = float(max_residual)
        self.initial_layer_scale = float(initial_layer_scale)
        self.register_buffer("feature_mean", torch.zeros(self.feature_dim))
        self.register_buffer("feature_std", torch.ones(self.feature_dim))
        self.feature_in = nn.Linear(self.feature_dim, self.encoder_hidden)
        self.feature_blocks = nn.ModuleList(
            [
                ResidualMLPBlock(self.encoder_hidden, dropout=self.dropout)
                for _ in range(self.encoder_blocks)
            ]
        )
        self.token_proj = nn.Linear(
            self.encoder_hidden, self.num_tokens * self.hidden_dim
        )
        self.token_embedding = nn.Parameter(
            torch.randn(1, self.num_tokens, self.hidden_dim) * 0.02
        )
        self.token_norm = nn.LayerNorm(self.hidden_dim, eps=1e-6)
        self.token_blocks = nn.ModuleList(
            [
                TokenTransformerBlock(
                    self.hidden_dim,
                    self.attn_heads,
                    self.attn_head_dim,
                    dropout=self.dropout,
                )
                for _ in range(self.token_blocks)
            ]
        )
        self.prior_proj = nn.Sequential(
            nn.Linear(4, 256),
            nn.GELU(approximate="tanh"),
            nn.Linear(256, self.hidden_dim),
        )
        self.prior_pos_embedding = nn.Parameter(
            torch.randn(1, self.prior_max_horizon, self.hidden_dim) * 0.02
        )
        self.prior_norm = nn.LayerNorm(self.hidden_dim, eps=1e-6)
        self.layers = nn.ModuleList(
            [
                LayerMemoryCrossAttention(
                    self.hidden_dim, self.attn_heads, self.attn_head_dim
                )
                for _ in range(self.num_layers)
            ]
        )
        self.layer_scale = nn.Parameter(
            torch.full((self.num_layers,), self.initial_layer_scale)
        )
        self.quality_log_gamma = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.feature_in.weight)
        nn.init.zeros_(self.feature_in.bias)
        nn.init.xavier_uniform_(self.token_proj.weight)
        nn.init.zeros_(self.token_proj.bias)
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.o_proj.weight)
        self._active_tokens: Optional[torch.Tensor] = None
        self._active_quality: Optional[torch.Tensor] = None
        self._residual_terms: List[torch.Tensor] = []

    def config(self) -> Dict[str, Any]:
        return {
            "feature_dim": self.feature_dim,
            "num_tokens": self.num_tokens,
            "prior_max_horizon": self.prior_max_horizon,
            "encoder_hidden": self.encoder_hidden,
            "encoder_blocks": self.encoder_blocks,
            "token_blocks": self.token_blocks,
            "attn_heads": self.attn_heads,
            "attn_head_dim": self.attn_head_dim,
            "max_residual": self.max_residual,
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

    def _quality_scale(
        self, active: torch.Tensor, quality: Optional[torch.Tensor], batch: int
    ) -> torch.Tensor:
        scale = active.to(dtype=torch.float32).view(batch)
        if quality is not None:
            values = torch.nan_to_num(
                quality.float(), nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(0.0, 1.0)
            gamma = torch.exp(self.quality_log_gamma.float().clamp(-2.0, 2.0))
            scale = scale * values.pow(gamma)
        return scale

    def encode(
        self,
        features: torch.Tensor,
        active: torch.Tensor,
        prior_norm: Optional[torch.Tensor] = None,
        prior_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return global and horizon memory tokens ``[B, K, hidden_dim]``."""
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
        param_dtype = self.feature_in.weight.dtype
        hidden = F.gelu(
            self.feature_in(normalized.to(dtype=param_dtype)),
            approximate="tanh",
        )
        for block in self.feature_blocks:
            hidden = block(hidden)
        tokens = self.token_proj(hidden).view(
            batch, self.num_tokens, self.hidden_dim
        )
        tokens = tokens + self.token_embedding.to(dtype=tokens.dtype)
        tokens = self.token_norm(tokens)
        for block in self.token_blocks:
            tokens = block(tokens)
        if prior_norm is not None:
            if prior_norm.ndim != 3 or prior_norm.shape[0] != batch:
                raise ValueError(
                    "prior_norm must be [B,H,3], got "
                    f"{tuple(prior_norm.shape)} for batch={batch}"
                )
            horizon = int(prior_norm.shape[1])
            if horizon > self.prior_max_horizon:
                raise ValueError(
                    f"prior horizon {horizon} exceeds prior_max_horizon={self.prior_max_horizon}"
                )
            if prior_weights is None:
                weights = torch.ones(
                    (batch, horizon, 1), device=prior_norm.device, dtype=torch.float32
                )
            else:
                if prior_weights.ndim != 2 or prior_weights.shape != (batch, horizon):
                    raise ValueError(
                        f"prior_weights must be [B,{horizon}], got {tuple(prior_weights.shape)}"
                    )
                weights = prior_weights.float().unsqueeze(-1).clamp(0.0, 2.0)
            prior_input = torch.cat(
                [
                    torch.nan_to_num(
                        prior_norm.float(), nan=0.0, posinf=2.0, neginf=-2.0
                    ).clamp(-2.0, 2.0),
                    weights.to(device=prior_norm.device),
                ],
                dim=-1,
            ).to(dtype=param_dtype)
            prior_tokens = self.prior_proj(prior_input)
            prior_tokens = prior_tokens + self.prior_pos_embedding[:, :horizon, :].to(
                dtype=prior_tokens.dtype
            )
            prior_tokens = self.prior_norm(prior_tokens)
            tokens = torch.cat([tokens, prior_tokens], dim=1)
        active_scale = active.to(device=tokens.device, dtype=tokens.dtype).view(
            batch, 1, 1
        )
        return tokens * active_scale

    @contextlib.contextmanager
    def activate(
        self,
        features: torch.Tensor,
        active: torch.Tensor,
        quality: Optional[torch.Tensor] = None,
        prior_norm: Optional[torch.Tensor] = None,
        prior_weights: Optional[torch.Tensor] = None,
    ):
        tokens = self.encode(
            features,
            active,
            prior_norm=prior_norm,
            prior_weights=prior_weights,
        )
        quality_scale = self._quality_scale(
            active, quality, int(features.shape[0])
        ).to(device=tokens.device, dtype=tokens.dtype)
        previous_tokens = self._active_tokens
        previous_quality = self._active_quality
        self._active_tokens = tokens
        self._active_quality = quality_scale
        try:
            yield tokens
        finally:
            self._active_tokens = previous_tokens
            self._active_quality = previous_quality

    def has_active_tokens(self) -> bool:
        return self._active_tokens is not None

    def reset_residual_stats(self) -> None:
        self._residual_terms = []

    def residual_penalty(self) -> Optional[torch.Tensor]:
        if not self._residual_terms:
            return None
        return torch.stack(self._residual_terms).mean()

    def attend(self, query: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Bounded residual memory cross-attention for one action DiT block."""
        tokens = self._active_tokens
        if tokens is None:
            raise RuntimeError("memory adapter attention called without active tokens")
        if tokens.shape[0] != query.shape[0]:
            raise ValueError(
                f"token batch {tokens.shape[0]} != query batch {query.shape[0]}"
            )
        raw = self.layers[layer_idx](query, tokens)
        scale = self.layer_scale[layer_idx].to(dtype=raw.dtype)
        raw = raw * scale
        delta = self.max_residual * torch.tanh(raw / self.max_residual)
        if self._active_quality is not None:
            quality = self._active_quality.to(dtype=delta.dtype).view(-1, 1, 1)
            delta = delta * quality
        if delta.requires_grad:
            self._residual_terms.append(delta.float().pow(2).mean())
        return delta


class MemoryAdapterRuntime:
    """Per-model lookup state shared by trainer and evaluation hooks."""

    def __init__(self, memory_bank: Optional[Dict[str, Any]] = None) -> None:
        self.memory_bank = memory_bank
        self._pending_tokens: Optional[List[str]] = None
        self.eval_features: Optional[torch.Tensor] = None
        self.eval_mask: Optional[torch.Tensor] = None
        self.eval_quality: Optional[torch.Tensor] = None
        self.eval_prior_norm: Optional[torch.Tensor] = None
        self.eval_prior_weights: Optional[torch.Tensor] = None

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
        prior_norm: Optional[torch.Tensor] = None,
        prior_weights: Optional[torch.Tensor] = None,
    ) -> None:
        self.eval_features = features
        self.eval_mask = mask
        self.eval_quality = quality
        self.eval_prior_norm = prior_norm
        self.eval_prior_weights = prior_weights

    def set_eval_tokens(self, tokens: Iterable[str], device) -> None:
        if self.memory_bank is None:
            return
        features, mask, quality, prior_norm, prior_weights = lookup_memory_bank(
            self.memory_bank, [str(token) for token in tokens], device
        )
        self.set_eval_memory(
            features, mask, quality, prior_norm, prior_weights
        )

    def clear_eval_memory(self) -> None:
        self.eval_features = None
        self.eval_mask = None
        self.eval_quality = None
        self.eval_prior_norm = None
        self.eval_prior_weights = None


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
        prior_norm = (
            torch.from_numpy(data["prior_norm"].astype(np.float32))
            if "prior_norm" in keys
            else None
        )
        prior_weights = (
            torch.from_numpy(data["prior_weights"].astype(np.float32))
            if "prior_weights" in keys
            else None
        )
    if features.ndim != 2 or features.shape[0] != len(tokens):
        raise ValueError(
            f"invalid memory feature shape {tuple(features.shape)} for {len(tokens)} tokens"
        )
    if quality.numel() != len(tokens):
        raise ValueError(
            f"memory quality length {quality.numel()} != token count {len(tokens)}"
        )
    if prior_norm is not None and (
        prior_norm.ndim != 3 or prior_norm.shape[0] != len(tokens)
    ):
        raise ValueError(
            f"invalid prior_norm shape {tuple(prior_norm.shape)} for {len(tokens)} tokens"
        )
    if prior_weights is not None and (
        prior_weights.ndim != 2 or prior_weights.shape[0] != len(tokens)
    ):
        raise ValueError(
            f"invalid prior_weights shape {tuple(prior_weights.shape)} for {len(tokens)} tokens"
        )
    index = {token: position for position, token in enumerate(tokens)}
    return {
        "tokens": tokens,
        "index": index,
        "features": features,
        "quality": quality,
        "prior_norm": prior_norm,
        "prior_weights": prior_weights,
    }


def lookup_memory_bank(
    bank: Dict[str, Any], tokens: Iterable[str], device
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    token_list = [str(token) for token in tokens]
    batch = len(token_list)
    feature_dim = int(bank["features"].shape[1])
    features = torch.zeros((batch, feature_dim), dtype=torch.float32)
    mask = torch.zeros((batch,), dtype=torch.bool)
    quality = torch.zeros((batch,), dtype=torch.float32)
    bank_prior_norm = bank.get("prior_norm")
    bank_prior_weights = bank.get("prior_weights")
    prior_norm = None
    prior_weights = None
    if bank_prior_norm is not None:
        prior_norm = torch.zeros(
            (batch,) + tuple(bank_prior_norm.shape[1:]), dtype=torch.float32
        )
    if bank_prior_weights is not None:
        prior_weights = torch.zeros(
            (batch,) + tuple(bank_prior_weights.shape[1:]), dtype=torch.float32
        )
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
        if prior_norm is not None:
            prior_norm[row] = bank_prior_norm[position]
        if prior_weights is not None:
            prior_weights[row] = bank_prior_weights[position]
    return (
        features.to(device=device),
        mask.to(device=device),
        quality.to(device=device),
        None if prior_norm is None else prior_norm.to(device=device),
        None if prior_weights is None else prior_weights.to(device=device),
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
                features, mask, quality, prior_norm, prior_weights = lookup_memory_bank(
                    memory_bank, tokens, model.device
                )
                cond["memory_features"] = features
                cond["memory_mask"] = mask
                cond["memory_quality"] = quality
                if prior_norm is not None:
                    cond["memory_prior_norm"] = prior_norm
                if prior_weights is not None:
                    cond["memory_prior_weights"] = prior_weights
            return cond

        model.build_action_condition = build_action_condition_with_memory
        original_expand = model.expand_condition

        def expand_condition_with_memory(cond, group_size):
            expanded = original_expand(cond, group_size)
            repeat = int(group_size)
            for key in (
                "memory_features",
                "memory_mask",
                "memory_quality",
                "memory_prior_norm",
                "memory_prior_weights",
            ):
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
                with adapter.activate(
                    features,
                    mask,
                    cond.get("memory_quality"),
                    cond.get("memory_prior_norm"),
                    cond.get("memory_prior_weights"),
                ):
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
            with adapter.activate(
                features,
                mask,
                runtime.eval_quality,
                runtime.eval_prior_norm,
                runtime.eval_prior_weights,
            ):
                return original_predict(*args, **kwargs)

        model._predict_action_noise_with_cache = predict_action_noise_with_cache_memory
    return runtime
