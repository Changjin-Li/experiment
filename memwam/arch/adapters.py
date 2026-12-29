"""Zero-initialized memory adapters and SimWAM interface hooks."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from memwam.arch.blocks import MultiHeadAttention


class MemoryCrossAttentionAdapter(nn.Module):
    """Gated cross-attention adapter injecting memory tokens into a block."""

    def __init__(
        self,
        d_model: int,
        heads: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(
            d_model, heads, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.gate = nn.Parameter(torch.zeros(1, 1, d_model))
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        hidden: torch.Tensor,
        memory_tokens: torch.Tensor,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        queried = self.attention(
            self.norm(hidden),
            memory_tokens,
            key_mask=memory_mask,
        )
        delta = self.gate * self.out_norm(self.dropout(queried))
        return hidden + delta


class LoRALinear(nn.Module):
    """Low-rank residual adapter around a frozen linear layer."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(float(rank), 1.0)
        self.down = nn.Linear(base.in_features, self.rank, bias=False)
        self.up = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + self.scaling * self.up(
            self.down(inputs)
        )


class SimWAMMemoryBridge(nn.Module):
    """Attach memory cross-attention adapters to frozen SimWAM DiT blocks.

    The bridge uses PyTorch forward hooks so the released SimWAM model code and
    checkpoint remain untouched. Calling the host without bound memory tokens
    reproduces the baseline exactly (zero-initialized gates).
    """

    def __init__(
        self,
        d_model: int = 768,
        heads: int = 8,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.video_adapter = MemoryCrossAttentionAdapter(
            d_model, heads, dropout=dropout
        )
        self.action_adapter = MemoryCrossAttentionAdapter(
            d_model, heads, dropout=dropout
        )
        self._active_memory: torch.Tensor | None = None
        self._active_mask: torch.Tensor | None = None
        self._handles: list = []
        self._modality_by_id: dict[int, str] = {}

    def bind(
        self,
        memory_tokens: torch.Tensor | None,
        memory_mask: torch.Tensor | None = None,
    ) -> None:
        self._active_memory = memory_tokens
        self._active_mask = memory_mask

    def clear(self) -> None:
        self._active_memory = None
        self._active_mask = None

    @contextmanager
    def with_memory(
        self,
        memory_tokens: torch.Tensor | None,
        memory_mask: torch.Tensor | None = None,
    ):
        previous_tokens = self._active_memory
        previous_mask = self._active_mask
        self.bind(memory_tokens, memory_mask)
        try:
            yield self
        finally:
            self._active_memory = previous_tokens
            self._active_mask = previous_mask

    def _adapter(self, modality: str) -> MemoryCrossAttentionAdapter:
        return (
            self.action_adapter
            if modality == "action"
            else self.video_adapter
        )

    def _make_hook(self, modality: str):
        def hook(module, inputs, output):
            if self._active_memory is None:
                return output
            tensors = output if isinstance(output, tuple) else (output,)
            if not tensors:
                return output
            hidden = tensors[0]
            if not torch.is_tensor(hidden) or hidden.ndim != 3:
                return output
            batch = hidden.shape[0]
            memory = self._active_memory
            if memory.shape[0] == 1 and batch > 1:
                memory = memory.expand(batch, -1, -1)
            if memory.shape[0] != batch:
                return output
            mask = self._active_mask
            if mask is not None and mask.shape[0] == 1 and batch > 1:
                mask = mask.expand(batch, -1)
            updated = self._adapter(modality)(
                hidden, memory, memory_mask=mask
            )
            if isinstance(output, tuple):
                return (updated,) + tuple(output[1:])
            return updated

        return hook

    def attach_blocks(
        self, modules: list[nn.Module], modality: str
    ) -> None:
        hook = self._make_hook(modality)
        for module in modules:
            handle = module.register_forward_hook(hook)
            self._handles.append(handle)
            self._modality_by_id[id(module)] = modality

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._modality_by_id.clear()

    def attach_simwam(self, model: nn.Module) -> None:
        """Discover and attach to video/action DiT block lists if present."""
        video_blocks = []
        action_blocks = []
        for name, module in model.named_modules():
            if not hasattr(module, "blocks"):
                continue
            lowered = name.lower()
            if "video" in lowered and "dit" in lowered:
                video_blocks.extend(list(module.blocks))
            elif "action" in lowered and "dit" in lowered:
                action_blocks.extend(list(module.blocks))
        if video_blocks:
            self.attach_blocks(video_blocks, "video")
        if action_blocks:
            self.attach_blocks(action_blocks, "action")

    def trainable_parameters(self):
        return list(self.parameters())
