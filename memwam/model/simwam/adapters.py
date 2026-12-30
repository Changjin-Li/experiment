"""Zero-initialized memory adapters and SimWAM interface hooks."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import MultiHeadAttention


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

    Real SimWAM inference runs its MoT layer loop without calling the block
    modules directly, so the bridge patches the MoT post-block hook when it is
    available and falls back to forward hooks on discovered block lists. With
    zero-initialized gates and no bound memory the baseline is unchanged.
    """

    def __init__(
        self,
        video_d_model: int | None = None,
        action_d_model: int | None = None,
        heads: int = 24,
        dropout: float = 0.05,
        d_model: int | None = None,
    ) -> None:
        super().__init__()
        if d_model is not None:
            if video_d_model is None:
                video_d_model = int(d_model)
            if action_d_model is None:
                action_d_model = int(d_model)
        if video_d_model is None or action_d_model is None:
            raise ValueError(
                "video_d_model and action_d_model must be provided"
            )
        self.video_d_model = int(video_d_model)
        self.action_d_model = int(action_d_model)
        self.video_adapter = MemoryCrossAttentionAdapter(
            self.video_d_model, heads, dropout=dropout
        )
        self.action_adapter = MemoryCrossAttentionAdapter(
            self.action_d_model, heads, dropout=dropout
        )
        self._active_video_memory: torch.Tensor | None = None
        self._active_action_memory: torch.Tensor | None = None
        self._active_mask: torch.Tensor | None = None
        self._handles: list = []
        self._modality_by_id: dict[int, str] = {}
        self._patched_mot = None

    def bind(
        self,
        memory_tokens: torch.Tensor | None,
        memory_mask: torch.Tensor | None = None,
        action_memory_tokens: torch.Tensor | None = None,
    ) -> None:
        self._active_video_memory = memory_tokens
        self._active_action_memory = (
            memory_tokens
            if action_memory_tokens is None
            else action_memory_tokens
        )
        self._active_mask = memory_mask

    def clear(self) -> None:
        self._active_video_memory = None
        self._active_action_memory = None
        self._active_mask = None

    @contextmanager
    def with_memory(
        self,
        memory_tokens: torch.Tensor | None,
        memory_mask: torch.Tensor | None = None,
        action_memory_tokens: torch.Tensor | None = None,
    ):
        previous = (
            self._active_video_memory,
            self._active_action_memory,
            self._active_mask,
        )
        self.bind(memory_tokens, memory_mask, action_memory_tokens)
        try:
            yield self
        finally:
            (
                self._active_video_memory,
                self._active_action_memory,
                self._active_mask,
            ) = previous

    def _adapter(self, modality: str) -> MemoryCrossAttentionAdapter:
        return (
            self.action_adapter
            if modality == "action"
            else self.video_adapter
        )

    def _memory_for(self, modality: str) -> torch.Tensor | None:
        return (
            self._active_action_memory
            if modality == "action"
            else self._active_video_memory
        )

    def _apply_active_memory(
        self,
        hidden: torch.Tensor,
        modality: str | None,
    ) -> torch.Tensor:
        memory = self._memory_for(modality or "video")
        if (
            modality is None
            or memory is None
            or not torch.is_tensor(hidden)
            or hidden.ndim != 3
        ):
            return hidden
        adapter = self._adapter(modality)
        if (
            not self.training
            and float(adapter.gate.detach().abs().max()) == 0.0
        ):
            return hidden
        batch = hidden.shape[0]
        if memory.shape[0] == 1 and batch > 1:
            memory = memory.expand(batch, -1, -1)
        if memory.shape[0] != batch:
            return hidden
        mask = self._active_mask
        if mask is not None and mask.shape[0] == 1 and batch > 1:
            mask = mask.expand(batch, -1)
        original_dtype = hidden.dtype
        updated = adapter(
            hidden.float(),
            memory.to(device=hidden.device).float(),
            memory_mask=mask,
        )
        return updated.to(original_dtype)

    def _make_hook(self, modality: str):
        def hook(module, inputs, output):
            if self._memory_for(modality) is None:
                return output
            if isinstance(output, tuple):
                if not output:
                    return output
                first = self._apply_active_memory(output[0], modality)
                return (first,) + tuple(output[1:])
            return self._apply_active_memory(output, modality)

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
        if self._patched_mot is not None:
            mot, original = self._patched_mot
            mot._apply_expert_post_block = original
            self._patched_mot = None
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._modality_by_id.clear()

    def _discover_blocks(
        self, model: nn.Module
    ) -> tuple[list[nn.Module], list[nn.Module]]:
        video_blocks = []
        action_blocks = []
        seen = set()
        for name, module in model.named_modules():
            if not hasattr(module, "blocks"):
                continue
            blocks = list(getattr(module, "blocks", []))
            if not blocks:
                continue
            lowered = f"{name}.{type(module).__name__}".lower()
            if "video" in lowered and (
                "dit" in lowered or "expert" in lowered
            ):
                modality = "video"
                target = video_blocks
            elif "action" in lowered and (
                "dit" in lowered or "expert" in lowered
            ):
                modality = "action"
                target = action_blocks
            else:
                continue
            for block in blocks:
                if id(block) in seen:
                    continue
                seen.add(id(block))
                target.append(block)
                self._modality_by_id[id(block)] = modality
        return video_blocks, action_blocks

    def attach_simwam(self, model: nn.Module) -> None:
        """Discover and attach to video/action DiT blocks."""
        video_blocks, action_blocks = self._discover_blocks(model)
        mot = getattr(model, "mot", None)
        if (
            mot is not None
            and hasattr(mot, "_apply_expert_post_block")
            and self._modality_by_id
        ):
            original = mot._apply_expert_post_block
            bridge = self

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
                output = original(
                    block=block,
                    residual_x=residual_x,
                    mixed_attn_out=mixed_attn_out,
                    gate_msa=gate_msa,
                    shift_mlp=shift_mlp,
                    scale_mlp=scale_mlp,
                    gate_mlp=gate_mlp,
                    context_payload=context_payload,
                )
                modality = bridge._modality_by_id.get(id(block))
                return bridge._apply_active_memory(output, modality)

            mot._apply_expert_post_block = post_with_memory
            self._patched_mot = (mot, original)
            return
        if video_blocks:
            self.attach_blocks(video_blocks, "video")
        if action_blocks:
            self.attach_blocks(action_blocks, "action")

    def trainable_parameters(self):
        return list(self.parameters())
