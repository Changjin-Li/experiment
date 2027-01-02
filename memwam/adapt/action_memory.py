"""Planner-native action memory tower and per-layer gated memory adapters.

The module turns retrieved/structured memory items into horizon-aligned
memory evidence tokens and injects them into every frozen SimWAM action
expert block through a zero-initialized memory cross-attention adapter.
Each adapter keeps a null key/value sink with logit bias 0 so that closed
memory gates remove memory probability mass and exactly recover the base
action-expert residual path.
"""

from __future__ import annotations

from contextlib import contextmanager
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.blocks import ConditionBlock, MultiHeadAttention
from ..paths import SIMWAM_SRC


def _ensure_simwam_path() -> None:
    if SIMWAM_SRC not in sys.path:
        sys.path.insert(0, SIMWAM_SRC)


def _pad_items(tensor: torch.Tensor, top_m: int) -> torch.Tensor:
    if tensor.shape[1] > top_m:
        return tensor[:, :top_m]
    if tensor.shape[1] == top_m:
        return tensor
    pad_shape = list(tensor.shape)
    pad_shape[1] = top_m - tensor.shape[1]
    zeros = tensor.new_zeros(pad_shape)
    return torch.cat([tensor, zeros], dim=1)


def _pad_mask(mask: torch.Tensor, top_m: int) -> torch.Tensor:
    if mask.shape[1] > top_m:
        return mask[:, :top_m]
    if mask.shape[1] == top_m:
        return mask
    pad = top_m - mask.shape[1]
    return F.pad(mask, (0, pad), value=False)


class ActionMemoryTower(nn.Module):
    """Encode separate memory items into horizon-aligned action evidence tokens."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        key_dim: int = 128,
        register_tokens: int = 16,
        agent_steps: int = 8,
        agent_slots: int = 4,
        agent_feat: int = 6,
        memory_top_m: int = 4,
        action_horizon: int = 8,
        action_dim: int = 3,
        heads: int = 4,
        blocks: int = 1,
        hidden_dim: int = 256,
        gate_hidden: int = 128,
        dropout: float = 0.0,
        gate_init_bias: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
        self.register_tokens = int(register_tokens)
        self.agent_steps = int(agent_steps)
        self.agent_slots = int(agent_slots)
        self.agent_feat = int(agent_feat)
        self.memory_top_m = int(memory_top_m)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.num_tokens = self.memory_top_m + self.action_horizon
        state_dim = (
            self.register_tokens * self.d_model
            + self.agent_steps * self.agent_slots * self.agent_feat
            + self.key_dim
        )
        self.state_norm = nn.LayerNorm(state_dim)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, int(hidden_dim)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(hidden_dim), self.d_model),
        )
        self.action_step = nn.Linear(self.action_dim, self.d_model)
        self.action_step_embedding = nn.Parameter(
            torch.randn(1, 1, self.action_horizon, self.d_model) * 0.02
        )
        self.item_embedding = nn.Parameter(
            torch.randn(1, self.memory_top_m, 1, self.d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(2, self.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
                for _ in range(max(int(blocks), 1))
            ]
        )
        self.query_attn = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.query_norm = nn.LayerNorm(self.d_model)
        self.query_ffn = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.d_model, self.d_model),
        )
        self.horizon_queries = nn.Parameter(
            torch.randn(1, self.action_horizon, self.d_model) * 0.02
        )
        self.item_queries = nn.Parameter(
            torch.randn(1, self.memory_top_m, self.d_model) * 0.02
        )
        self.null_memory = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.scene_match_query = nn.Linear(self.d_model, self.d_model)
        self.gate_attn = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(2 * self.d_model),
            nn.Linear(2 * self.d_model, int(gate_hidden)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(gate_hidden), 1),
        )
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, float(gate_init_bias))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        *,
        scene_summary: torch.Tensor,
        memory: dict[str, torch.Tensor] | None,
        force_gate: float | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor] | None:
        if memory is None:
            return None
        batch = int(scene_summary.shape[0])
        device = scene_summary.device
        dtype = torch.float32
        top_m = self.memory_top_m
        item_counts = [
            int(memory[key].shape[1])
            for key in ("registers", "agents", "keys", "actions")
            if key in memory
        ]
        item_count = max(item_counts) if item_counts else 0
        registers = _pad_items(
            memory["registers"].float().reshape(
                batch, memory["registers"].shape[1], -1
            ),
            top_m,
        ).to(device=device, dtype=dtype)
        agents = _pad_items(
            memory["agents"].float().reshape(
                batch, memory["agents"].shape[1], -1
            ),
            top_m,
        ).to(device=device, dtype=dtype)
        if "keys" in memory:
            keys = _pad_items(
                memory["keys"].float(), top_m
            ).to(device=device, dtype=dtype)
        else:
            keys = torch.zeros(
                batch, top_m, self.key_dim, device=device, dtype=dtype
            )
        actions_raw = memory.get("actions")
        if actions_raw is None:
            actions = torch.zeros(
                batch,
                top_m,
                self.action_horizon,
                self.action_dim,
                device=device,
                dtype=dtype,
            )
            default_action_valid = torch.zeros(
                batch, item_count, device=device, dtype=torch.bool
            )
        else:
            actions = _pad_items(
                actions_raw.float(), top_m
            ).to(device=device, dtype=dtype)
            default_action_valid = torch.ones(
                batch, item_count, device=device, dtype=torch.bool
            )
        action_valid = memory.get("action_mask")
        if action_valid is None:
            action_valid = _pad_mask(default_action_valid, top_m)
        else:
            action_valid = _pad_mask(
                action_valid.bool().to(device=device), top_m
            )
        state_valid = memory.get("state_mask")
        if state_valid is None:
            state_valid = _pad_mask(
                torch.ones(
                    batch,
                    item_count,
                    device=device,
                    dtype=torch.bool,
                ),
                top_m,
            )
        else:
            state_valid = _pad_mask(
                state_valid.bool().to(device=device), top_m
            )
        state_input = torch.cat([registers, agents, keys], dim=-1)
        state_tokens = (
            self.state_mlp(self.state_norm(state_input))
            + self.item_embedding[:, :top_m, 0]
            + self.type_embedding[0]
        ).unsqueeze(2)
        action_tokens = (
            self.action_step(actions)
            + self.action_step_embedding[:, :, : self.action_horizon]
            + self.item_embedding[:, :top_m]
            + self.type_embedding[1]
        )
        item_tokens = torch.cat([state_tokens, action_tokens], dim=2)
        item_mask = torch.cat(
            [
                state_valid.unsqueeze(2),
                action_valid.unsqueeze(2).expand(
                    batch, top_m, self.action_horizon
                ),
            ],
            dim=2,
        )
        tokens = item_tokens.reshape(batch, -1, self.d_model)
        token_mask = item_mask.reshape(batch, -1)
        for block in self.blocks:
            tokens = block(
                tokens,
                self_mask=token_mask,
            )
        queries = torch.cat(
            [
                self.item_queries.expand(batch, -1, -1),
                self.horizon_queries.expand(batch, -1, -1),
            ],
            dim=1,
        )
        keys_with_null = torch.cat(
            [
                tokens,
                self.null_memory.expand(batch, -1, -1).to(
                    device=device, dtype=dtype
                ),
            ],
            dim=1,
        )
        mask_with_null = torch.cat(
            [
                token_mask,
                torch.ones(batch, 1, device=device, dtype=torch.bool),
            ],
            dim=1,
        )
        attended = self.query_attn(
            self.query_norm(queries),
            keys_with_null,
            key_mask=mask_with_null,
        )
        queries = queries + self.dropout(attended)
        queries = queries + self.dropout(
            self.query_ffn(queries)
        )
        item_out = queries[:, :top_m]
        horizon_out = queries[:, top_m :]
        out = torch.cat([item_out, horizon_out], dim=1)
        has_memory = (
            state_valid | action_valid
        ).any(dim=1, keepdim=True)
        out_mask = torch.cat(
            [
                state_valid | action_valid,
                has_memory.expand(batch, self.action_horizon),
            ],
            dim=1,
        )
        scene_query = self.scene_match_query(
            scene_summary.float().to(device=device, dtype=dtype)
        ).unsqueeze(1)
        match_embedding = self.gate_attn(
            scene_query, out, key_mask=out_mask
        ).expand(batch, self.num_tokens, -1)
        gate_logits = self.gate_head(
            torch.cat([out, match_embedding], dim=-1)
        ).squeeze(-1)
        gate = torch.sigmoid(gate_logits)
        if force_gate is not None:
            forced = torch.as_tensor(
                force_gate, device=device, dtype=dtype
            )
            if forced.ndim == 0:
                gate = forced.expand_as(gate)
            else:
                gate = forced.to(device=device, dtype=dtype)
                if gate.shape != (batch, self.num_tokens):
                    gate = gate.reshape(batch, self.num_tokens)
            gate_logits = gate.clamp_min(1e-6).log()
        return {
            "tokens": out,
            "token_mask": out_mask,
            "gate": gate,
            "gate_logits": gate_logits,
        }


class LayerMemoryCrossAttention(nn.Module):
    """Low-rank gated memory cross-attention adapter for one action block."""

    def __init__(
        self,
        *,
        hidden_dim: int = 1024,
        d_mem: int = 128,
        num_heads: int = 8,
        rank: int = 32,
        query_steps: int = 8,
        num_tokens: int = 12,
        dropout: float = 0.0,
        layer_gate_bias_init: float = 0.0,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} not divisible by heads={num_heads}"
            )
        self.hidden_dim = int(hidden_dim)
        self.d_mem = int(d_mem)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.query_steps = int(query_steps)
        self.num_tokens = int(num_tokens)
        self.scaling = 1.0
        self.residual_scale = float(residual_scale)
        self.x_norm = nn.LayerNorm(self.hidden_dim)
        self.mem_norm = nn.LayerNorm(self.d_mem)
        self.q_down = nn.Linear(self.hidden_dim, int(rank), bias=False)
        self.q_up = nn.Linear(int(rank), self.hidden_dim, bias=False)
        self.k_down = nn.Linear(self.d_mem, int(rank), bias=False)
        self.k_up = nn.Linear(int(rank), self.hidden_dim, bias=False)
        self.v_down = nn.Linear(self.d_mem, int(rank), bias=False)
        self.v_up = nn.Linear(int(rank), self.hidden_dim, bias=False)
        self.out_down = nn.Linear(self.hidden_dim, int(rank), bias=False)
        self.out_up = nn.Linear(int(rank), self.hidden_dim, bias=True)
        nn.init.zeros_(self.out_up.weight)
        nn.init.zeros_(self.out_up.bias)
        self.layer_token_bias = nn.Parameter(
            torch.zeros(self.num_tokens)
        )
        self.layer_gate_bias = nn.Parameter(
            torch.tensor(float(layer_gate_bias_init), dtype=torch.float32)
        )
        self.time_bias = nn.Parameter(
            torch.zeros(self.query_steps, self.num_tokens)
        )
        self.dropout_p = float(dropout)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        memory_payload: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        batch, steps, _ = x.shape
        if steps != self.query_steps:
            raise ValueError(
                f"action steps {steps} != adapter query_steps {self.query_steps}"
            )
        tokens = memory_payload["tokens"].float()
        if tokens.shape[1] != self.num_tokens:
            raise ValueError(
                f"memory tokens {tokens.shape[1]} != adapter num_tokens {self.num_tokens}"
            )
        gate = memory_payload["gate"].float()
        token_mask = memory_payload.get("token_mask")
        hidden = self.x_norm(x.float())
        q = self.q_up(self.q_down(hidden)).view(
            batch, steps, self.num_heads, self.head_dim
        ).transpose(1, 2)
        mem = self.mem_norm(tokens)
        k = self.k_up(self.k_down(mem)).view(
            batch, tokens.shape[1], self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_up(self.v_down(mem)).view(
            batch, tokens.shape[1], self.num_heads, self.head_dim
        ).transpose(1, 2)
        null_k = torch.zeros(
            batch,
            self.num_heads,
            1,
            self.head_dim,
            device=q.device,
            dtype=q.dtype,
        )
        null_v = torch.zeros_like(null_k)
        k = torch.cat([k, null_k], dim=2)
        v = torch.cat([v, null_v], dim=2)
        log_gate = gate.clamp_min(1e-6).log().unsqueeze(1).unsqueeze(1)
        bias = (
            log_gate
            + self.layer_token_bias.float().view(1, 1, 1, -1)
            + self.layer_gate_bias.float()
            + self.time_bias.float().view(1, 1, steps, -1)
        )
        if token_mask is not None:
            valid = token_mask.bool()[:, None, None, :]
            bias = bias.masked_fill(~valid, -1.0e9)
        null_bias = torch.zeros(
            batch,
            1,
            steps,
            1,
            device=q.device,
            dtype=bias.dtype,
        )
        attn_bias = torch.cat([bias, null_bias], dim=-1)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(
            batch, steps, self.hidden_dim
        )
        if token_mask is not None:
            valid = token_mask.bool().float()
        else:
            valid = torch.ones_like(gate)
        gate_scale = (
            (gate * valid).sum(dim=1)
            / valid.sum(dim=1).clamp_min(1.0)
        ).clamp(1e-6, 1.0)
        delta = self.out_up(self.out_down(attended))
        delta = (
            delta
            * gate_scale.to(delta.dtype).unsqueeze(1).unsqueeze(-1)
            * self.residual_scale
        )
        if self.scaling != 1.0:
            delta = delta * self.scaling
        return x + self.dropout(delta).to(dtype=x.dtype)


def apply_action_memory(
    simwam,
    cfg: dict | None = None,
) -> list[torch.nn.Parameter]:
    """Attach the action memory tower and per-layer memory adapters."""
    _ensure_simwam_path()
    memory_cfg = dict(cfg or {})
    if not bool(memory_cfg.get("enabled", True)):
        return []
    if getattr(simwam, "action_memory_tower", None) is not None:
        return action_memory_parameters(simwam)
    device = simwam.device if hasattr(simwam, "device") else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    tower_cfg = {
        "d_model": int(memory_cfg.get("d_model", 128)),
        "key_dim": int(memory_cfg.get("key_dim", 128)),
        "register_tokens": int(memory_cfg.get("register_tokens", 16)),
        "agent_steps": int(memory_cfg.get("agent_steps", 8)),
        "agent_slots": int(memory_cfg.get("agent_slots", 4)),
        "agent_feat": int(memory_cfg.get("agent_feat", 6)),
        "memory_top_m": int(memory_cfg.get("memory_top_m", 4)),
        "action_horizon": int(memory_cfg.get("action_horizon", 8)),
        "action_dim": int(memory_cfg.get("action_dim", 3)),
        "heads": int(memory_cfg.get("heads", 4)),
        "blocks": int(memory_cfg.get("blocks", 1)),
        "hidden_dim": int(memory_cfg.get("hidden_dim", 256)),
        "gate_hidden": int(memory_cfg.get("gate_hidden", 128)),
        "dropout": float(memory_cfg.get("dropout", 0.0)),
        "gate_init_bias": float(memory_cfg.get("gate_init_bias", 1.0)),
    }
    tower = ActionMemoryTower(**tower_cfg).to(
        device=device, dtype=torch.float32
    )
    simwam.action_memory_tower = tower
    hidden_dim = int(
        getattr(simwam.action_expert, "hidden_dim", 1024)
    )
    blocks = list(simwam.action_expert.blocks)
    for block in blocks:
        block.memory_adapter = LayerMemoryCrossAttention(
            hidden_dim=hidden_dim,
            d_mem=tower.d_model,
            num_heads=int(memory_cfg.get("adapter_heads", 8)),
            rank=int(memory_cfg.get("adapter_rank", 32)),
            query_steps=tower.action_horizon,
            num_tokens=tower.num_tokens,
            dropout=float(memory_cfg.get("adapter_dropout", 0.0)),
            layer_gate_bias_init=float(
                memory_cfg.get("layer_gate_bias_init", 0.0)
            ),
            residual_scale=float(
                memory_cfg.get("adapter_residual_scale", 1.0)
            ),
        ).to(device=device, dtype=torch.float32)
    simwam.action_memory_config = memory_cfg
    return action_memory_parameters(simwam)


def action_memory_parameters(simwam) -> list[torch.nn.Parameter]:
    tower = getattr(simwam, "action_memory_tower", None)
    params: list[torch.nn.Parameter] = []
    if tower is not None:
        params.extend(tower.parameters())
    for block in simwam.action_expert.blocks:
        adapter = getattr(block, "memory_adapter", None)
        if adapter is not None:
            params.extend(adapter.parameters())
    return params


def build_action_memory_payload(
    simwam,
    scene_summary: torch.Tensor,
    memory: dict[str, torch.Tensor] | None,
    *,
    force_gate: float | torch.Tensor | None = None,
) -> dict[str, torch.Tensor] | None:
    tower = getattr(simwam, "action_memory_tower", None)
    if tower is None or memory is None:
        return None
    return tower(
        scene_summary=scene_summary,
        memory=memory,
        force_gate=force_gate,
    )


def action_memory_state_dict(simwam) -> dict:
    tower = getattr(simwam, "action_memory_tower", None)
    if tower is None:
        return {}
    state = {
        "tower": {
            key: value.detach().cpu().clone()
            for key, value in tower.state_dict().items()
        },
        "adapters": {},
    }
    for index, block in enumerate(simwam.action_expert.blocks):
        adapter = getattr(block, "memory_adapter", None)
        if adapter is None:
            continue
        state["adapters"][str(index)] = {
            key: value.detach().cpu().clone()
            for key, value in adapter.state_dict().items()
        }
    return state


@contextmanager
def disable_action_memory(simwam):
    """Temporarily turn off per-layer memory adapters."""
    saved = []
    for block in simwam.action_expert.blocks:
        adapter = getattr(block, "memory_adapter", None)
        if adapter is not None:
            saved.append((adapter, adapter.scaling))
            adapter.scaling = 0.0
    try:
        yield
    finally:
        for adapter, scaling in saved:
            adapter.scaling = scaling


def load_action_memory(
    simwam,
    payload: dict | None,
    cfg: dict | None = None,
) -> list[torch.nn.Parameter]:
    state = (
        payload.get("action_memory_state_dict")
        if payload
        else None
    )
    if not state:
        return []
    memory_cfg = dict(
        payload.get("action_memory_config")
        or cfg
        or {}
    )
    if memory_cfg:
        memory_cfg.setdefault("enabled", True)
    params = apply_action_memory(simwam, memory_cfg)
    simwam.action_memory_tower.load_state_dict(
        state["tower"], strict=True
    )
    for index, block in enumerate(simwam.action_expert.blocks):
        adapter = getattr(block, "memory_adapter", None)
        key = str(index)
        if adapter is None:
            continue
        adapter.load_state_dict(state["adapters"][key], strict=True)
    for parameter in params:
        parameter.requires_grad_(False)
    return params
