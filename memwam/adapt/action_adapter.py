"""Parameter-efficient LoRA adaptation of the SimWAM action expert."""

from __future__ import annotations

from contextlib import contextmanager
import os
import sys

import torch

from ..paths import SIMWAM_SRC


def _ensure_simwam_path() -> None:
    if SIMWAM_SRC not in sys.path:
        sys.path.insert(0, SIMWAM_SRC)


def apply_action_lora(simwam, cfg: dict | None = None) -> list[torch.nn.Parameter]:
    """Wrap selected action-expert projections with zero-initialized LoRA."""
    _ensure_simwam_path()
    from simwam.models.wan22.lora import apply_lora_to_module

    adapter_cfg = dict(cfg or {})
    targets = list(
        adapter_cfg.get("targets", ["q", "k", "v", "o"])
    )
    scope = str(adapter_cfg.get("scope", "cross_attn"))
    if scope.lower() not in ("all", "*"):
        selected = []
        for name, module in simwam.action_expert.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in targets and scope in name:
                selected.append(name)
        targets = selected
    if not targets:
        raise RuntimeError(
            f"no action-expert projections matched scope={scope} "
            f"targets={adapter_cfg.get('targets')}"
        )
    rank = int(adapter_cfg.get("rank", 8))
    alpha = float(adapter_cfg.get("alpha", 16.0))
    dropout = float(adapter_cfg.get("dropout", 0.0))
    count = apply_lora_to_module(
        simwam.action_expert,
        target_names=targets,
        r=rank,
        alpha=alpha,
        dropout=dropout,
    )
    if count <= 0:
        raise RuntimeError(
            f"no action-expert linear layers matched LoRA targets {targets}"
        )
    trainable = []
    for name, parameter in simwam.action_expert.named_parameters():
        is_lora = "lora_A" in name or "lora_B" in name
        parameter.requires_grad_(is_lora)
        if is_lora:
            trainable.append(parameter)
    return trainable


def lora_state_dict(simwam) -> dict[str, torch.Tensor]:
    """Return only LoRA adapter tensors from the action expert."""
    state = {}
    for key, value in simwam.action_expert.state_dict().items():
        if "lora_A" in key or "lora_B" in key:
            state[key] = value.detach().cpu().clone()
    return state


@contextmanager
def disable_action_lora(module):
    """Temporarily disable LoRA deltas to obtain frozen-planner references."""
    saved = []
    for child in module.modules():
        if hasattr(child, "scaling"):
            saved.append((child, child.scaling))
            child.scaling = 0.0
    try:
        yield
    finally:
        for child, scaling in saved:
            child.scaling = scaling


def load_action_lora(
    simwam,
    payload: dict | None,
    cfg: dict | None = None,
) -> list[torch.nn.Parameter]:
    """Apply LoRA and restore adapter tensors from a trained payload."""
    if not payload or not payload.get("action_lora_state_dict"):
        return []
    adapter_cfg = dict(
        payload.get("action_adapter_config")
        or cfg
        or {}
    )
    params = apply_action_lora(simwam, adapter_cfg)
    simwam.action_expert.load_state_dict(
        payload["action_lora_state_dict"], strict=False
    )
    for parameter in params:
        parameter.requires_grad_(False)
    return params
