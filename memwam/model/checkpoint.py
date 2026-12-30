"""Compatible checkpoint loading for evolving MemWAM architectures."""

from __future__ import annotations

import torch


def load_state_dict_compatible(
    module: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> dict[str, list[str]]:
    """Load matching-shape checkpoint entries and skip obsolete ones."""
    current = module.state_dict()
    filtered = {}
    skipped = []
    for key, value in state_dict.items():
        target = current.get(key)
        if target is None or tuple(target.shape) != tuple(value.shape):
            skipped.append(key)
            continue
        filtered[key] = value
    report = module.load_state_dict(filtered, strict=False)
    return {
        "missing_keys": list(report.missing_keys),
        "unexpected_keys": skipped,
    }
