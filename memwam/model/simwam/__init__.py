"""Frozen SimWAM host adapters and interface."""

from memwam.model.simwam.adapters import (
    LoRALinear,
    MemoryCrossAttentionAdapter,
    SimWAMMemoryBridge,
)

__all__ = [
    "LoRALinear",
    "MemoryCrossAttentionAdapter",
    "SimWAMMemoryBridge",
    "SimWAMMemWAM",
]


def __getattr__(name: str):
    if name == "SimWAMMemWAM":
        from memwam.model.simwam.interface import SimWAMMemWAM

        return SimWAMMemWAM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
