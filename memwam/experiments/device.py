"""Device resolution and model placement checks."""

from __future__ import annotations

import torch


def resolve_device(requested: str) -> torch.device:
    """Resolve the requested device without silently falling back from CUDA."""
    value = str(requested)
    if value.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested but torch.cuda.is_available() is False"
            )
        return torch.device(value)
    return torch.device(value)


def describe_device(device: torch.device) -> str:
    """Human-readable device label including the CUDA model name."""
    if device.type != "cuda":
        return str(device)
    index = (
        device.index
        if device.index is not None
        else torch.cuda.current_device()
    )
    return f"{device} ({torch.cuda.get_device_name(index)})"


def assert_model_on_device(
    model: torch.nn.Module, device: torch.device
) -> torch.device:
    """Raise when any model parameter or buffer is not on ``device``."""
    for name, parameter in model.named_parameters():
        if parameter.device != device:
            raise RuntimeError(
                f"parameter {name} is on {parameter.device}, expected {device}"
            )
    for name, buffer in model.named_buffers():
        if buffer.device != device:
            raise RuntimeError(
                f"buffer {name} is on {buffer.device}, expected {device}"
            )
    return device
