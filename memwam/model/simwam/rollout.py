"""Deterministic sampling helpers for memory-conditioned action rollouts."""

from __future__ import annotations

import hashlib

import torch


def deterministic_noise(
    seed: int,
    token: str,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Per-token noise reproducible across batches and worker orders."""
    digest = hashlib.sha256(f"{int(seed)}:{token}".encode("utf-8")).hexdigest()
    value = int(digest[:8], 16)
    generator = torch.Generator(device=device).manual_seed(value)
    return torch.randn(
        shape, generator=generator, device=device, dtype=torch.float32
    )
