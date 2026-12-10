"""Latent-space video metrics shared by the fast/slow rollout evaluations."""

from __future__ import annotations

import torch


def rel_l2(gen: torch.Tensor, real: torch.Tensor) -> float:
    """Relative L2 error over all frames except the conditioning frame."""
    g = gen[:, :, 1:].float()
    r = real[:, :, 1:].float()
    return float(torch.linalg.vector_norm(g - r) / torch.linalg.vector_norm(r))


def cosine(gen: torch.Tensor, real: torch.Tensor) -> float:
    """Cosine similarity over all frames except the conditioning frame."""
    g = gen[:, :, 1:].float().flatten()
    r = real[:, :, 1:].float().flatten()
    return float(torch.dot(g, r) / (torch.linalg.vector_norm(g) * torch.linalg.vector_norm(r)))
