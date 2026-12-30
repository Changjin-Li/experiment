"""Learned prototype assignment and balancing utilities."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def sinkhorn_assign(logits: torch.Tensor, iterations: int = 3) -> torch.Tensor:
    """Balanced row-stochastic assignment via rectangular Sinkhorn."""
    log_q = logits.float()
    batch, prototypes = log_q.shape
    target = math.log(max(float(batch), 1.0) / max(float(prototypes), 1.0))
    for _ in range(max(int(iterations), 1)):
        log_q = (
            log_q
            - torch.logsumexp(log_q, dim=0, keepdim=True)
            + target
        )
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    return torch.exp(log_q)


def assignment_balance_loss(usage: torch.Tensor) -> torch.Tensor:
    """KL divergence between mean prototype usage and uniform usage."""
    usage = usage.float().clamp_min(1e-8)
    uniform = 1.0 / max(float(usage.numel()), 1.0)
    return (usage * (usage.log() - math.log(uniform))).sum()


def diversity_loss(vectors: torch.Tensor) -> torch.Tensor:
    """Penalize cosine redundancy among learned prototype vectors."""
    normalized = F.normalize(vectors.float(), dim=-1)
    similarity = normalized @ normalized.T
    count = similarity.shape[0]
    if count <= 1:
        return similarity.new_zeros(())
    mask = ~torch.eye(
        count, device=similarity.device, dtype=torch.bool
    )
    return (similarity[mask] ** 2).mean()
