"""Trainable video cross-attention adapter for the frozen action expert.

The pretrained action expert cannot use video through the MoT joint attention
(GT-video control: PDM unchanged). This adapter adds an explicit action->video
cross-attention before the action head, trained end-to-end with the action loss.
Everything else stays frozen.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class VideoCrossAttentionAdapter(nn.Module):
    def __init__(self, action_dim: int = 1024, video_dim: int = 3072, num_heads: int = 8, head_dim: int = 128):
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)
        self.norm = nn.LayerNorm(action_dim)
        self.q = nn.Linear(action_dim, self.h * self.d, bias=False)
        self.k = nn.Linear(video_dim, self.h * self.d, bias=False)
        self.v = nn.Linear(video_dim, self.h * self.d, bias=False)
        self.o = nn.Linear(self.h * self.d, action_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        """x: [B, L, action_dim]; video: [B, S, video_dim]."""
        b, l, _ = x.shape
        q = self.q(self.norm(x)).view(b, l, self.h, self.d).transpose(1, 2)
        k = self.k(video).view(b, -1, self.h, self.d).transpose(1, 2)
        v = self.v(video).view(b, -1, self.h, self.d).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, l, self.h * self.d)
        return x + torch.tanh(self.gate) * self.o(out)
