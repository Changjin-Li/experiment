"""Learned memory prior: turn a remembered clip into a rollout initialization.

The frozen video DiT samples a clip by integrating its own velocity field from
``x_sigma = (1 - sigma) z0 + sigma eps`` down to zero.  ``z0`` is what the scene
is *started from*: Gaussian noise for an unfamiliar place, the remembered clip
for a familiar one.  Raw memory is only an approximation of the current visit,
so this module learns a gated correction

    z0 = z_mem + g * delta,   g = sigmoid(.),  delta = 0 at init,

i.e. it starts exactly at the raw memory prior and opens the gate only where a
correction lowers the training objective below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

META_NAMES = (
    "mem_ade_raw",
    "dpos",
    "dyaw",
    "speed_ratio",
    "time_gap",
    "n_mem",
    "speed",
    "accel",
)

# Candidate starting noise levels the level head chooses among.  1.0 is pure
# noise (the memory is ignored), small values keep most of the remembered clip.
LEVELS = (0.5, 0.7, 0.85, 1.0)


@dataclass
class MemoryPriorConfig:
    """Shape and width of the gate.  ``channels``/``frames`` follow the VAE latent."""

    channels: int = 48
    frames: int = 3
    hidden: int = 128
    meta_dim: int = len(META_NAMES)
    levels: Tuple[float, ...] = LEVELS


def meta_features(record: Dict) -> np.ndarray:
    """Retrieval-quality features of one memory match, scaled to O(1).

    Every entry is a monotone squashing of a raw record field, so the network
    sees comparable magnitudes regardless of speed units or recording gaps.
    """
    def clip(value: float, low: float, high: float) -> float:
        return float(min(max(value, low), high))

    values = (
        math.log1p(max(float(record.get("mem_ade_raw", 0.0)), 0.0)) / 3.0,
        math.log1p(abs(float(record.get("dpos", 0.0)))) / 2.0,
        clip(float(record.get("dyaw", 0.0)), -1.0, 1.0),
        math.log(clip(abs(float(record.get("speed_ratio", 1.0))), 0.2, 5.0)),
        math.log1p(abs(float(record.get("dt", 0.0))) / 3600.0) / 4.0,
        math.log1p(float(record.get("n_mem", 1))) / 5.0,
        clip(float(record.get("speed", 0.0)) / 15.0, 0.0, 2.0),
        clip(float(record.get("accel", 0.0)) / 5.0, -1.0, 1.0),
    )
    return np.asarray(values, dtype=np.float32)


class _ResidualBlock(nn.Module):
    """Pre-norm conv residual block; ``kernel`` decides whether time is mixed."""

    def __init__(self, hidden: int, kernel: Tuple[int, int, int]) -> None:
        super().__init__()
        padding = tuple(size // 2 for size in kernel)
        self.norm1 = nn.GroupNorm(8, hidden)
        self.conv1 = nn.Conv3d(hidden, hidden, kernel, padding=padding)
        self.norm2 = nn.GroupNorm(8, hidden)
        self.conv2 = nn.Conv3d(hidden, hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
        h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
        return x + h


class MemoryPriorGate(nn.Module):
    """Gated residual refiner mapping the remembered clip to a rollout prototype.

    Inputs are the memory clip latent ``z_mem`` ``[B, C, T, h, w]``, the current
    first-frame latent ``z_first`` ``[B, C, 1, h, w]`` and retrieval-quality
    features ``meta`` ``[B, meta_dim]``.  The output has the same shape as
    ``z_mem`` with frame 0 replaced by ``z_first``, which is what the frozen
    model treats as the condition frame.

    Two gates are predicted from the same trunk:

    * ``gate`` ``[B, C, T, h, w]`` -- per-site trust map on the residual, i.e.
      *which content* of the memory needs correcting;
    * ``level`` ``[B, K]`` -- a distribution over the starting noise levels, i.e.
      *how much memory to keep* at all.  How familiar the scene looks decides
      this, so it cannot be a fixed constant: a low-familiarity retrieval should
      fall back towards pure noise instead of being copy-pasted into the ODE.
    """

    def __init__(self, config: Optional[MemoryPriorConfig] = None) -> None:
        super().__init__()
        self.config = config or MemoryPriorConfig()
        channels = self.config.channels
        hidden = self.config.hidden
        self.fuse = nn.Conv3d(2 * channels, hidden, 1)
        self.film = nn.Linear(self.config.meta_dim, 2 * hidden)
        self.block_spatial = _ResidualBlock(hidden, (1, 3, 3))
        self.block_time = _ResidualBlock(hidden, (3, 1, 1))
        self.delta = nn.Conv3d(hidden, channels, 1)
        self.gate_channel = nn.Conv3d(hidden, channels, 1)
        self.gate_spatial = nn.Conv3d(hidden, 1, 1)
        self.level_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.SiLU(),
            nn.Linear(64, len(self.config.levels)),
        )
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.register_buffer(
            "levels", torch.tensor(self.config.levels, dtype=torch.float32), persistent=False
        )

    def forward(
        self, z_mem: torch.Tensor, z_first: torch.Tensor, meta: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = z_mem.dtype
        memory = z_mem.float()
        condition = z_first.float().expand(-1, -1, memory.shape[2], -1, -1)
        x = self.fuse(torch.cat([memory, condition], dim=1))
        scale, shift = self.film(meta.float()).chunk(2, dim=-1)
        x = x * (1.0 + scale[..., None, None, None]) + shift[..., None, None, None]
        x = self.block_time(self.block_spatial(x))
        delta = self.delta(x)
        gate = torch.sigmoid(self.gate_channel(x) + self.gate_spatial(x))
        prototype = memory + gate * delta
        prototype = torch.cat([z_first.float(), prototype[:, :, 1:]], dim=2)
        pooled = x.mean(dim=(2, 3, 4))
        level = torch.softmax(self.level_head(pooled), dim=-1)
        return prototype.to(dtype=dtype), gate, level

    def injection_level(self, level: torch.Tensor) -> torch.Tensor:
        """Expected starting noise level ``sigma_hat`` per sample, shape ``[B]``."""
        return (level.float() * self.levels.to(level.device)).sum(dim=-1)

    @property
    def n_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def load_gate(checkpoint: str, device: str = "cpu") -> MemoryPriorGate:
    """Restore a trained gate from ``torch.save``d weights."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = MemoryPriorConfig(**payload["config"]) if "config" in payload else MemoryPriorConfig()
    gate = MemoryPriorGate(config)
    gate.load_state_dict(payload["state_dict"] if "state_dict" in payload else payload)
    return gate.to(device=device).eval()
