"""Gate that turns place-level static features into a rollout initialisation.

Formula
-------
Let ``z0`` be the true future clip of the current visit and ``m`` the latent clip
of an earlier visit to the same place.  Model the memory error as
``m - z0 ~ N(0, s^2 I)`` and the base sampler's prior as ``N(0, I)`` (latents are
unit-variance up to a global scale, which the calibration below removes).  Under
rectified flow the state at noise level ``sigma`` is

    x_sigma = (1 - sigma) * z0 + sigma * eps,        eps ~ N(0, I),

so a state built from the memory clip is

    x_sigma = (1 - sigma) * (m + delta) + sigma * eps.

Two independent unbiased estimates of ``z0`` are therefore available: the memory
``N(m + delta, s^2 I)`` and the prior ``N(0, I)``.  Their inverse-variance (MMSE)
combination gives the memory weight

    lambda = (1 / s^2) / (1 / s^2 + 1) = 1 / (1 + s^2),

and the flow convention fixes ``sigma = 1 - lambda = s^2 / (1 + s^2)``.  This is
the unique minimiser of ``E ||z0 - lambda * (m + delta) - (1 - lambda) * eps||^2``
when both estimates are unbiased.  ``lambda -> 1`` (pure memory) as ``s -> 0`` and
``lambda -> 0`` (the untouched base model) as ``s -> inf``, which is exactly the
monotone behaviour a familiarity score must have.

The gate predicts ``log s^2`` from static features, plus a low-rank spatio-temporal
correction ``delta`` that repairs the systematic part of the memory error (speed
offset, lateral shift, exposure).  ``delta`` is deliberately low-frequency: the
frozen DiT is responsible for the detail, the memory only has to supply the
schema.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import nn


class SchemaGate(nn.Module):
    """Static descriptor -> (memory correction, injection strength)."""

    LOG_S2_MIN = -4.0
    LOG_S2_MAX = 4.0

    def __init__(
        self,
        n_features: int = 10,
        hidden: int = 256,
        rank: int = 16,
        grid: Sequence[int] = (4, 6),
        channels: int = 48,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.rank = int(rank)
        self.grid = (int(grid[0]), int(grid[1]))
        self.channels = int(channels)

        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_std", torch.ones(n_features))

        self.trunk = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.strength_head = nn.Linear(hidden, 1)
        self.decoder = nn.Linear(hidden, rank * self.grid[0] * self.grid[1])
        self.to_channels = nn.Conv3d(rank, channels, kernel_size=1)
        # The scalar starts at 1 so the correction head gets the full gradient; the
        # zero-initialised convolution already makes ``delta`` exactly 0 at step 0.
        self.delta_scale = nn.Parameter(torch.tensor(1.0))

        # A zero-initialised correction keeps step 0 equal to the raw memory, so the
        # gate first learns *how much* to inject before learning *what* to correct.
        nn.init.zeros_(self.to_channels.weight)
        nn.init.zeros_(self.to_channels.bias)

    def fit_feature_stats(self, features: torch.Tensor) -> None:
        """Store the training-split mean/std used at inference."""
        mean = features.mean(dim=0)
        std = features.std(dim=0).clamp_min(1e-6)
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std)

    def normalize(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.feature_mean) / self.feature_std

    def refinement(self, hidden: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        """Low-frequency correction ``delta`` of shape ``[B, C, T, h, w]``."""
        batch = hidden.shape[0]
        channels, frames, height, width = (int(v) for v in shape)
        code = self.decoder(hidden).view(
            batch, self.rank, 1, self.grid[0], self.grid[1]
        )
        code = torch.nn.functional.interpolate(
            code, size=(frames, height, width), mode="trilinear", align_corners=False
        )
        return self.to_channels(code) * self.delta_scale

    def forward(
        self, features: torch.Tensor, latent_shape: Optional[Sequence[int]] = None
    ) -> Dict[str, torch.Tensor]:
        """Return the correction, the predicted log-variance and the strength.

        ``latent_shape`` is ``(C, T, h, w)``; when omitted only the scalar heads
        are evaluated, which is what the eval script needs for the controls.
        """
        hidden = self.trunk(self.normalize(features.float()))
        log_s2 = self.strength_head(hidden).squeeze(-1)
        log_s2 = log_s2.clamp(self.LOG_S2_MIN, self.LOG_S2_MAX)
        strength = torch.sigmoid(-log_s2)
        out = {"log_s2": log_s2, "strength": strength}
        if latent_shape is not None:
            out["delta"] = self.refinement(hidden, latent_shape)
        return out

    @torch.no_grad()
    def initialise(
        self,
        features: torch.Tensor,
        memory: torch.Tensor,
        first_frame: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Build ``x_sigma`` for inference from raw static features."""
        out = self.forward(features, latent_shape=memory.shape[1:])
        noise = torch.randn(
            memory.shape,
            generator=generator,
            device=memory.device,
            dtype=torch.float32,
        ).to(memory.dtype)
        state = memory_initial_state(
            memory, out["delta"], out["strength"], first_frame, noise
        )
        out["state"] = state
        out["sigma"] = 1.0 - out["strength"]
        return out


def memory_initial_state(
    memory: torch.Tensor,
    delta: torch.Tensor,
    strength: torch.Tensor,
    first_frame: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """``x_sigma = lambda * (m + delta) + (1 - lambda) * eps`` with frame 0 pinned.

    ``lambda`` is the strength predicted by :class:`SchemaGate` and equals the
    noise level ``1 - sigma`` of the rectified-flow state, so the returned tensor
    can be fed straight into the frozen model's denoiser at ``sigma = 1 - lambda``.
    """
    lam = strength.reshape(-1, 1, 1, 1, 1).to(memory.dtype)
    delta = delta.to(memory.dtype)
    state = lam * (memory + delta) + (1.0 - lam) * noise
    state[:, :, 0:1] = first_frame
    return state


def sigma_from_strength(strength: torch.Tensor) -> float:
    """Noise level that matches a strength value (used to build the schedule)."""
    return float(1.0 - float(strength.reshape(-1)[0].item()))


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))
