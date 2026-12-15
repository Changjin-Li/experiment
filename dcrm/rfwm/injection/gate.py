"""Gate that turns a scenario descriptor into the rollout initialisation.

Formula
-------
Two estimators of the future clip ``z0`` are available at rollout time: the
remembered clip of an earlier visit, ``m + delta``, and the frozen model itself,
conditioned on the current frame and the ego state.  Write their errors as
``s_mem^2`` and ``s_base^2``.  The inverse-variance (MMSE) combination of two
unbiased estimators gives the memory weight

    lambda = (1 / s_mem^2) / (1 / s_mem^2 + 1 / s_base^2)
           = s_base^2 / (s_mem^2 + s_base^2)
           = sigmoid(log s_base^2 - log s_mem^2).

``lambda`` is the total memory retention handed to
:func:`dcrm.rfwm.injection.delivery.denoise_with_memory`, which delivers it as
per-step guidance with that total budget (and can optionally turn guidance off
in a low-noise regime); ``lambda -> 0`` recovers the base model and
``lambda -> 1`` trusts the memory completely.  The earlier implementation
weighted the memory against the sampler prior ``N(0, I)``; that prior is far
weaker than the conditioned model,
which is why its optimal strength (0.59) was well above the measured optimum
(0.2-0.3).

The gate predicts both log-variances from the scenario descriptor and derives
``lambda`` analytically, so the strength is never a free scalar: it is a function
of the scene.  ``delta`` is a low-rank, low-frequency correction of the memory
clip; a zero-initialised convolution makes it exactly zero at step 0.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import nn

_LAMBDA_MIN = 0.02
_LAMBDA_MAX = 0.50


class SchemaGate(nn.Module):
    """Scenario descriptor -> (strength, memory correction)."""

    LOG_VAR_MIN = -6.0
    LOG_VAR_MAX = 6.0
    LAMBDA_MIN = _LAMBDA_MIN
    LAMBDA_MAX = _LAMBDA_MAX

    def __init__(
        self,
        n_features: int = 9,
        hidden: int = 256,
        rank: int = 16,
        grid: Sequence[int] = (4, 6),
        channels: int = 48,
        init_strength: float = 0.2,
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
        self.mem_head = nn.Linear(hidden, 1)
        self.base_head = nn.Linear(hidden, 1)
        # ``rank=0`` builds a strength-only gate: the action branch needs no latent
        # correction, only the inverse-variance weight.
        self.has_delta = self.rank > 0
        if self.has_delta:
            self.decoder = nn.Linear(hidden, rank * self.grid[0] * self.grid[1])
            self.to_channels = nn.Conv3d(rank, channels, kernel_size=1)
            # The scalar starts at 1 so the correction head gets the full gradient; the
            # zero-initialised convolution already makes ``delta`` exactly 0 at step 0.
            self.delta_scale = nn.Parameter(torch.tensor(1.0))

        init_strength = float(min(max(init_strength, _LAMBDA_MIN), _LAMBDA_MAX))
        logit = torch.log(torch.tensor(init_strength / (1.0 - init_strength)))
        with torch.no_grad():
            # lambda = sigmoid(log_var_base - log_var_mem), so a negative memory
            # log-variance is what raises the weight on the memory.
            self.mem_head.bias.fill_(-float(logit))
            self.base_head.bias.zero_()
        if self.has_delta:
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
        if not self.has_delta:
            raise ValueError("this gate was built without a correction head (rank=0)")
        batch = hidden.shape[0]
        _, frames, height, width = (int(v) for v in shape)
        code = self.decoder(hidden).view(batch, self.rank, 1, self.grid[0], self.grid[1])
        code = torch.nn.functional.interpolate(
            code, size=(frames, height, width), mode="trilinear", align_corners=False
        )
        return self.to_channels(code) * self.delta_scale

    def forward(
        self, features: torch.Tensor, latent_shape: Optional[Sequence[int]] = None
    ) -> Dict[str, torch.Tensor]:
        """Return the correction, the two log-variances and the derived strength.

        ``latent_shape`` is ``(C, T, h, w)``; when omitted only the heads are
        evaluated, which is what the evaluation controls need.
        """
        hidden = self.trunk(self.normalize(features.float()))
        log_var_mem = self.mem_head(hidden).squeeze(-1)
        log_var_base = self.base_head(hidden).squeeze(-1)
        log_var_mem = log_var_mem.clamp(self.LOG_VAR_MIN, self.LOG_VAR_MAX)
        log_var_base = log_var_base.clamp(self.LOG_VAR_MIN, self.LOG_VAR_MAX)
        logit = log_var_base - log_var_mem
        logit = logit.clamp(
            float(torch.logit(torch.tensor(self.LAMBDA_MIN))),
            float(torch.logit(torch.tensor(self.LAMBDA_MAX))),
        )
        out = {
            "log_var_mem": log_var_mem,
            "log_var_base": log_var_base,
            "strength": torch.sigmoid(logit),
        }
        if latent_shape is not None:
            out["delta"] = self.refinement(hidden, latent_shape)
        return out


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def preference_loss(
    strength: torch.Tensor,
    error_low: torch.Tensor,
    error_high: torch.Tensor,
    label_low: float,
    label_high: float,
    margin: float = 0.02,
) -> torch.Tensor:
    """Paired preference between two labelled strengths, as a hinge on ``strength``.

    ``error_low`` / ``error_high`` are the rollout errors measured at ``label_low``
    and ``label_high``. When the higher strength won the pair the predicted
    strength has to clear the lower label, and vice versa. The comparison is
    between *labels*, so applying the penalty to the prediction is what gives the
    term a gradient -- a loss written on the labels alone is a constant.
    """
    prefer_high = (error_high < error_low).to(strength.dtype)
    return torch.mean(
        prefer_high * torch.relu(label_low - strength + margin)
        + (1.0 - prefer_high) * torch.relu(strength - label_high + margin)
    )
