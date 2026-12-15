"""Decision-theoretic scenario gate for video memory delivery.

The previous gate combined two estimators with the inverse-variance formula
``lambda = s_base^2 / (s_mem^2 + s_base^2)``.  That formula assumes the
remembered clip and the base rollout are unbiased and uncorrelated estimates of
the future; both assumptions fail (the low-pass memory is biased and both
estimators share the current frame).  This gate instead learns a policy directly
over a grid of memory strengths from rollouts of the deployed operator:

* candidate ``0`` is abstention and reproduces the base rollout;
* for every memory candidate the gate predicts the objective improvement over
  the base metric, trained by regression against measured deployment rollouts;
* inference selects the candidate with the largest predicted improvement that
  clears the calibrated ``abstain_margin``; otherwise it selects candidate 0,
  so ``strength`` can be exactly zero;
* a low-rank correction head predicts ``delta`` for the selected memory target.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import nn


class PolicyGate(nn.Module):
    """Scenario descriptor -> (candidate strength including abstention, correction)."""

    def __init__(
        self,
        n_features: int = 9,
        hidden: int = 256,
        strengths: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
        rank: int = 16,
        grid: Sequence[int] = (4, 6),
        channels: int = 48,
    ) -> None:
        super().__init__()
        grid_values = tuple(float(value) for value in strengths)
        if len(grid_values) < 2 or grid_values[0] != 0.0:
            raise ValueError("strengths must start at 0 (the abstain candidate)")
        if any(right <= left for left, right in zip(grid_values, grid_values[1:])):
            raise ValueError("strengths must be strictly increasing")
        self.n_features = int(n_features)
        self.strengths = grid_values
        self.grid = (int(grid[0]), int(grid[1]))
        self.channels = int(channels)
        self.rank = int(rank)

        self.register_buffer("strength_grid", torch.tensor(grid_values, dtype=torch.float32))
        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_std", torch.ones(n_features))
        self.register_buffer("objective_scale", torch.ones(1))
        self.register_buffer("abstain_margin", torch.zeros(1))

        self.trunk = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # One predicted improvement per non-abstain candidate, in scaled units.
        self.improvement_head = nn.Linear(hidden, len(grid_values) - 1)

        self.has_delta = self.rank > 0
        if self.has_delta:
            self.decoder = nn.Linear(hidden, self.rank * self.grid[0] * self.grid[1])
            self.to_channels = nn.Conv3d(self.rank, self.channels, kernel_size=1)
            self.delta_scale = nn.Parameter(torch.tensor(1.0))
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

    def improvement(self, features: torch.Tensor) -> torch.Tensor:
        """Predicted scaled improvements for candidates ``strengths[1:]``."""
        hidden = self.trunk(self.normalize(features.float()))
        return self.improvement_head(hidden)

    def refinement(self, hidden: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        """Low-frequency correction ``delta`` of shape ``[B, C, T, h, w]``."""
        if not self.has_delta:
            raise ValueError("this gate was built without a correction head (rank=0)")
        batch = hidden.shape[0]
        _, frames, height, width = (int(v) for v in shape)
        code = self.decoder(hidden).view(batch, self.rank, 1, self.grid[0], self.grid[1])
        code = torch.nn.functional.interpolate(
            code,
            size=(frames, height, width),
            mode="trilinear",
            align_corners=False,
        )
        return self.to_channels(code) * self.delta_scale

    def forward(
        self, features: torch.Tensor, latent_shape: Optional[Sequence[int]] = None
    ) -> Dict[str, torch.Tensor]:
        """Return the selected strength, predicted improvements and correction.

        ``latent_shape`` is ``(C, T, h, w)``; when omitted only the policy is
        evaluated, which is what the evaluation controls need.
        """
        hidden = self.trunk(self.normalize(features.float()))
        improvements = self.improvement_head(hidden)
        scores = torch.cat([torch.zeros_like(improvements[:, :1]), improvements], dim=1)
        best_score, best_index = scores.max(dim=1)
        abstain = best_score <= self.abstain_margin.to(best_score.dtype)
        index = torch.where(abstain, torch.zeros_like(best_index), best_index)
        strength = self.strength_grid.to(device=features.device)[index]
        out = {
            "strength": strength,
            "improvements": improvements,
            "best_index": index,
            "best_score": best_score,
        }
        if latent_shape is not None:
            out["delta"] = self.refinement(hidden, latent_shape)
        return out


def policy_gate_from_checkpoint(payload: dict) -> PolicyGate:
    """Rebuild the saved policy gate from a ``gate.pt`` payload."""
    if "strengths" not in payload:
        raise ValueError(
            "checkpoint is not a PolicyGate checkpoint; retrain with "
            "scripts/train_schema_gate.py"
        )
    arch = payload.get("arch", {})
    gate = PolicyGate(
        n_features=len(payload["feature_names"]),
        hidden=int(arch.get("hidden", 256)),
        strengths=payload["strengths"],
        rank=int(arch.get("rank", 16)),
        grid=tuple(arch.get("grid", (4, 6))),
        channels=int(arch.get("channels", 48)),
    )
    gate.load_state_dict(payload["state_dict"])
    return gate
