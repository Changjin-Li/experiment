"""Risk-sensitive shaped PDM reward wrapper for FlowGRPO.

The official scalar PDM reward couples progress and safety into one gate product,
which lets progress improvements hide regressions in NC, DAC or TTC under plain
GRPO.  This wrapper adds an explicit risk cost to each rollout reward and adapts
its Lagrangian multiplier online so the expected cost stays below a fixed budget
derived from the initial rollouts of the starting policy.
"""

from __future__ import annotations

import csv
import os
from typing import Any


class SafetyConstrainedPDMReward:
    """Wrap a PDM reward and subtract an adaptively weighted safety cost."""

    def __init__(
        self,
        base_reward: Any,
        *,
        nc_weight: float = 1.0,
        dac_weight: float = 1.0,
        ttc_weight: float = 1.0,
        comfort_weight: float = 0.25,
        lambda_init: float = 0.0,
        lambda_lr: float = 0.5,
        lambda_max: float = 3.0,
        cost_reduction: float = 0.15,
        ema_beta: float = 0.98,
        warmup_batches: int = 20,
        shaping: str = "additive",
        log_path: str = "",
    ) -> None:
        if shaping not in ("additive", "multiplicative"):
            raise ValueError(f"unknown shaping mode: {shaping}")
        self._base = base_reward
        self.shaping = shaping
        self.nc_weight = float(nc_weight)
        self.dac_weight = float(dac_weight)
        self.ttc_weight = float(ttc_weight)
        self.comfort_weight = float(comfort_weight)
        self.lambda_value = float(lambda_init)
        self.lambda_lr = float(lambda_lr)
        self.lambda_max = float(lambda_max)
        self.cost_reduction = float(cost_reduction)
        self.ema_beta = float(ema_beta)
        self.warmup_batches = max(int(warmup_batches), 1)
        self.log_path = str(log_path or "")
        self.batch_index = 0
        self._calib_costs: list[float] = []
        self.cost_ema: float | None = None
        self.target_cost: float | None = None
        self._log_handle = None
        self._log_writer = None
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            self._log_handle = open(self.log_path, "w", encoding="utf-8", newline="")
            self._log_writer = csv.writer(self._log_handle)
            self._log_writer.writerow(
                [
                    "batch",
                    "raw_reward",
                    "shaped_reward",
                    "cost",
                    "cost_ema",
                    "target_cost",
                    "lambda",
                    "nc",
                    "dac",
                    "ttc",
                    "comfort",
                ]
            )
            self._log_handle.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _risk_cost(self, matrix, torch):
        values = torch.nan_to_num(matrix, nan=0.0).clamp(0.0, 1.0)
        cost = (
            self.nc_weight * (1.0 - values[:, 0])
            + self.dac_weight * (1.0 - values[:, 1])
            + self.ttc_weight * (1.0 - values[:, 3])
            + self.comfort_weight * (1.0 - values[:, 4])
        )
        return cost, values

    def score_batch(self, actions, tokens, device=None, **kwargs):
        import torch

        raw = self._base.score_batch(actions, tokens, device=device, **kwargs)
        if not hasattr(self._base, "last_submetric_matrix"):
            return raw
        matrix = self._base.last_submetric_matrix(device=raw.device)
        if matrix.numel() == 0 or matrix.shape[0] != raw.shape[0]:
            return raw
        matrix = matrix.to(dtype=raw.dtype)
        cost, values = self._risk_cost(matrix, torch)
        cost_mean = float(cost.mean().item())
        raw_mean = float(raw.mean().item())
        self.batch_index += 1
        if self.target_cost is None:
            self._calib_costs.append(cost_mean)
            if self.batch_index >= self.warmup_batches:
                initial = sum(self._calib_costs) / max(len(self._calib_costs), 1)
                self.cost_ema = initial
                self.target_cost = initial * (1.0 - self.cost_reduction)
            lam = 0.0
        else:
            assert self.cost_ema is not None
            self.cost_ema = (
                self.ema_beta * self.cost_ema + (1.0 - self.ema_beta) * cost_mean
            )
            lam = self.lambda_value
        if self.shaping == "multiplicative":
            # Risk-sensitive exponential tilt: keeps rewards bounded in [0, raw] and
            # decays risky trajectories without injecting large negative offsets that
            # distort group-relative advantages.
            shaped = raw * torch.exp(-lam * cost)
        else:
            shaped = raw - lam * cost
        if self.target_cost is not None and self.cost_ema is not None:
            delta = self.lambda_lr * (self.cost_ema - self.target_cost)
            self.lambda_value = min(
                self.lambda_max, max(0.0, self.lambda_value + delta)
            )
        if self._log_writer is not None and self.batch_index % 10 == 0:
            self._log_writer.writerow(
                [
                    self.batch_index,
                    round(raw_mean, 6),
                    round(float(shaped.mean().item()), 6),
                    round(cost_mean, 6),
                    round(float(self.cost_ema or 0.0), 6),
                    round(float(self.target_cost or 0.0), 6),
                    round(float(self.lambda_value), 6),
                    round(float(values[:, 0].mean().item()), 4),
                    round(float(values[:, 1].mean().item()), 4),
                    round(float(values[:, 3].mean().item()), 4),
                    round(float(values[:, 4].mean().item()), 4),
                ]
            )
            self._log_handle.flush()
        return shaped
