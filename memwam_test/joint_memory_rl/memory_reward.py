"""Memory-conditioned PDM reward wrapper for joint policy-memory RL.

The wrapper sits outside the A2 risk-sensitive reward and applies the frozen
A2-adapted memory action refiner to rollout trajectories before official PDM
scoring.  The same geometric safety guard used at inference decides per sample
whether the refined action replaces the base action.  Policy gradients therefore
optimize the base action distribution with the memory decoder in the loop.
"""

from __future__ import annotations

import csv
import os
from typing import Any

import numpy as np
import torch

from memwam.injection.policy_gate.common import compute_refinement, load_refiners


class MemoryConditionedPDMReward:
    """Apply guarded memory action refinement before scoring a rollout batch."""

    def __init__(
        self,
        base_reward: Any,
        *,
        memory_features_path: str,
        refiner_dir: str,
        blend: float = 0.75,
        logvar_gate: bool = True,
        logvar_gate_scale: float = 0.5,
        max_abs_dy: float = 0.075,
        min_path_delta: float = -0.1,
        use_guard: bool = True,
        log_path: str = "",
        log_every: int = 10,
    ) -> None:
        self._base = base_reward
        data = np.load(memory_features_path, allow_pickle=True)
        tokens = data["tokens"].astype(str)
        self._token_index = {
            token: index for index, token in enumerate(tokens.tolist())
        }
        self._features = data["features"].astype(np.float32)
        self._prior_norm = data["prior_norm"].astype(np.float32)
        self._prior_weights = data["prior_weights"].astype(np.float32)
        self._quality = data["quality"].astype(np.float32)
        self._refiners = load_refiners(refiner_dir)
        self.blend = float(blend)
        self.logvar_gate = bool(logvar_gate)
        self.logvar_gate_scale = float(logvar_gate_scale)
        self.max_abs_dy = float(max_abs_dy)
        self.min_path_delta = float(min_path_delta)
        self.use_guard = bool(use_guard)
        self.batch_index = 0
        self.log_every = max(int(log_every), 1)
        self.log_path = str(log_path or "")
        self._log_handle = None
        self._log_writer = None
        if self.log_path:
            os.makedirs(
                os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True
            )
            self._log_handle = open(
                self.log_path, "w", encoding="utf-8", newline=""
            )
            self._log_writer = csv.writer(self._log_handle)
            self._log_writer.writerow(
                [
                    "batch",
                    "tokens",
                    "memory_active",
                    "memory_selected",
                    "active_abs_dy",
                    "active_path_delta",
                    "selected_abs_dy",
                    "selected_path_delta",
                ]
            )
            self._log_handle.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _apply_memory(
        self, actions: Any, tokens: list[str]
    ) -> tuple[np.ndarray, dict[str, float]]:
        if isinstance(actions, torch.Tensor):
            poses = (
                actions.detach()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
                .astype(np.float32, copy=True)
            )
        else:
            poses = np.asarray(actions, dtype=np.float32).copy()
        active_positions = []
        active_indices = []
        for position, token in enumerate(tokens):
            index = self._token_index.get(str(token))
            if index is not None:
                active_positions.append(position)
                active_indices.append(index)
        stats = {
            "active": float(len(active_positions)),
            "selected": 0.0,
            "active_abs_dy": 0.0,
            "active_path_delta": 0.0,
            "selected_abs_dy": 0.0,
            "selected_path_delta": 0.0,
        }
        if not active_positions:
            return poses, stats
        base_phys = np.stack(
            [poses[position] for position in active_positions], axis=0
        ).astype(np.float32)
        corrected, _, _, _ = compute_refinement(
            self._refiners,
            torch.from_numpy(self._features[active_indices]),
            base_phys,
            torch.from_numpy(self._prior_norm[active_indices]),
            torch.from_numpy(self._prior_weights[active_indices]),
            self._quality[active_indices],
            blend=self.blend,
            logvar_gate=self.logvar_gate,
            logvar_gate_scale=self.logvar_gate_scale,
        )
        abs_dy = np.abs(
            corrected[:, :, 1] - base_phys[:, :, 1]
        ).mean(axis=-1)
        base_path = np.linalg.norm(
            np.diff(base_phys[:, :, :2], axis=1), axis=-1
        ).sum(axis=-1)
        corrected_path = np.linalg.norm(
            np.diff(corrected[:, :, :2], axis=1), axis=-1
        ).sum(axis=-1)
        path_delta = corrected_path - base_path
        if self.use_guard:
            selected = (abs_dy <= self.max_abs_dy) & (
                path_delta >= self.min_path_delta
            )
        else:
            selected = np.ones(len(active_positions), dtype=bool)
        stats["selected"] = float(selected.sum())
        stats["active_abs_dy"] = float(abs_dy.mean())
        stats["active_path_delta"] = float(path_delta.mean())
        if selected.any():
            stats["selected_abs_dy"] = float(abs_dy[selected].mean())
            stats["selected_path_delta"] = float(path_delta[selected].mean())
        for offset, position in enumerate(active_positions):
            if selected[offset]:
                poses[position] = corrected[offset]
        return poses, stats

    def score_batch(self, actions, tokens, device=None, **kwargs):
        self.batch_index += 1
        token_list = [str(token) for token in tokens]
        poses, stats = self._apply_memory(actions, token_list)
        rewards = self._base.score_batch(
            poses, token_list, device=device, **kwargs
        )
        if (
            self._log_writer is not None
            and self.batch_index % self.log_every == 0
        ):
            self._log_writer.writerow(
                [
                    self.batch_index,
                    len(token_list),
                    int(stats["active"]),
                    int(stats["selected"]),
                    round(stats["active_abs_dy"], 5),
                    round(stats["active_path_delta"], 5),
                    round(stats["selected_abs_dy"], 5),
                    round(stats["selected_path_delta"], 5),
                ]
            )
            self._log_handle.flush()
        return rewards
