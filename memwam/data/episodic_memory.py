"""Non-parametric episodic memory bank for MemWAM."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class EpisodicMemoryBank:
    """Read-only bank of per-scene future registers and expert trajectories.

    Every training scene remains a separate memory item; retrieval returns
    explicit indices and gathered tensors are never averaged across items.
    """

    def __init__(
        self,
        path: str,
        device: torch.device,
        *,
        scene_key_dim: int = 128,
    ) -> None:
        with np.load(path, allow_pickle=True) as payload:
            self.tokens = [str(token) for token in payload["tokens"].tolist()]
            self.logs = [str(log) for log in payload["logs"].tolist()]
            keys = torch.from_numpy(
                np.asarray(payload["keys"], dtype=np.float32)
            )
            registers = torch.from_numpy(
                np.asarray(payload["registers"], dtype=np.float16)
            )
            agents = torch.from_numpy(
                np.asarray(payload["agents"], dtype=np.float16)
            )
            future_mask = torch.from_numpy(
                np.asarray(payload["future_mask"], dtype=np.bool_)
            )
            actions = torch.from_numpy(
                np.asarray(payload["actions"], dtype=np.float32)
            )
        self.device = device
        self.keys = F.normalize(keys.to(device), dim=-1)
        if self.keys.shape[1] != int(scene_key_dim):
            raise ValueError(
                f"bank key dim {self.keys.shape[1]} != {scene_key_dim}"
            )
        self.registers = registers.to(device)
        self.agents = agents.to(device)
        self.future_mask = future_mask.to(device)
        self.actions = actions.to(device)
        self.count = int(self.keys.shape[0])
        self.log_masks: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return self.count

    def allowed_mask(
        self, query_logs: list[str]
    ) -> torch.Tensor:
        """Rows of not-same-log bank indices for log-disjoint retrieval."""
        rows = []
        for log in query_logs:
            log = str(log)
            mask = self.log_masks.get(log)
            if mask is None:
                mask = torch.tensor(
                    [entry_log != log for entry_log in self.logs],
                    device=self.device,
                    dtype=torch.bool,
                )
                self.log_masks[log] = mask
            rows.append(mask)
        return torch.stack(rows, dim=0)

    def retrieve(
        self,
        query_keys: torch.Tensor,
        *,
        mode: str,
        top_m: int,
        query_logs: list[str] | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor | None:
        if mode == "fallback":
            return None
        batch = int(query_keys.shape[0])
        count = min(int(top_m), self.count)
        if mode == "shuffled":
            if generator is None:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(1234)
            return torch.randint(
                0,
                self.count,
                (batch, count),
                generator=generator,
                device=self.device,
            )
        if mode != "on":
            raise ValueError(f"unsupported retrieval mode: {mode}")
        scores = F.normalize(query_keys.float(), dim=-1) @ self.keys.T
        if query_logs is not None:
            allowed = self.allowed_mask(query_logs)
            scores = scores.masked_fill(~allowed, -1.0e4)
        return scores.topk(count, dim=-1).indices

    def gather(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "registers": self.registers[indices].float(),
            "agents": self.agents[indices].float(),
            "future_mask": self.future_mask[indices].bool(),
            "actions": self.actions[indices].float(),
            "keys": self.keys[indices].float(),
        }
