"""Prototype retrieval with mixed-only log exclusion for memory injection."""

from __future__ import annotations

import torch


class PrototypeLogIndex:
    """Map train log ids to prototype indices for leakage exclusion."""

    def __init__(
        self,
        member_logs,
        member_proto,
        num_prototypes: int,
    ) -> None:
        self.num_prototypes = int(num_prototypes)
        self.log_to_prototypes: dict[str, list[int]] = {}
        seen: dict[str, set[int]] = {}
        for log, prototype in zip(member_logs, member_proto):
            key = str(log)
            pid = int(prototype)
            prototypes = seen.setdefault(key, set())
            if pid not in prototypes:
                prototypes.add(pid)
                self.log_to_prototypes.setdefault(key, []).append(pid)
        self.prototype_logs: list[set[str]] = [
            set() for _ in range(self.num_prototypes)
        ]
        for log, prototypes in seen.items():
            for pid in prototypes:
                if 0 <= pid < self.num_prototypes:
                    self.prototype_logs[pid].add(log)

    def allowed_mask(
        self, logs: list[str], device: torch.device
    ) -> torch.Tensor:
        mask = torch.ones(
            (len(logs), self.num_prototypes),
            device=device,
            dtype=torch.bool,
        )
        for row, log in enumerate(logs):
            excluded = self.log_to_prototypes.get(str(log))
            if excluded:
                mask[row, excluded] = False
        return mask


def retrieve_top_prototypes(
    query_keys: torch.Tensor,
    prototype_keys: torch.Tensor,
    allowed_mask: torch.Tensor,
    top_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select separate prototype candidates; no value aggregation here."""
    query = torch.nn.functional.normalize(query_keys.float(), dim=-1)
    prototypes = torch.nn.functional.normalize(
        prototype_keys.float(), dim=-1
    )
    similarity = query @ prototypes.T
    similarity = similarity.masked_fill(~allowed_mask.bool(), -1e9)
    values, indices = similarity.topk(
        min(int(top_m), similarity.shape[-1]), dim=-1
    )
    return indices, values
