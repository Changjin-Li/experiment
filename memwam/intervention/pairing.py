"""Cross-traversal action-intervention memory pairing."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def select_intervention_memory(
    bank,
    query_keys: torch.Tensor,
    target_registers: torch.Tensor,
    target_actions: torch.Tensor,
    *,
    top_m: int,
    query_logs: list[str] | None = None,
    exclude_indices: torch.Tensor | None = None,
    candidate_pool: int = 16,
    action_discrepancy_weight: float = 1.0,
    target_agents: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
    agent_discrepancy_weight: float = 0.0,
) -> torch.Tensor:
    """Select scene-key-similar memories with different future outcomes/actions.

    Candidate memories are ranked by a combination of future-register
    discrepancy and action discrepancy relative to the query target. This
    yields cross-traversal intervention memories that are plausible by scene
    key but represent different action-outcome behavior.
    """
    batch = int(query_keys.shape[0])
    count = min(int(top_m), bank.count)
    pool_size = min(max(int(candidate_pool), count), bank.count)
    scores = F.normalize(query_keys.float(), dim=-1) @ bank.keys.T
    if query_logs is not None:
        allowed = bank.allowed_mask(query_logs)
        scores = scores.masked_fill(~allowed, -1.0e4)
    if exclude_indices is not None:
        for row in range(batch):
            scores[row, exclude_indices[row]] = -1.0e4
    pool_idx = scores.topk(pool_size, dim=-1).indices
    target_reg = target_registers.float().flatten(1).unsqueeze(1)
    candidate_reg = bank.registers[pool_idx].float().flatten(2)
    register_discrepancy = (candidate_reg - target_reg).pow(2).mean(
        dim=-1
    )
    target_action = target_actions.float().unsqueeze(1)
    candidate_action = bank.actions[pool_idx].float()
    action_discrepancy = (candidate_action - target_action).pow(2).mean(
        dim=(2, 3)
    )
    discrepancy = (
        register_discrepancy
        + float(action_discrepancy_weight) * action_discrepancy
    )
    if (
        target_agents is not None
        and target_mask is not None
        and float(agent_discrepancy_weight) != 0.0
    ):
        target_agent = target_agents.float().unsqueeze(1)
        mask = target_mask.bool().unsqueeze(1).unsqueeze(-1).float()
        candidate_agent = bank.agents[pool_idx].float()
        agent_error = (
            (candidate_agent - target_agent).pow(2) * mask
        ).sum(dim=(2, 3, 4))
        denominator = (
            mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
            * float(bank.agents.shape[-1])
        )
        discrepancy = discrepancy + float(
            agent_discrepancy_weight
        ) * (agent_error / denominator)
    order = discrepancy.argsort(dim=-1, descending=True)[:, :count]
    indices = torch.gather(pool_idx, 1, order)
    if indices.shape[1] < count:
        padding = count - indices.shape[1]
        indices = torch.cat(
            [indices, indices[:, -1:].expand(batch, padding)], dim=1
        )
    return indices
