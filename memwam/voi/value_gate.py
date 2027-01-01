"""Learned decision-value (value-of-information) gate for episodic memory."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.blocks import MultiHeadAttention


def _prepare_similarity(
    similarity: torch.Tensor | None,
    batch: int,
    memory_top_m: int,
    device: torch.device,
) -> torch.Tensor:
    if similarity is None:
        return torch.zeros((batch, memory_top_m), device=device)
    values = similarity.float()
    if values.ndim == 1:
        values = values.unsqueeze(-1)
    if values.shape[1] < memory_top_m:
        values = F.pad(
            values, (0, memory_top_m - values.shape[1])
        )
    elif values.shape[1] > memory_top_m:
        values = values[:, :memory_top_m]
    return values


class ValueOfInformationGate(nn.Module):
    """Predict the decision value of a retrieved memory for the current scene.

    The gate compares the memory-conditioned world prediction with the
    scene-only prior prediction, together with retrieval similarity and
    memory-world agreement. Its logit is trained against counterfactual
    utility targets computed from on/off world prefix loss and frozen planner
    flow loss, so it learns to keep memory active only when it adds value.
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        heads: int = 4,
        hidden: int = 256,
        memory_top_m: int = 4,
        temperature: float = 0.05,
        init_bias: float = 0.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.memory_top_m = int(memory_top_m)
        self.temperature = float(temperature)
        self.world_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.world_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.scene_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        gate_input_dim = 3 * self.d_model + self.memory_top_m + 1
        self.gate_head = nn.Sequential(
            nn.LayerNorm(gate_input_dim),
            nn.Linear(gate_input_dim, int(hidden)),
            nn.GELU(approximate="tanh"),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), 1),
        )
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, float(init_bias))

    def forward(
        self,
        *,
        scene_summary: torch.Tensor,
        world_registers: torch.Tensor,
        planning_tokens: torch.Tensor | None = None,
        scene_registers: torch.Tensor | None = None,
        retrieval_similarity: torch.Tensor | None = None,
        memory_agreement: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = int(world_registers.shape[0])
        device = world_registers.device
        world_parts = [world_registers.float()]
        if planning_tokens is not None:
            world_parts.append(planning_tokens.float())
        world_tokens = torch.cat(world_parts, dim=1)
        query = self.world_query.expand(batch, -1, -1)
        world_readout = self.world_attention(
            query, world_tokens
        ).squeeze(1)
        if scene_registers is None:
            scene_readout = torch.zeros_like(world_readout)
        else:
            scene_readout = self.scene_attention(
                query, scene_registers.float()
            ).squeeze(1)
        similarity = _prepare_similarity(
            retrieval_similarity, batch, self.memory_top_m, device
        )
        if memory_agreement is None:
            agreement = torch.zeros((batch, 1), device=device)
        else:
            agreement = memory_agreement.float().reshape(batch, -1)[
                :, :1
            ]
        logit = self.gate_head(
            torch.cat(
                [
                    scene_summary.float(),
                    world_readout,
                    scene_readout,
                    similarity,
                    agreement,
                ],
                dim=-1,
            )
        )
        return {
            "value_logit": logit,
            "gate": torch.sigmoid(logit),
            "expected_value": logit * self.temperature,
            "world_readout": world_readout,
            "scene_readout": scene_readout,
        }
