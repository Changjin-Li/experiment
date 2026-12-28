"""Dynamic memory prefix adapter for the frozen SimWAM action expert.

Memory is represented as a discrete set of retrieved prototype candidates and
encoded into persistent context tokens.  The tokens are appended once to the
action expert conditioning context at initialization; they are never used as
per-step latent guidance.  A learnable scalar gate keeps the frozen baseline
behaviour at initialization.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class DynamicMemoryPrefixEncoder(nn.Module):
    def __init__(
        self,
        *,
        context_dim: int = 96,
        history_dim: int = 36,
        horizon: int = 8,
        action_dim: int = 3,
        candidate_count: int = 8,
        num_tokens: int = 8,
        hidden_dim: int = 512,
        heads: int = 4,
        layers: int = 2,
        output_dim: int = 4096,
        initial_gate_logit: float = -6.9,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.history_dim = int(history_dim)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.candidate_count = int(candidate_count)
        self.num_tokens = int(num_tokens)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        traj_dim = self.horizon * self.action_dim
        cand_dim = self.context_dim + self.history_dim + traj_dim + 1
        query_dim = self.context_dim + self.history_dim + traj_dim
        self.query_proj = nn.Sequential(
            nn.LayerNorm(query_dim),
            nn.Linear(query_dim, hidden_dim),
            nn.GELU(),
        )
        self.candidate_proj = nn.Sequential(
            nn.LayerNorm(cand_dim),
            nn.Linear(cand_dim, hidden_dim),
            nn.GELU(),
        )
        self.query_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.candidate_token = nn.Parameter(
            torch.randn(1, 1, hidden_dim) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=2 * hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_queries = nn.Parameter(
            torch.randn(1, num_tokens, hidden_dim) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, heads, batch_first=True
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
        self.gate_logit = nn.Parameter(torch.tensor(float(initial_gate_logit)))
        self.reliability_proj = nn.Linear(2, hidden_dim)
        nn.init.zeros_(self.reliability_proj.weight)
        nn.init.zeros_(self.reliability_proj.bias)

    def config(self) -> dict:
        return {
            "context_dim": self.context_dim,
            "history_dim": self.history_dim,
            "horizon": self.horizon,
            "action_dim": self.action_dim,
            "candidate_count": self.candidate_count,
            "num_tokens": self.num_tokens,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        }

    def forward(
        self,
        query_context: torch.Tensor,
        query_history: torch.Tensor,
        query_anchor: torch.Tensor,
        candidate_context: torch.Tensor,
        candidate_history: torch.Tensor,
        candidate_residual: torch.Tensor,
        candidate_scores: torch.Tensor,
        candidate_valid: torch.Tensor,
        reliability: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, count = candidate_context.shape[:2]
        query_input = torch.cat(
            [
                query_context,
                query_history,
                query_anchor.reshape(batch, -1),
            ],
            dim=-1,
        )
        q_token = self.query_proj(query_input).unsqueeze(1) + self.query_token
        cand_input = torch.cat(
            [
                candidate_context,
                candidate_history,
                candidate_residual.reshape(batch, count, -1),
                candidate_scores.unsqueeze(-1),
            ],
            dim=-1,
        )
        c_tokens = self.candidate_proj(cand_input) + self.candidate_token
        if reliability is None:
            reliability = candidate_scores[:, 0] - candidate_scores[:, 1]
        rel = torch.stack(
            [
                torch.sigmoid(reliability.float()),
                candidate_valid.float().mean(dim=1),
            ],
            dim=-1,
        )
        rel_token = self.reliability_proj(rel).unsqueeze(1)
        tokens = torch.cat([q_token, c_tokens + rel_token], dim=1)
        key_padding = torch.cat(
            [
                torch.zeros(
                    (batch, 1), dtype=torch.bool, device=candidate_valid.device
                ),
                ~candidate_valid.bool(),
            ],
            dim=1,
        )
        encoded = self.encoder(tokens, src_key_padding_mask=key_padding)
        queries = self.output_queries.expand(batch, -1, -1)
        attended, _ = self.cross_attn(
            queries,
            encoded,
            encoded,
            key_padding_mask=key_padding,
            need_weights=False,
        )
        hidden = self.output_norm(queries + attended)
        tokens_out = self.output_proj(hidden)
        gate = torch.sigmoid(self.gate_logit).to(dtype=tokens_out.dtype)
        tokens_out = tokens_out * gate
        mask = torch.ones(
            (batch, self.num_tokens), dtype=torch.bool, device=tokens_out.device
        )
        return tokens_out, mask

    def save(self, path: str) -> None:
        torch.save(
            {"config": self.config(), "state_dict": self.state_dict()}, path
        )

    @classmethod
    def load(cls, path: str, device: torch.device) -> "DynamicMemoryPrefixEncoder":
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        return model.to(device).eval()
