"""Memory-conditioned structured counterfactual PDM verifier.

The verifier sees the generator's proposal set (base action plus K memory
candidates), grounds every option in the full memory token sequence through
cross-attention, compares options listwise, and predicts the official PDM
sub-metrics. PDM itself is composed analytically with the official formula
``nc * dac * (5 * ep + 5 * ttc + 2 * comfort) / 12`` so the safety product and
progress trade-off are built into the head instead of being approximated by an
unconstrained scalar regression.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from memwam.injection.memory_trajectory_transformer.data import normalize_poses_torch
from memwam.injection.memory_trajectory_transformer.model import (
    DecoderBlock,
    EncoderBlock,
)

METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")
DELTA_SCALES = (3.0, 1.0, 0.2)


class OptionTrajectoryEncoder(nn.Module):
    """Encode base + candidate trajectories as sequence tokens per option."""

    def __init__(
        self,
        *,
        hidden_dim: int = 256,
        waypoint_hidden: int = 128,
        waypoint_layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.waypoint_hidden = int(waypoint_hidden)
        self.waypoint_in = nn.Sequential(
            nn.Linear(6, waypoint_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(waypoint_hidden, waypoint_hidden),
        )
        self.waypoint_pos = nn.Parameter(
            torch.randn(1, 8, waypoint_hidden) * 0.02
        )
        self.waypoint_layers = nn.ModuleList(
            [
                EncoderBlock(waypoint_hidden, heads, waypoint_hidden * 2)
                for _ in range(int(waypoint_layers))
            ]
        )
        self.waypoint_norm = nn.LayerNorm(waypoint_hidden, eps=1e-6)
        self.scalar_in = nn.Sequential(
            nn.Linear(6, waypoint_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(waypoint_hidden, waypoint_hidden),
        )
        self.dropout = nn.Dropout(float(dropout))
        self.option_proj = nn.Sequential(
            nn.LayerNorm(2 * waypoint_hidden + waypoint_hidden, eps=1e-6),
            nn.Linear(3 * waypoint_hidden, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        base_phys: torch.Tensor,
        candidates: torch.Tensor,
        mode_logits: torch.Tensor,
        reliability_gate: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        dtype = self.waypoint_in[0].weight.dtype
        base_phys = base_phys.float()
        candidates = candidates.float()
        batch, num_modes, num_waypoints, _ = candidates.shape
        options = torch.cat([base_phys.unsqueeze(1), candidates], dim=1)
        option_norm = normalize_poses_torch(options)
        delta = options - base_phys.unsqueeze(1)
        scales = torch.tensor(
            DELTA_SCALES, device=options.device, dtype=options.dtype
        ).view(1, 1, 1, 3)
        delta_scaled = (delta / scales).clamp(-2.0, 2.0)
        waypoint_features = torch.cat([option_norm, delta_scaled], dim=-1)
        waypoint_tokens = self.waypoint_in(waypoint_features.to(dtype=dtype))
        waypoint_tokens = waypoint_tokens + self.waypoint_pos.to(dtype=dtype)
        waypoint_tokens = waypoint_tokens.reshape(
            batch * (num_modes + 1), num_waypoints, self.waypoint_hidden
        )
        for block in self.waypoint_layers:
            waypoint_tokens = block(waypoint_tokens)
        waypoint_tokens = self.waypoint_norm(waypoint_tokens)
        pooled = torch.cat(
            [waypoint_tokens.mean(dim=1), waypoint_tokens.max(dim=1).values], dim=-1
        )
        scalars = torch.zeros(
            (batch, num_modes + 1, 6), device=options.device, dtype=options.dtype
        )
        scalars[:, 0, 0] = 1.0
        scalars[:, 1:, 1] = mode_logits.to(dtype=options.dtype)
        scalars[:, 1:, 2] = reliability_gate.to(dtype=options.dtype)
        scalars[:, 1:, 3] = logvar.float().mean(dim=-1).to(dtype=options.dtype)
        abs_dy = delta[..., 1].abs()
        scalars[:, :, 4] = abs_dy.max(dim=-1).values.clamp(0.0, 2.0) / 2.0
        scalars[:, :, 5] = abs_dy.mean(dim=-1).clamp(0.0, 2.0) / 2.0
        scalars = scalars.reshape(batch * (num_modes + 1), 6)
        scalar_tokens = self.scalar_in(scalars.to(dtype=dtype))
        fused = torch.cat([pooled, scalar_tokens], dim=-1)
        option_tokens = self.option_proj(fused)
        return self.dropout(option_tokens.view(batch, num_modes + 1, -1))


class MemoryContextEncoder(nn.Module):
    """Encode raw structured memory inputs with optional generator token fusion."""

    def __init__(
        self,
        *,
        hidden_dim: int = 256,
        memory_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.video_in = nn.Sequential(
            nn.Linear(97, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.video_pos = nn.Parameter(torch.randn(1, 72, hidden_dim) * 0.02)
        self.meta_in = nn.Linear(71, hidden_dim)
        self.meta_pos = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.prior_in = nn.Sequential(
            nn.Linear(4, 128),
            nn.GELU(approximate="tanh"),
            nn.Linear(128, hidden_dim),
        )
        self.prior_pos = nn.Parameter(torch.randn(1, 8, hidden_dim) * 0.02)
        self.reliability_in = nn.Sequential(
            nn.Linear(5, 64),
            nn.GELU(approximate="tanh"),
            nn.Linear(64, hidden_dim),
        )
        self.reliability_pos = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.type_embedding = nn.Parameter(torch.randn(4, hidden_dim) * 0.02)
        self.generator_norm = nn.LayerNorm(memory_dim, eps=1e-6)
        self.generator_proj = nn.Linear(memory_dim, hidden_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)

    def forward(
        self,
        video_tokens: torch.Tensor,
        meta_features: torch.Tensor,
        prior_tokens: torch.Tensor,
        reliability_stats: torch.Tensor,
        memory_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = self.out_norm.weight.dtype
        video = self.video_in(video_tokens.to(dtype=dtype))
        video = (
            video
            + self.video_pos.to(dtype=dtype)
            + self.type_embedding[0].to(dtype=dtype)
        )
        meta = self.meta_in(meta_features.to(dtype=dtype)).unsqueeze(1)
        meta = (
            meta
            + self.meta_pos.to(dtype=dtype)
            + self.type_embedding[1].to(dtype=dtype)
        )
        prior = self.prior_in(prior_tokens.to(dtype=dtype))
        prior = (
            prior
            + self.prior_pos.to(dtype=dtype)
            + self.type_embedding[2].to(dtype=dtype)
        )
        reliability = self.reliability_in(reliability_stats.to(dtype=dtype)).unsqueeze(1)
        reliability = (
            reliability
            + self.reliability_pos.to(dtype=dtype)
            + self.type_embedding[3].to(dtype=dtype)
        )
        context = torch.cat([video, meta, prior, reliability], dim=1)
        if memory_tokens is not None:
            fused = self.generator_proj(
                self.generator_norm(memory_tokens.float()).to(dtype=dtype)
            )
            context = context + fused
        return self.out_norm(self.dropout(context))


class StructuredListwiseVerifier(nn.Module):
    """Listwise option verifier grounded in raw and generator memory tokens."""

    def __init__(
        self,
        *,
        hidden_dim: int = 256,
        ffn_dim: int = 1024,
        heads: int = 8,
        decoder_blocks: int = 3,
        waypoint_hidden: int = 128,
        waypoint_layers: int = 1,
        memory_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim)
        self.heads = int(heads)
        self.decoder_blocks = int(decoder_blocks)
        self.waypoint_hidden = int(waypoint_hidden)
        self.waypoint_layers = int(waypoint_layers)
        self.memory_dim = int(memory_dim)
        self.dropout = float(dropout)
        self.option_encoder = OptionTrajectoryEncoder(
            hidden_dim=hidden_dim,
            waypoint_hidden=waypoint_hidden,
            waypoint_layers=waypoint_layers,
            heads=max(1, min(4, heads)),
            dropout=dropout,
        )
        self.memory_encoder = MemoryContextEncoder(
            hidden_dim=hidden_dim, memory_dim=memory_dim, dropout=dropout
        )
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(hidden_dim, heads, ffn_dim)
                for _ in range(self.decoder_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.metric_head = nn.Linear(hidden_dim, 4)
        with torch.no_grad():
            self.metric_head.weight.mul_(0.1)
            # Logit priors for nc, dac, ep, ttc.
            self.metric_head.bias.copy_(torch.tensor([3.0, 3.0, 1.5, 3.0]))

    def config(self) -> Dict[str, object]:
        return {
            "hidden_dim": self.hidden_dim,
            "ffn_dim": self.ffn_dim,
            "heads": self.heads,
            "decoder_blocks": self.decoder_blocks,
            "waypoint_hidden": self.waypoint_hidden,
            "waypoint_layers": self.waypoint_layers,
            "memory_dim": self.memory_dim,
            "dropout": self.dropout,
        }

    def forward(
        self,
        base_phys: torch.Tensor,
        candidates: torch.Tensor,
        mode_logits: torch.Tensor,
        reliability_gate: torch.Tensor,
        logvar: torch.Tensor,
        video_tokens: torch.Tensor,
        meta_features: torch.Tensor,
        prior_tokens: torch.Tensor,
        reliability_stats: torch.Tensor,
        memory_tokens: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        dtype = self.out_norm.weight.dtype
        option_tokens = self.option_encoder(
            base_phys, candidates, mode_logits, reliability_gate, logvar
        ).to(dtype=dtype)
        context = self.memory_encoder(
            video_tokens,
            meta_features,
            prior_tokens,
            reliability_stats,
            memory_tokens,
        ).to(dtype=dtype)
        tokens = option_tokens
        for block in self.blocks:
            tokens = block(tokens, context)
        tokens = self.out_norm(tokens)
        logits = self.metric_head(tokens)
        probs = torch.sigmoid(logits)
        nc, dac, ep, ttc = probs.unbind(dim=-1)
        comfort = torch.ones_like(ep)
        pdms = nc * dac * (5.0 * ep + 5.0 * ttc + 2.0 * comfort) / 12.0
        return {
            "logits": logits,
            "probs": probs,
            "pdms": pdms,
            "nc": nc,
            "dac": dac,
            "ep": ep,
            "ttc": ttc,
        }


def structured_verifier_loss(
    outputs: Dict[str, torch.Tensor],
    target_scores: torch.Tensor,
    *,
    rank_temperature: float = 0.01,
    rank_weight: float = 0.5,
    center_weight: float = 1.0,
    pairwise_weight: float = 0.5,
    pairwise_margin: float = 0.003,
    improvement_weight: float = 0.2,
    improvement_margin: float = 0.003,
    ep_weight: float = 0.2,
    nc_weight: float = 0.1,
    dac_weight: float = 0.1,
    ttc_weight: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """Structured supervision over official PDM sub-metrics and ranking."""
    pdms_t = target_scores[..., 0]
    nc_t = target_scores[..., 1]
    dac_t = target_scores[..., 2]
    ep_t = target_scores[..., 3]
    ttc_t = target_scores[..., 4]
    logits = outputs["logits"]

    def weighted_bce(logit: torch.Tensor, target: torch.Tensor, neg_weight: float):
        weights = 1.0 + float(neg_weight) * (1.0 - target)
        loss = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        return (loss * weights).sum() / weights.sum().clamp_min(1.0)

    loss_nc = weighted_bce(logits[..., 0], nc_t, 20.0)
    loss_dac = weighted_bce(logits[..., 1], dac_t, 3.0)
    loss_ep = weighted_bce(logits[..., 2], ep_t, 0.0)
    loss_ttc = weighted_bce(logits[..., 3], ttc_t, 3.0)
    loss_pdms = (outputs["pdms"] - pdms_t).pow(2).mean()
    pred_delta = outputs["pdms"] - outputs["pdms"].mean(dim=-1, keepdim=True)
    target_delta = pdms_t - pdms_t.mean(dim=-1, keepdim=True)
    loss_center = (pred_delta - target_delta).pow(2).mean()
    pair_true = pdms_t.unsqueeze(2) - pdms_t.unsqueeze(1)
    pair_pred = outputs["pdms"].unsqueeze(2) - outputs["pdms"].unsqueeze(1)
    pair_mask = (pair_true > float(pairwise_margin)).float()
    pair_hinge = F.relu(float(pairwise_margin) - pair_pred) * pair_mask
    loss_pairwise = pair_hinge.sum() / pair_mask.sum().clamp_min(1.0)
    target_probs = torch.softmax(pdms_t / float(rank_temperature), dim=-1)
    pred_log_probs = torch.log_softmax(
        outputs["pdms"] / float(rank_temperature), dim=-1
    )
    loss_rank = -(target_probs * pred_log_probs).sum(dim=-1).mean()
    delta_logit = (outputs["pdms"][:, 1:] - outputs["pdms"][:, :1]) / 0.05
    delta_target = (
        pdms_t[:, 1:] > pdms_t[:, :1] + float(improvement_margin)
    ).float()
    loss_improvement = F.binary_cross_entropy_with_logits(delta_logit, delta_target)
    total = (
        loss_pdms
        + float(center_weight) * loss_center
        + float(pairwise_weight) * loss_pairwise
        + float(ep_weight) * loss_ep
        + float(nc_weight) * loss_nc
        + float(dac_weight) * loss_dac
        + float(ttc_weight) * loss_ttc
        + float(rank_weight) * loss_rank
        + float(improvement_weight) * loss_improvement
    )
    return {
        "loss": total,
        "pdms_mse": loss_pdms.detach(),
        "center": loss_center.detach(),
        "pairwise": loss_pairwise.detach(),
        "nc_bce": loss_nc.detach(),
        "dac_bce": loss_dac.detach(),
        "ep_bce": loss_ep.detach(),
        "ttc_bce": loss_ttc.detach(),
        "rank": loss_rank.detach(),
        "improvement": loss_improvement.detach(),
    }
