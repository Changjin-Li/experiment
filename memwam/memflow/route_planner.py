"""Memory-route grounded multi-proposal trajectory planner.

The planner conditions on frozen SimWAM first-frame visual tokens, dense BEV
route geometry, multi-candidate memory centerlines, ego state/context and
retrieved trajectory modes.  It emits K x S route-grounded proposals plus free
residual proposals anchored on the memory trajectory prior, together with a
per-proposal utility score used for learned retrieval/mode selection.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


def denormalize_poses_torch(normalized: torch.Tensor) -> torch.Tensor:
    x = (normalized[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
    y = (normalized[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
    yaw = (normalized[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
    return torch.cat([x, y, yaw], dim=-1)


class ProposalVerifier(nn.Module):
    """Transformer verifier scoring proposal trajectories against scene tokens."""

    def __init__(
        self,
        *,
        summary_dim: int,
        step_dim: int,
        horizon: int = 8,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 1,
        decoder_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.d_model = int(d_model)
        self.summary_proj = nn.Sequential(
            nn.LayerNorm(summary_dim),
            nn.Linear(summary_dim, self.d_model),
            nn.GELU(),
        )
        self.step_proj = nn.Sequential(
            nn.LayerNorm(step_dim),
            nn.Linear(step_dim, self.d_model),
            nn.GELU(),
        )
        self.pos = nn.Parameter(
            torch.randn(1, 1, self.horizon + 1, self.d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=heads,
            dim_feedforward=4 * self.d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.cls = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=heads,
            dim_feedforward=4 * self.d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=decoder_layers
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(2 * self.d_model),
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
        )
        set_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=heads,
            dim_feedforward=4 * self.d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(set_layer, num_layers=2)
        self.set_norm = nn.LayerNorm(self.d_model)
        self.out = nn.Linear(self.d_model, 1)
        nn.init.normal_(self.out.weight, std=0.05)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        summary: torch.Tensor,
        steps: torch.Tensor,
        memory: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, proposals, horizon, _ = steps.shape
        summary_token = self.summary_proj(summary)
        step_tokens = self.step_proj(steps)
        tokens = (
            torch.cat([summary_token.unsqueeze(2), step_tokens], dim=2)
            + self.pos[:, :, : horizon + 1]
        )
        encoded = self.encoder(
            tokens.reshape(batch * proposals, horizon + 1, self.d_model)
        ).reshape(batch, proposals, horizon + 1, self.d_model)
        pooled = encoded.mean(dim=2)
        cls = self.cls.expand(batch * proposals, -1, -1)
        memory_size = memory.shape[1]
        expanded_memory = (
            memory[:, None]
            .expand(batch, proposals, memory_size, self.d_model)
            .reshape(batch * proposals, memory_size, self.d_model)
        )
        decoded_cls = self.decoder(cls, expanded_memory).reshape(
            batch, proposals, self.d_model
        )
        fused = self.fuse(torch.cat([decoded_cls, pooled], dim=-1))
        if valid_mask is not None:
            padding_mask = ~valid_mask
            encoded_set = self.set_encoder(
                fused, src_key_padding_mask=padding_mask
            )
            encoded_set = self.set_norm(encoded_set + fused)
        else:
            encoded_set = self.set_encoder(fused)
            encoded_set = self.set_norm(encoded_set + fused)
        return self.out(encoded_set).squeeze(-1)


class RouteGroundedPlanner(nn.Module):
    def __init__(
        self,
        *,
        visual_dim: int = 3072,
        visual_tokens: int = 16,
        route_channels: int = 8,
        route_size: int = 32,
        candidate_count: int = 16,
        centerline_points: int = 81,
        centerline_step: float = 0.5,
        speed_anchors=(0.5, 1.0, 1.5),
        free_proposals: int = 2,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 2,
        query_layers: int = 2,
        dropout: float = 0.1,
        mixture_tau: float = 1.0,
        centerline_samples: int = 17,
        proprio_dim: int = 8,
        context_dim: int = 9,
    ) -> None:
        super().__init__()
        self.visual_dim = int(visual_dim)
        self.visual_tokens = int(visual_tokens)
        self.route_channels = int(route_channels)
        self.route_size = int(route_size)
        self.candidate_count = int(candidate_count)
        self.centerline_points = int(centerline_points)
        self.centerline_step = float(centerline_step)
        self.speed_anchors = tuple(float(v) for v in speed_anchors)
        self.anchor_count = len(self.speed_anchors)
        self.free_proposals = int(free_proposals)
        self.d_model = int(d_model)
        self.centerline_samples = int(centerline_samples)
        self.proprio_dim = int(proprio_dim)
        self.context_dim = int(context_dim)
        self.heads = int(heads)
        self.layers = int(layers)
        self.query_layers = int(query_layers)
        self.dropout = float(dropout)
        self.mixture_tau = float(mixture_tau)
        self.horizon = 8

        self.visual_norm = nn.LayerNorm(self.visual_dim)
        self.visual_proj = nn.Linear(self.visual_dim, self.d_model)
        self.visual_pos = nn.Parameter(
            torch.randn(1, self.visual_tokens, self.d_model) * 0.02
        )
        self.route_conv = nn.Sequential(
            nn.Conv2d(self.route_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, self.d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        route_tokens = max((self.route_size // 8) ** 2, 1)
        self.route_token_count = route_tokens
        self.route_pos = nn.Parameter(
            torch.randn(1, route_tokens, self.d_model) * 0.02
        )
        self.ego_proj = nn.Sequential(
            nn.LayerNorm(self.proprio_dim + self.context_dim + 1),
            nn.Linear(self.proprio_dim + self.context_dim + 1, self.d_model),
            nn.GELU(),
        )
        self.prior_proj = nn.Sequential(
            nn.LayerNorm(self.horizon * 3 + self.horizon),
            nn.Linear(self.horizon * 3 + self.horizon, self.d_model),
            nn.GELU(),
        )
        retrieval_dim = 32 + 20 + 4 * 8 + 4
        self.retrieval_proj = nn.Sequential(
            nn.LayerNorm(retrieval_dim),
            nn.Linear(retrieval_dim, self.d_model),
            nn.GELU(),
        )
        self.mode_proj = nn.Sequential(
            nn.LayerNorm(4 * self.horizon * 3),
            nn.Linear(4 * self.horizon * 3, self.d_model),
            nn.GELU(),
        )
        self.type_embed = nn.Parameter(
            torch.randn(1, 7, self.d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=heads,
            dim_feedforward=4 * self.d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.global_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=layers
        )
        self.global_norm = nn.LayerNorm(self.d_model)
        sample_count = self.centerline_samples
        cand_in = sample_count * 4 + 8
        self.cand_in_dim = cand_in
        self.cand_encoder = nn.Sequential(
            nn.LayerNorm(cand_in),
            nn.Linear(cand_in, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.cand_pos = nn.Parameter(
            torch.randn(1, self.candidate_count, self.d_model) * 0.02
        )
        self.register_buffer(
            "cand_feature_scale",
            torch.tensor(
                [1.0, 1.0, 1.0, 0.2, 1.0, 1.0, 1.0, 0.1], dtype=torch.float32
            ),
            persistent=False,
        )
        self.anchor_embed = nn.Parameter(
            torch.randn(1, 1, self.anchor_count, self.d_model) * 0.02
        )
        self.free_queries = nn.Parameter(
            torch.randn(1, self.free_proposals, self.d_model) * 0.02
        )
        self.free_anchor = nn.Parameter(
            torch.randn(1, self.free_proposals, self.d_model) * 0.02
        )
        self.mean_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.soft_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=heads,
            dim_feedforward=4 * self.d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.query_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=query_layers
        )
        self.query_norm = nn.LayerNorm(self.d_model)
        self.ds_scale = 4.0
        self.ds_head = nn.Linear(self.d_model, self.horizon)
        self.lat_head = nn.Linear(self.d_model, self.horizon)
        self.res_head = nn.Linear(self.d_model, self.horizon * 2)
        self.yaw_res_head = nn.Linear(self.d_model, self.horizon)
        self.free_res_head = nn.Linear(self.d_model, self.horizon * 2)
        utility_feature_dim = (
            self.horizon * 2  # waypoint xy
            + self.horizon * 2  # velocity
            + (self.horizon - 1) * 2  # acceleration
            + self.horizon  # lateral
            + self.horizon * 2  # residual
            + self.horizon  # arclength
            + self.horizon  # arclength increments
            + self.horizon  # yaw residual
            + self.horizon * 2  # yaw sin/cos
            + self.route_channels * 2  # route BEV sampled mean/max
            + 8  # candidate metadata
            + 1  # free proposal flag
        )
        self.utility_feature_dim = utility_feature_dim
        self.verifier_step_dim = 12 + self.route_channels
        self.verifier = ProposalVerifier(
            summary_dim=utility_feature_dim,
            step_dim=self.verifier_step_dim,
            horizon=self.horizon,
            d_model=self.d_model,
            heads=self.heads,
            decoder_layers=2,
            dropout=self.dropout,
        )
        for head in (self.lat_head, self.res_head, self.yaw_res_head, self.free_res_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.normal_(self.ds_head.weight, std=0.02)
        nn.init.zeros_(self.ds_head.bias)

    def config(self) -> dict:
        return {
            "visual_dim": self.visual_dim,
            "visual_tokens": self.visual_tokens,
            "route_channels": self.route_channels,
            "route_size": self.route_size,
            "candidate_count": self.candidate_count,
            "centerline_points": self.centerline_points,
            "centerline_step": self.centerline_step,
            "speed_anchors": self.speed_anchors,
            "free_proposals": self.free_proposals,
            "d_model": self.d_model,
            "heads": self.heads,
            "layers": self.layers,
            "query_layers": self.query_layers,
            "dropout": self.dropout,
            "mixture_tau": self.mixture_tau,
            "centerline_samples": self.centerline_samples,
            "proprio_dim": self.proprio_dim,
            "context_dim": self.context_dim,
        }

    def _candidate_inputs(self, points, speeds, sigmas, cand_features):
        samples = self.centerline_samples
        indices = torch.linspace(
            0, self.centerline_points - 1, samples, device=points.device
        ).long()
        sampled_points = points[:, :, indices, :] / 20.0
        sampled_speeds = speeds[:, :, indices].unsqueeze(-1) / 15.0
        sampled_sigmas = sigmas[:, :, indices].unsqueeze(-1) / 3.0
        centerline = torch.cat(
            [sampled_points, sampled_speeds, sampled_sigmas], dim=-1
        ).reshape(points.shape[0], points.shape[1], -1)
        metadata = cand_features * self.cand_feature_scale
        return torch.cat([centerline, metadata], dim=-1)

    def _sample_route_bev(
        self, route_bev: torch.Tensor, waypoints: torch.Tensor
    ) -> torch.Tensor:
        batch, proposals, horizon, _ = waypoints.shape
        channels = route_bev.shape[1]
        forward = waypoints[..., 0]
        left = waypoints[..., 1]
        row = forward / 64.0 * 2.0 - 1.0
        col = (left + 32.0) / 64.0 * 2.0 - 1.0
        grid = torch.stack([col, row], dim=-1).reshape(
            batch * proposals, 1, horizon, 2
        )
        bev = (
            route_bev.float()[:, None]
            .expand(batch, proposals, channels, self.route_size, self.route_size)
            .reshape(batch * proposals, channels, self.route_size, self.route_size)
        )
        sampled = F.grid_sample(
            bev, grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True
        )
        sampled = sampled.reshape(batch, proposals, channels, horizon)
        return sampled

    def _reconstruct_route(
        self,
        points: torch.Tensor,
        s_values: torch.Tensor,
        lateral: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        # points: [B, P, N, 2]; s_values: [B, P, T]; lateral: [B, P, T]
        batch, proposals, horizon = s_values.shape
        n_points = points.shape[2]
        candidate_points = points
        idx = (s_values / self.centerline_step).clamp(
            0.0, float(n_points - 2) - 1e-4
        )
        low = torch.floor(idx).long().clamp(0, n_points - 2)
        high = low + 1
        alpha = (idx - low.float()).unsqueeze(-1)
        expanded = candidate_points[:, :, None, :, :].expand(
            -1, -1, horizon, -1, -1
        )
        low_index = (
            low.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(-1, -1, -1, 1, 2)
        )
        high_index = (
            high.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(-1, -1, -1, 1, 2)
        )
        low_pts = torch.gather(expanded, 3, low_index).squeeze(3)
        high_pts = torch.gather(expanded, 3, high_index).squeeze(3)
        base = low_pts * (1.0 - alpha) + high_pts * alpha
        direction = high_pts - low_pts
        tangent = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        return base + normal * lateral.unsqueeze(-1) + residual

    def forward(
        self,
        *,
        visual: torch.Tensor,
        points: torch.Tensor,
        speeds: torch.Tensor,
        sigmas: torch.Tensor,
        cand_features: torch.Tensor,
        cand_valid: torch.Tensor,
        route_bev: torch.Tensor,
        action_modes: torch.Tensor,
        action_mode_weights: torch.Tensor,
        retrieval_candidates: torch.Tensor,
        static_features: torch.Tensor,
        behavior_features: torch.Tensor,
        prior: torch.Tensor,
        prior_weights: torch.Tensor,
        quality: torch.Tensor,
        context: torch.Tensor,
        proprio: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = visual.shape[0]
        device = visual.device
        visual_tokens = self.visual_proj(self.visual_norm(visual)) + self.visual_pos
        route_features = self.route_conv(route_bev)
        route_tokens = (
            route_features.flatten(2).transpose(1, 2) + self.route_pos
        )
        ego_input = torch.cat(
            [proprio, context, quality.view(batch, 1)], dim=-1
        )
        ego_vector = self.ego_proj(ego_input)
        ego_token = ego_vector.unsqueeze(1)
        prior_token = self.prior_proj(
            torch.cat(
                [prior.reshape(batch, -1), prior_weights.reshape(batch, -1)],
                dim=-1,
            )
        ).unsqueeze(1)
        retrieval_token = self.retrieval_proj(
            torch.cat(
                [
                    static_features,
                    behavior_features,
                    retrieval_candidates.reshape(batch, -1),
                    action_mode_weights.reshape(batch, -1),
                ],
                dim=-1,
            )
        ).unsqueeze(1)
        mode_token = self.mode_proj(
            action_modes.reshape(batch, -1)
        ).unsqueeze(1)
        cand_input = self._candidate_inputs(
            points, speeds, sigmas, cand_features
        )
        cand_emb = self.cand_encoder(cand_input) + self.cand_pos
        cand_tokens = (
            cand_emb + self.type_embed[:, 6:7]
        ) * cand_valid[:, :, None].float()
        types = self.type_embed
        tokens = torch.cat(
            [
                visual_tokens + types[:, 0:1],
                route_tokens + types[:, 1:2],
                ego_token + types[:, 2:3],
                prior_token + types[:, 3:4],
                retrieval_token + types[:, 4:5],
                mode_token + types[:, 5:6],
                cand_tokens,
            ],
            dim=1,
        )
        memory = self.global_norm(self.global_encoder(tokens))

        anchors = self.speed_anchors
        anchor_embed = self.anchor_embed.expand(batch, -1, -1, -1)
        route_queries = (
            cand_emb[:, :, None, :]
            + anchor_embed
            + ego_vector[:, None, None, :]
        )
        route_count = route_queries.shape[1] * route_queries.shape[2]
        route_queries = route_queries.reshape(batch, route_count, self.d_model)
        mean_index = route_count
        soft_index = route_count + 1
        route_branch_count = route_count + 2
        mean_query = (
            self.mean_query.expand(batch, -1, -1) + ego_vector[:, None, :]
        )
        soft_query = (
            self.soft_query.expand(batch, -1, -1) + ego_vector[:, None, :]
        )
        query_parts = [route_queries, mean_query, soft_query]
        if self.free_proposals > 0:
            free_queries = (
                self.free_queries
                + self.free_anchor
                + ego_vector[:, None, :]
            ).expand(batch, -1, -1)
            query_parts.append(free_queries)
        queries = torch.cat(query_parts, dim=1)
        decoded = self.query_norm(
            self.query_decoder(queries, memory=memory)
        )
        proposal_count = decoded.shape[1]

        increments = F.softplus(self.ds_head(decoded)) * self.ds_scale
        s_values = torch.cumsum(increments, dim=-1).clamp(
            0.0, (self.centerline_points - 1) * self.centerline_step - 0.05
        )
        lateral = self.lat_head(decoded) * 1.5
        residual = self.res_head(decoded).view(
            batch, proposal_count, self.horizon, 2
        ) * 0.5
        yaw_res = self.yaw_res_head(decoded) * 0.5

        candidate_points = (
            points[:, :, None, :, :]
            .expand(
                batch,
                points.shape[1],
                self.anchor_count,
                points.shape[2],
                2,
            )
            .reshape(batch, route_count, points.shape[2], 2)
        )
        soft_hidden = decoded[:, soft_index]  # [B, d]
        soft_logits = torch.einsum(
            "bd,bkd->bk", soft_hidden, cand_emb
        ) / math.sqrt(self.d_model)
        soft_logits = soft_logits.masked_fill(~cand_valid, -1e4)
        soft_weights = torch.softmax(soft_logits, dim=-1)
        soft_weights = soft_weights * cand_valid.float()
        soft_weights = soft_weights / soft_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        soft_center = torch.einsum(
            "bk,bknc->bnc", soft_weights, points
        )
        candidate_points = torch.cat(
            [
                candidate_points,
                points[:, 0:1],
                soft_center.unsqueeze(1),
            ],
            dim=1,
        )
        route_waypoints = self._reconstruct_route(
            candidate_points,
            s_values[:, :route_branch_count],
            lateral[:, :route_branch_count],
            residual[:, :route_branch_count],
        )
        waypoint_parts = [route_waypoints]
        if self.free_proposals > 0:
            prior_physical = denormalize_poses_torch(prior)
            prior_xy = prior_physical[:, :, :2]
            free_residual = self.free_res_head(
                decoded[:, route_branch_count:]
            ).view(batch, self.free_proposals, self.horizon, 2) * 2.0
            free_waypoints = prior_xy[:, None, :, :] + free_residual
            waypoint_parts.append(free_waypoints)
        all_waypoints = torch.cat(waypoint_parts, dim=1)

        previous = torch.cat(
            [
                torch.zeros(
                    batch, proposal_count, 1, 2, device=device
                ),
                all_waypoints[:, :, :-1, :],
            ],
            dim=2,
        )
        delta = all_waypoints - previous
        delta_norm = delta.norm(dim=-1, keepdim=True)
        safe_delta = torch.where(
            delta_norm < 1e-4,
            torch.tensor([1.0, 0.0], device=device, dtype=delta.dtype).expand_as(
                delta
            ),
            delta,
        )
        yaw_tangent = torch.atan2(safe_delta[..., 1], safe_delta[..., 0])
        all_yaw = yaw_tangent + yaw_res

        velocity = delta
        acceleration = velocity[:, :, 1:, :] - velocity[:, :, :-1, :]
        route_step = self._sample_route_bev(route_bev, all_waypoints).permute(
            0, 1, 3, 2
        )  # [B, P, T, C]
        route_sampled = torch.cat(
            [route_step.mean(dim=2), route_step.amax(dim=2)], dim=-1
        )
        candidate_meta = cand_features * self.cand_feature_scale
        route_meta = candidate_meta[:, :, None, :].expand(
            -1, -1, self.anchor_count, -1
        ).reshape(batch, route_count, -1)
        meta_parts = [route_meta, candidate_meta[:, 0:1], candidate_meta[:, 0:1]]
        if self.free_proposals > 0:
            free_meta = torch.zeros(
                batch,
                self.free_proposals,
                8,
                device=device,
                dtype=route_meta.dtype,
            )
            meta_parts.append(free_meta)
        meta = torch.cat(meta_parts, dim=1)
        free_flag_parts = [
            torch.zeros(
                batch,
                route_branch_count,
                1,
                device=device,
                dtype=route_meta.dtype,
            )
        ]
        if self.free_proposals > 0:
            free_flag_parts.append(
                torch.ones(
                    batch,
                    self.free_proposals,
                    1,
                    device=device,
                    dtype=route_meta.dtype,
                )
            )
        free_flag = torch.cat(free_flag_parts, dim=1)
        geometry_features = torch.cat(
            [
                all_waypoints.reshape(batch, proposal_count, -1) / 10.0,
                velocity.reshape(batch, proposal_count, -1) / 5.0,
                acceleration.reshape(batch, proposal_count, -1) / 2.0,
                lateral.reshape(batch, proposal_count, -1) / 2.0,
                residual.reshape(batch, proposal_count, -1),
                s_values.reshape(batch, proposal_count, -1) / 40.0,
                increments.reshape(batch, proposal_count, -1) / 5.0,
                yaw_res.reshape(batch, proposal_count, -1) / 0.5,
                torch.sin(all_yaw).reshape(batch, proposal_count, -1),
                torch.cos(all_yaw).reshape(batch, proposal_count, -1),
                route_sampled,
                meta,
                free_flag,
            ],
            dim=-1,
        )
        step_features = torch.cat(
            [
                all_waypoints / 10.0,
                velocity / 5.0,
                (increments / 5.0).unsqueeze(-1),
                (lateral / 2.0).unsqueeze(-1),
                residual,
                torch.sin(all_yaw).unsqueeze(-1),
                torch.cos(all_yaw).unsqueeze(-1),
                (yaw_res / 0.5).unsqueeze(-1),
                route_step,
                (s_values / 40.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        route_valid = cand_valid[:, :, None].expand(
            -1, -1, self.anchor_count
        ).reshape(batch, route_count)
        valid_parts = [
            route_valid,
            torch.ones(batch, 1, dtype=torch.bool, device=device),
            torch.ones(batch, 1, dtype=torch.bool, device=device),
        ]
        if self.free_proposals > 0:
            valid_parts.append(
                torch.ones(
                    batch,
                    self.free_proposals,
                    dtype=torch.bool,
                    device=device,
                )
            )
        proposal_valid = torch.cat(valid_parts, dim=1)
        utility = self.verifier(
            geometry_features.detach(),
            step_features.detach(),
            memory.detach(),
            valid_mask=proposal_valid,
        )
        attention_logits = utility.masked_fill(~proposal_valid, -1e4)
        mixture_weights = torch.softmax(
            attention_logits / self.mixture_tau, dim=-1
        )
        mixture_weights = mixture_weights * proposal_valid.float()
        mixture_weights = mixture_weights / mixture_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        mixture_waypoints = (
            mixture_weights[..., None, None] * all_waypoints.detach()
        ).sum(dim=1)
        sin_sum = (
            mixture_weights[..., None] * torch.sin(all_yaw.detach())
        ).sum(dim=1)
        cos_sum = (
            mixture_weights[..., None] * torch.cos(all_yaw.detach())
        ).sum(dim=1)
        mixture_yaw = torch.atan2(sin_sum, cos_sum)
        return {
            "all_waypoints": all_waypoints,
            "all_yaw": all_yaw,
            "all_utility": utility,
            "proposal_valid": proposal_valid,
            "mixture_waypoints": mixture_waypoints,
            "mixture_yaw": mixture_yaw,
            "mixture_weights": mixture_weights,
            "route_proposal_count": route_count,
            "mean_index": mean_index,
            "soft_mean_index": soft_index,
            "free_proposals": self.free_proposals,
            "memory_pool": memory.mean(dim=1),
        }


def route_planner_loss(
    outputs: dict[str, torch.Tensor],
    target_physical: torch.Tensor,
    *,
    imitation_weight: float = 1.0,
    utility_weight: float = 0.5,
    ranking_weight: float = 0.2,
    yaw_weight: float = 0.2,
    smooth_weight: float = 0.05,
    softmin_tau: float = 0.2,
    ranking_tau: float = 0.25,
    mean_weight: float = 1.0,
    mean_yaw_weight: float = 0.2,
    soft_mean_weight: float = 1.0,
    soft_mean_yaw_weight: float = 0.2,
    mixture_weight: float = 1.0,
    mixture_yaw_weight: float = 0.2,
) -> dict[str, torch.Tensor]:
    waypoints = outputs["all_waypoints"].float()
    yaw = outputs["all_yaw"].float()
    utility = outputs["all_utility"].float()
    valid = outputs["proposal_valid"]
    batch, proposals, horizon, _ = waypoints.shape
    target_xy = target_physical[:, :, :2].float()
    target_yaw = target_physical[:, :, 2].float()
    distance = torch.sqrt(
        ((waypoints - target_xy[:, None, :, :]) ** 2).sum(dim=-1) + 1e-6
    )
    per_proposal_ade = distance.mean(dim=-1)
    masked_ade = per_proposal_ade + (~valid).float() * 1e4
    best_index = masked_ade.argmin(dim=-1)
    best_ade = masked_ade.gather(1, best_index[:, None]).squeeze(1)
    softmin = -softmin_tau * torch.logsumexp(
        -masked_ade / softmin_tau, dim=-1
    )
    imitation = best_ade.mean() + 0.1 * softmin.mean()

    log_ade = torch.log(per_proposal_ade.clamp_min(0.05))
    valid_float = valid.float()
    valid_count = valid_float.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean_log = (log_ade.masked_fill(~valid, 0.0)).sum(
        dim=-1, keepdim=True
    ) / valid_count
    centered = torch.where(valid, log_ade - mean_log, torch.zeros_like(log_ade))
    std_log = torch.sqrt(
        (centered.pow(2) * valid_float).sum(dim=-1, keepdim=True)
        / valid_count
    ).clamp_min(1e-3)
    relative_target = (-centered / std_log).detach()
    utility_error = F.huber_loss(
        utility, relative_target, delta=0.5, reduction="none"
    )
    utility_loss = utility_error[valid].mean()

    ranking_logits = (utility / ranking_tau).masked_fill(~valid, -1e4)
    target_logits = (
        relative_target / ranking_tau
    ).masked_fill(~valid, -1e4)
    target_distribution = torch.softmax(target_logits, dim=-1).detach()
    ranking_loss = -(
        target_distribution * torch.log_softmax(ranking_logits, dim=-1)
    ).sum(dim=-1).mean()

    index_expand = best_index[:, None, None].expand(-1, 1, horizon)
    best_yaw = yaw.gather(1, index_expand).squeeze(1)
    yaw_loss = (1.0 - torch.cos(best_yaw - target_yaw)).mean()

    index_wp = best_index[:, None, None, None].expand(-1, 1, horizon, 2)
    best_waypoints = waypoints.gather(1, index_wp).squeeze(1)
    previous = torch.cat(
        [
            torch.zeros(
                batch, 1, 2, device=waypoints.device, dtype=waypoints.dtype
            ),
            best_waypoints[:, :-1],
        ],
        dim=1,
    )
    velocity = best_waypoints - previous
    acceleration = velocity[:, 1:] - velocity[:, :-1]
    smooth_loss = acceleration.pow(2).mean()

    mean_index = int(outputs.get("mean_index", -1))
    mean_ade = best_ade.mean()
    mean_yaw_loss = torch.zeros((), device=waypoints.device)
    mean_loss = torch.zeros((), device=waypoints.device)
    if 0 <= mean_index < proposals:
        mean_ade = per_proposal_ade[:, mean_index].mean()
        mean_loss = mean_ade
        mean_yaw = yaw[:, mean_index]
        mean_yaw_loss = (1.0 - torch.cos(mean_yaw - target_yaw)).mean()
    soft_index = int(outputs.get("soft_mean_index", -1))
    soft_mean_ade = mean_ade
    soft_mean_loss = torch.zeros((), device=waypoints.device)
    soft_mean_yaw_loss = torch.zeros((), device=waypoints.device)
    if 0 <= soft_index < proposals:
        soft_mean_ade = per_proposal_ade[:, soft_index].mean()
        soft_mean_loss = soft_mean_ade
        soft_yaw = yaw[:, soft_index]
        soft_mean_yaw_loss = (
            1.0 - torch.cos(soft_yaw - target_yaw)
        ).mean()
    mixture_waypoints = outputs.get("mixture_waypoints")
    mixture_yaw = outputs.get("mixture_yaw")
    mixture_ade = mean_ade
    mixture_loss = torch.zeros((), device=waypoints.device)
    mixture_yaw_loss = torch.zeros((), device=waypoints.device)
    if mixture_waypoints is not None:
        mixture_distance = torch.sqrt(
            ((mixture_waypoints.float() - target_xy) ** 2).sum(dim=-1) + 1e-6
        )
        mixture_ade = mixture_distance.mean()
        mixture_loss = mixture_ade
        if mixture_yaw is not None:
            mixture_yaw_loss = (
                1.0 - torch.cos(mixture_yaw.float() - target_yaw)
            ).mean()
    total = (
        float(imitation_weight) * imitation
        + float(utility_weight) * utility_loss
        + float(ranking_weight) * ranking_loss
        + float(yaw_weight) * yaw_loss
        + float(smooth_weight) * smooth_loss
        + float(mean_weight) * mean_loss
        + float(mean_yaw_weight) * mean_yaw_loss
        + float(soft_mean_weight) * soft_mean_loss
        + float(soft_mean_yaw_weight) * soft_mean_yaw_loss
        + float(mixture_weight) * mixture_loss
        + float(mixture_yaw_weight) * mixture_yaw_loss
    )
    selected_index = (
        utility.masked_fill(~valid, -1e9).argmax(dim=-1)
    )
    selected_ade = per_proposal_ade.gather(
        1, selected_index[:, None]
    ).squeeze(1).mean()
    free_count = int(outputs.get("free_proposals", 0))
    free_best = best_ade.mean()
    if free_count > 0 and free_count <= proposals:
        free_best = (
            per_proposal_ade[:, -free_count:].min(dim=-1).values.mean()
        )
    return {
        "loss": total,
        "imitation": imitation.detach(),
        "utility": utility_loss.detach(),
        "ranking": ranking_loss.detach(),
        "yaw": yaw_loss.detach(),
        "smooth": smooth_loss.detach(),
        "best_ade": best_ade.mean().detach(),
        "selected_ade": selected_ade.detach(),
        "mean_ade": mean_ade.detach(),
        "mean_yaw": mean_yaw_loss.detach(),
        "soft_mean_ade": soft_mean_ade.detach(),
        "soft_mean_yaw": soft_mean_yaw_loss.detach(),
        "mixture_ade": mixture_ade.detach(),
        "mixture_yaw": mixture_yaw_loss.detach(),
        "free_best_ade": free_best.detach(),
    }
