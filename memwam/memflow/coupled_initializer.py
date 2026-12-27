"""Coupled memory-plan initialization for frozen SimWAM.

A shared static plan is derived only from the static condition bank and is
consumed by both the video and action decoders.  A separate dynamic plan is
derived from the action/dynamic bank and is only visible to the action decoder,
preserving the static/dynamic isolation of the video pathway.  Action outputs
combine a direct conditional-mean trajectory head with multimodal hypotheses
anchored on retrieved trajectory modes.  A trajectory utility verifier scores
each candidate from its own geometry and the static/behavior context to avoid
the conditional-mean collapse of a single MSE trajectory.  Lightweight
cross-modal probes enforce that the shared static plan encodes route-relevant
information and that the action representation predicts low-frequency future
video content.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from memwam.memflow.retrieval_posterior import (
    BEHAVIOR_FEATURE_DIM,
    CANDIDATE_FEATURE_DIM,
    RETRIEVAL_CANDIDATE_COUNT,
    STATIC_FEATURE_DIM,
)
from memwam.memflow.route_geometry import (
    ROUTE_BEV_CHANNELS,
    ROUTE_BEV_HEIGHT,
    ROUTE_BEV_WIDTH,
)
from memwam.memflow.spectral_initializer import SpectralMemoryInitializer


class CoupledMemoryInitializer(SpectralMemoryInitializer):
    """Shared-plan video/action initializer with multimodal action hypotheses."""

    uses_coupled_initialization = True

    def __init__(self, *, plan_tokens: int = 8, hypotheses: int = 4, **kwargs) -> None:
        self.shared_action_residual = bool(kwargs.pop("shared_action_residual", True))
        self.use_retrieval_posterior = bool(
            kwargs.pop("use_retrieval_posterior", True)
        )
        self.use_mean_head = bool(kwargs.pop("use_mean_head", False))
        self.use_utility_verifier = bool(
            kwargs.pop("use_utility_verifier", False)
        )
        self.use_route_bev = bool(kwargs.pop("use_route_bev", False))
        self.use_feature_head = bool(kwargs.pop("use_feature_head", False))
        if self.use_feature_head and not self.use_mean_head:
            raise ValueError("use_feature_head requires use_mean_head")
        super().__init__(**kwargs)
        self.plan_tokens = int(plan_tokens)
        self.hypotheses = int(hypotheses)
        if self.plan_tokens <= 0 or self.hypotheses <= 0:
            raise ValueError("plan_tokens and hypotheses must be positive")
        self.static_plan_queries = nn.Parameter(
            torch.randn(1, self.plan_tokens, self.d_model) * 0.02
        )
        self.dynamic_plan_queries = nn.Parameter(
            torch.randn(1, self.plan_tokens, self.d_model) * 0.02
        )
        self.static_plan_attn = nn.MultiheadAttention(
            self.d_model,
            self.heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.dynamic_plan_attn = nn.MultiheadAttention(
            self.d_model,
            self.heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.static_plan_norm = nn.LayerNorm(self.d_model)
        self.dynamic_plan_norm = nn.LayerNorm(self.d_model)
        self.static_plan_ffn = nn.Sequential(
            nn.Linear(self.d_model, self.ffn_dim),
            nn.GELU(),
            nn.Linear(self.ffn_dim, self.d_model),
        )
        self.dynamic_plan_ffn = nn.Sequential(
            nn.Linear(self.d_model, self.ffn_dim),
            nn.GELU(),
            nn.Linear(self.ffn_dim, self.d_model),
        )
        self.action_hyp_out = nn.Linear(
            self.d_model, self.hypotheses * self.action_dim
        )
        nn.init.normal_(self.action_hyp_out.weight, std=0.0015)
        nn.init.zeros_(self.action_hyp_out.bias)
        self.hypothesis_logits = nn.Linear(self.d_model, self.hypotheses)
        nn.init.zeros_(self.hypothesis_logits.weight)
        nn.init.zeros_(self.hypothesis_logits.bias)
        if self.use_mean_head:
            self.action_mean_out = nn.Linear(self.d_model, self.action_dim)
            nn.init.zeros_(self.action_mean_out.weight)
            nn.init.zeros_(self.action_mean_out.bias)
            self.mean_logit = nn.Linear(self.d_model, 1)
            nn.init.zeros_(self.mean_logit.weight)
            nn.init.zeros_(self.mean_logit.bias)
        self.static_action_probe = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.action_horizon * self.action_dim),
        )
        self.action_video_probe = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.latent_channels),
        )
        self.static_feature_in = nn.Linear(STATIC_FEATURE_DIM, self.d_model)
        self.candidate_feature_in = nn.Linear(CANDIDATE_FEATURE_DIM, self.d_model)
        self.behavior_feature_in = nn.Linear(BEHAVIOR_FEATURE_DIM, self.d_model)
        self.mode_token_in = nn.Linear(self.action_dim, self.d_model)
        self.mode_weight_in = nn.Linear(1, self.d_model)
        self.static_type = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.candidate_pos = nn.Parameter(
            torch.randn(1, RETRIEVAL_CANDIDATE_COUNT, self.d_model) * 0.02
        )
        self.behavior_type = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.mode_pos = nn.Parameter(
            torch.randn(1, self.hypotheses, self.d_model) * 0.02
        )
        if self.use_route_bev:
            self.route_bev_encoder = nn.Sequential(
                nn.Conv2d(ROUTE_BEV_CHANNELS, 32, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
            )
            self.route_token_proj = nn.Linear(128, self.d_model)
            self.route_token_pos = nn.Parameter(
                torch.randn(1, 16, self.d_model) * 0.02
            )
            self.route_type = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        if self.use_feature_head:
            feature_dim = (
                self.proprio_dim
                + self.context_dim
                + self.action_horizon * self.action_dim * (1 + self.hypotheses)
                + self.hypotheses
                + STATIC_FEATURE_DIM
                + BEHAVIOR_FEATURE_DIM
                + RETRIEVAL_CANDIDATE_COUNT * CANDIDATE_FEATURE_DIM
                + 4 * self.latent_channels
                + 128
                + 1
            )
            self.feature_mean_head = nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(512, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(512, self.action_horizon * self.action_dim),
            )
            nn.init.zeros_(self.feature_mean_head[-1].weight)
            nn.init.zeros_(self.feature_mean_head[-1].bias)
        verifier_input_dim = (
            self.action_horizon * self.action_dim
            + 1
            + STATIC_FEATURE_DIM
            + BEHAVIOR_FEATURE_DIM
            + self.context_dim
            + self.proprio_dim
            + 1
        )
        self.mode_verifier = nn.Sequential(
            nn.Linear(verifier_input_dim, self.d_model // 4),
            nn.GELU(),
            nn.Linear(self.d_model // 4, 1),
        )
        nn.init.zeros_(self.mode_verifier[-1].weight)
        nn.init.zeros_(self.mode_verifier[-1].bias)

    def config(self) -> dict:
        payload = super().config()
        payload["plan_tokens"] = self.plan_tokens
        payload["hypotheses"] = self.hypotheses
        payload["shared_action_residual"] = self.shared_action_residual
        payload["use_retrieval_posterior"] = self.use_retrieval_posterior
        payload["use_mean_head"] = self.use_mean_head
        payload["use_utility_verifier"] = self.use_utility_verifier
        payload["use_route_bev"] = self.use_route_bev
        payload["use_feature_head"] = self.use_feature_head
        return payload

    def _build_plans(
        self,
        condition: torch.Tensor,
        static_condition: torch.Tensor,
        keep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = condition.shape[0]
        static_queries = self.static_plan_queries.expand(batch, -1, -1)
        static_plan, _ = self.static_plan_attn(
            static_queries, static_condition, static_condition
        )
        static_plan = self.static_plan_norm(
            static_queries + static_plan + self.static_plan_ffn(static_plan)
        )
        dynamic_queries = self.dynamic_plan_queries.expand(batch, -1, -1)
        dynamic_plan, _ = self.dynamic_plan_attn(
            dynamic_queries, condition, condition
        )
        dynamic_plan = self.dynamic_plan_norm(
            dynamic_queries + dynamic_plan + self.dynamic_plan_ffn(dynamic_plan)
        )
        plan_keep = keep.view(batch, 1, 1)
        null_token = self.null_memory_token.expand(
            batch, self.plan_tokens, self.d_model
        )
        static_plan = static_plan * plan_keep + (1.0 - plan_keep) * null_token
        dynamic_plan = dynamic_plan * plan_keep + (1.0 - plan_keep) * null_token
        return static_plan, dynamic_plan

    def predict_clean(
        self,
        *,
        memory_latent: torch.Tensor,
        current_latent: torch.Tensor,
        retime=None,
        retime_frames: int = 9,
        frame_confidence: Optional[torch.Tensor] = None,
        memory_reliability: Optional[torch.Tensor] = None,
        memory_variance: Optional[torch.Tensor] = None,
        memory_band_precision: Optional[torch.Tensor] = None,
        action_prior_norm: Optional[torch.Tensor] = None,
        action_prior_weights: Optional[torch.Tensor] = None,
        action_quality: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        action_modes: Optional[torch.Tensor] = None,
        action_mode_weights: Optional[torch.Tensor] = None,
        candidate_features: Optional[torch.Tensor] = None,
        static_features: Optional[torch.Tensor] = None,
        behavior_features: Optional[torch.Tensor] = None,
        route_bev: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        device = memory_latent.device
        batch = int(memory_latent.shape[0])
        current = self._current_latent(current_latent, batch, device)
        reliability = self._reliability_map(
            memory_reliability,
            batch,
            device,
            retime=retime,
            retime_frames=retime_frames,
        )
        precision = self._precision_map(
            memory_variance,
            batch,
            device,
            retime=retime,
            retime_frames=retime_frames,
        )
        if self.variance_precision:
            cell_confidence = reliability[:, None] * precision[:, None]
            precision_summary = precision.mean(dim=(1, 2, 3))
        else:
            cell_confidence = reliability[:, None]
            precision_summary = torch.ones(batch, device=device)
        band_confidence = self._band_confidence(
            memory_band_precision, batch, device
        )
        prior = self._action_prior(action_prior_norm, batch, device)
        condition, static_condition, keep = self.encode_condition(
            memory_latent=memory_latent,
            current_latent=current_latent,
            retime=retime,
            retime_frames=int(retime_frames),
            frame_confidence=frame_confidence,
            memory_reliability=memory_reliability,
            memory_variance=memory_variance,
            memory_band_precision=memory_band_precision,
            action_prior_norm=action_prior_norm,
            action_prior_weights=action_prior_weights,
            action_quality=action_quality,
            context=context,
            proprio=proprio,
            memory_mask=memory_mask,
        )
        mode_base = prior[:, None].expand(
            batch, self.hypotheses, self.action_horizon, self.action_dim
        )
        anchor_mean = prior
        static_for_verify = (
            static_features.float()
            if static_features is not None
            else torch.zeros(batch, STATIC_FEATURE_DIM, device=device)
        )
        behavior_for_verify = (
            behavior_features.float()
            if behavior_features is not None
            else torch.zeros(batch, BEHAVIOR_FEATURE_DIM, device=device)
        )
        if context is not None:
            context_for_verify = context.float().to(device)
            if context_for_verify.ndim == 1:
                context_for_verify = context_for_verify.unsqueeze(0)
        else:
            context_for_verify = torch.zeros(
                batch, self.context_dim, device=device
            )
        if proprio is not None:
            proprio_for_verify = proprio.float().to(device)
            if proprio_for_verify.ndim == 1:
                proprio_for_verify = proprio_for_verify.unsqueeze(0)
        else:
            proprio_for_verify = torch.zeros(
                batch, self.proprio_dim, device=device
            )
        quality_for_verify = (
            action_quality.float().to(device).view(batch, 1)
            if action_quality is not None
            else torch.ones(batch, 1, device=device)
        )
        mode_verifier_logits = None
        mode_count = self.hypotheses
        if self.use_retrieval_posterior:
            if static_features is None:
                static_features = torch.zeros(
                    batch, STATIC_FEATURE_DIM, device=device
                )
            if candidate_features is None:
                candidate_features = torch.zeros(
                    batch,
                    RETRIEVAL_CANDIDATE_COUNT,
                    CANDIDATE_FEATURE_DIM,
                    device=device,
                )
            if behavior_features is None:
                behavior_features = torch.zeros(
                    batch, BEHAVIOR_FEATURE_DIM, device=device
                )
            if action_modes is None:
                action_modes = prior[:, None].expand(
                    batch,
                    self.hypotheses,
                    self.action_horizon,
                    self.action_dim,
                )
            if action_mode_weights is None:
                action_mode_weights = torch.ones(
                    batch, action_modes.shape[1], device=device
                )
            keep_view = keep.view(batch, 1, 1)
            null = self.null_memory_token.expand(batch, 1, self.d_model)
            static_extra = torch.cat(
                [
                    self.static_feature_in(static_features.float()).unsqueeze(1)
                    + self.static_type,
                    self.candidate_feature_in(candidate_features.float())
                    + self.candidate_pos,
                ],
                dim=1,
            )
            behavior_token = (
                self.behavior_feature_in(behavior_features.float()).unsqueeze(1)
                + self.behavior_type
            )
            mode_count = min(action_modes.shape[1], self.hypotheses)
            mode_tokens = (
                self.mode_token_in(action_modes.float()[:, :mode_count].mean(dim=2))
                + self.mode_weight_in(
                    action_mode_weights.float()[:, :mode_count].unsqueeze(-1)
                )
                + self.mode_pos[:, :mode_count]
            )
            static_extra = static_extra * keep_view + (1.0 - keep_view) * null
            behavior_token = behavior_token * keep_view + (1.0 - keep_view) * null
            mode_tokens = mode_tokens * keep_view + (1.0 - keep_view) * null[:, :1]
            condition = torch.cat(
                [condition, static_extra, behavior_token, mode_tokens], dim=1
            )
            static_condition = torch.cat(
                [static_condition, static_extra], dim=1
            )
            modes = action_modes.float()[:, : self.hypotheses]
            if modes.shape[1] < self.hypotheses:
                pad = prior[:, None].expand(
                    batch,
                    self.hypotheses - modes.shape[1],
                    self.action_horizon,
                    self.action_dim,
                )
                modes = torch.cat([modes, pad], dim=1)
            keep4 = keep.view(batch, 1, 1, 1)
            mode_base = keep4 * modes + (1.0 - keep4) * prior[:, None]
            anchor_weights = (
                action_mode_weights.float()[:, :mode_count].clamp_min(0.0)
                if action_mode_weights is not None
                else torch.ones(batch, mode_count, device=device)
            )
            anchor_weights = anchor_weights / anchor_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-6)
            anchor_mean = (
                mode_base[:, :mode_count] * anchor_weights[:, :, None, None]
            ).sum(dim=1)
            if not self.use_utility_verifier:
                weights_for_verify = (
                    action_mode_weights.float()[:, :mode_count]
                    if action_mode_weights is not None
                    else torch.ones(batch, mode_count, device=device)
                )
                verifier_tokens = torch.cat(
                    [
                        action_modes.float()[:, :mode_count].reshape(
                            batch, mode_count, -1
                        ),
                        weights_for_verify.unsqueeze(-1),
                        static_for_verify[:, None].expand(batch, mode_count, -1),
                        behavior_for_verify[:, None].expand(batch, mode_count, -1),
                        context_for_verify[:, None].expand(batch, mode_count, -1),
                        proprio_for_verify[:, None].expand(batch, mode_count, -1),
                        quality_for_verify[:, None].expand(batch, mode_count, 1),
                    ],
                    dim=-1,
                )
                mode_verifier_logits = self.mode_verifier(verifier_tokens).squeeze(-1)
        route_pool = None
        if self.use_route_bev:
            if route_bev is None:
                route_bev = torch.zeros(
                    batch,
                    ROUTE_BEV_CHANNELS,
                    ROUTE_BEV_HEIGHT,
                    ROUTE_BEV_WIDTH,
                    device=device,
                )
            route_features = self.route_bev_encoder(route_bev.float())
            route_pool = route_features.mean(dim=(2, 3))
            route_tokens = (
                self.route_token_proj(
                    route_features.flatten(2).transpose(1, 2)
                )
                + self.route_token_pos
                + self.route_type
            )
            route_keep = keep.view(batch, 1, 1)
            route_null = self.null_memory_token.expand(
                batch, route_tokens.shape[1], self.d_model
            )
            route_tokens = route_tokens * route_keep + (1.0 - route_keep) * route_null
            condition = torch.cat([condition, route_tokens], dim=1)
            static_condition = torch.cat([static_condition, route_tokens], dim=1)
        static_plan, dynamic_plan = self._build_plans(condition, static_condition, keep)
        condition = torch.cat([condition, static_plan, dynamic_plan], dim=1)
        static_condition = torch.cat([static_condition, static_plan], dim=1)
        anchor = current.expand(
            -1, -1, self.latent_frames, -1, -1
        ).contiguous()
        video_tokens = (
            self._stem(anchor)
            + self.latent_pos_embedding
            + self.modality_embedding.weight[self.MODALITY_VIDEO]
        )
        action_tokens = (
            self.action_in(prior)
            + self.action_pos_embedding
            + self.modality_embedding.weight[self.MODALITY_ACTION]
        )
        timesteps = torch.zeros(batch, device=device, dtype=torch.float32)
        time_embedding = self.time_embed(timesteps)
        for block in self.flow_blocks:
            video_tokens, action_tokens = block(
                video_tokens,
                action_tokens,
                condition,
                static_condition,
                time_embedding,
            )
        video_tokens = self.final_norm_video(video_tokens)
        action_tokens = self.final_norm_action(action_tokens)
        delta_video = self._unpatchify(self.video_out(video_tokens).float())
        cell_logits = self.cell_gate_out(video_tokens).float().squeeze(-1)
        cell_logits = cell_logits.view(
            batch, self.grid_t, self.grid_h, self.grid_w
        ).unsqueeze(1)
        cell_logits = F.interpolate(
            cell_logits,
            size=(self.latent_frames, self.latent_height, self.latent_width),
            mode="trilinear",
            align_corners=False,
        )
        cell_scale = torch.sigmoid(cell_logits) * (
            0.25 + 0.75 * cell_confidence
        )
        band_logits = self.band_gate_out(
            static_condition.float().mean(dim=1)
        ).float()
        band_gates = torch.sigmoid(band_logits) * (
            0.25 + 0.75 * band_confidence * precision_summary[:, None]
        )
        from memwam.memflow.spectral import combine_bands, split_bands

        parts = split_bands(delta_video, self.spectral_band_masks)
        delta_video = combine_bands(parts, band_gates) * cell_scale
        z_hat = (
            current.expand(-1, -1, self.latent_frames, -1, -1) + delta_video
        )
        z_hat = z_hat.clone()
        z_hat[:, :, 0:1] = current

        shared_delta = self.action_out(action_tokens).float()
        delta_hyp = self.action_hyp_out(action_tokens).float().view(
            batch,
            self.action_horizon,
            self.hypotheses,
            self.action_dim,
        )
        delta_hyp = delta_hyp.permute(0, 2, 1, 3).contiguous()
        if self.shared_action_residual:
            shared = shared_delta[:, None]
        else:
            shared = torch.zeros(
                batch, 1, self.action_horizon, self.action_dim, device=device
            )
        action_hypotheses = mode_base + shared + delta_hyp
        action_mean = None
        if self.use_mean_head:
            action_mean = anchor_mean + self.action_mean_out(action_tokens).float()
            if self.use_feature_head:

                def _batch_tensor(value, dim):
                    if value is None:
                        return torch.zeros(batch, dim, device=device)
                    tensor = value.float().to(device)
                    if tensor.ndim == 1:
                        if dim == 1 and tensor.numel() == batch:
                            tensor = tensor.view(batch, 1)
                        else:
                            tensor = tensor.unsqueeze(0)
                    if tensor.shape[0] == 1 and batch > 1:
                        tensor = tensor.expand(batch, -1)
                    return tensor.reshape(batch, dim)

                mode_feat = mode_base.float().reshape(batch, -1)
                if action_mode_weights is not None:
                    weights_feat = action_mode_weights.float()[
                        :, : self.hypotheses
                    ].to(device)
                else:
                    weights_feat = torch.zeros(
                        batch, self.hypotheses, device=device
                    )
                if weights_feat.shape[1] < self.hypotheses:
                    weights_feat = F.pad(
                        weights_feat,
                        (0, self.hypotheses - weights_feat.shape[1]),
                    )
                static_feat = _batch_tensor(static_features, STATIC_FEATURE_DIM)
                behavior_feat = _batch_tensor(
                    behavior_features, BEHAVIOR_FEATURE_DIM
                )
                candidate_feat = _batch_tensor(
                    candidate_features,
                    RETRIEVAL_CANDIDATE_COUNT * CANDIDATE_FEATURE_DIM,
                )
                current_float = current.float()
                memory_float = memory_latent.float()
                current_stats = torch.cat(
                    [
                        current_float.mean(dim=(2, 3, 4)),
                        current_float.std(dim=(2, 3, 4)),
                    ],
                    dim=-1,
                )
                memory_stats = torch.cat(
                    [
                        memory_float.mean(dim=(2, 3, 4)),
                        memory_float.std(dim=(2, 3, 4)),
                    ],
                    dim=-1,
                )
                route_feat = (
                    route_pool.float()
                    if route_pool is not None
                    else torch.zeros(batch, 128, device=device)
                )
                feature_vector = torch.cat(
                    [
                        _batch_tensor(proprio, self.proprio_dim),
                        _batch_tensor(context, self.context_dim),
                        prior.float().reshape(batch, -1),
                        mode_feat,
                        weights_feat,
                        static_feat,
                        behavior_feat,
                        candidate_feat,
                        current_stats,
                        memory_stats,
                        route_feat,
                        _batch_tensor(action_quality, 1),
                    ],
                    dim=-1,
                ).detach()
                action_mean = action_mean + self.feature_mean_head(
                    feature_vector
                ).view(batch, self.action_horizon, self.action_dim)
            candidates = torch.cat(
                [action_mean.unsqueeze(1), action_hypotheses], dim=1
            )
        else:
            candidates = action_hypotheses
        plan_summary = (
            action_tokens.mean(dim=1)
            + static_plan.mean(dim=1)
            + dynamic_plan.mean(dim=1)
        ) / 3.0
        hyp_logits = self.hypothesis_logits(plan_summary).float()
        if self.use_mean_head:
            mean_logit = self.mean_logit(plan_summary).float()
            hyp_logits = torch.cat([mean_logit, hyp_logits], dim=1)
        if mode_verifier_logits is not None:
            if mode_verifier_logits.shape[1] == hyp_logits.shape[1]:
                hyp_logits = hyp_logits + mode_verifier_logits
            else:
                hyp_logits[:, : mode_verifier_logits.shape[1]] = (
                    hyp_logits[:, : mode_verifier_logits.shape[1]]
                    + mode_verifier_logits
                )
        verifier_scores = None
        if self.use_utility_verifier:
            candidate_count = int(candidates.shape[1])
            trajectories = candidates.float().detach().reshape(
                batch, candidate_count, -1
            )
            mean_flag = torch.zeros(
                batch, candidate_count, 1, device=device, dtype=torch.float32
            )
            if self.use_mean_head:
                mean_flag[:, 0, 0] = 1.0
            candidate_tokens = torch.cat(
                [
                    trajectories,
                    mean_flag,
                    static_for_verify[:, None].expand(batch, candidate_count, -1),
                    behavior_for_verify[:, None].expand(batch, candidate_count, -1),
                    context_for_verify[:, None].expand(batch, candidate_count, -1),
                    proprio_for_verify[:, None].expand(batch, candidate_count, -1),
                    quality_for_verify[:, None].expand(batch, candidate_count, 1),
                ],
                dim=-1,
            )
            verifier_scores = (
                self.mode_verifier(candidate_tokens).squeeze(-1).float()
            )
            hyp_logits = hyp_logits + verifier_scores
        selected = hyp_logits.argmax(dim=-1)
        gather_index = selected.view(batch, 1, 1, 1).expand(
            -1, 1, self.action_horizon, self.action_dim
        )
        action_latent = candidates.gather(1, gather_index).squeeze(1)
        static_pool = static_plan.mean(dim=1)
        static_action_probe = self.static_action_probe(static_pool).float().view(
            batch, self.action_horizon, self.action_dim
        )
        action_video_probe = self.action_video_probe(plan_summary).float()
        output = {
            "video_latent": z_hat,
            "action_latent": action_latent,
            "action_hypotheses": action_hypotheses,
            "hypothesis_logits": hyp_logits,
            "static_action_probe": static_action_probe,
            "action_video_probe": action_video_probe,
            "video_delta": delta_video,
            "band_gates": band_gates,
            "cell_gate": cell_scale,
            "condition_tokens": condition,
            "static_condition_tokens": static_condition,
            "static_plan_tokens": static_plan,
            "dynamic_plan_tokens": dynamic_plan,
            "memory_mask": keep,
        }
        if self.use_mean_head:
            output["action_mean"] = action_mean
        if self.use_utility_verifier:
            output["candidates"] = candidates
            output["verifier_scores"] = verifier_scores
        return output
