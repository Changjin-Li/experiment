"""Memory-anchored coupled video-action flow prior (MAC-Flow)."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from memwam.memflow.action_utils import retime_latent
from memwam.memflow.video.transformer import (
    ConditionBlock,
    CoupledFlowBlock,
    TimestepEmbedder,
)


class MemoryConditionedFlowPrior(nn.Module):
    """Joint video/action rectified-flow prior conditioned on 3D memory tokens.

    The model learns ``p_theta(z_video, z_action | memory, current scene)``
    directly with conditional flow matching.  Static memory/current tokens are
    isolated from trajectory/dynamic condition tokens: video flow queries only
    cross-attend to the static bank, while action queries read both banks.  At
    inference its velocity field is integrated from pure noise to a handoff
    time ``t0 < 1`` to produce the initial latent states consumed by the frozen
    SimWAM world model.
    """

    MODALITY_VIDEO = 0
    MODALITY_ACTION = 1
    MODALITY_MEMORY = 2
    MODALITY_CURRENT = 3
    MODALITY_BAND = 4
    MODALITY_ACTION_CONDITION = 5
    MODALITY_CONTEXT = 6
    NUM_MODALITIES = 7

    def __init__(
        self,
        *,
        latent_channels: int = 48,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
        action_horizon: int = 8,
        action_dim: int = 3,
        bands: int = 4,
        context_dim: int = 9,
        proprio_dim: int = 8,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        d_model: int = 768,
        depth: int = 16,
        condition_depth: int = 3,
        heads: int = 12,
        ffn_dim: int = 3072,
        modulation_hidden: int = 256,
        dropout: float = 0.0,
        memory_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.bands = int(bands)
        self.context_dim = int(context_dim)
        self.proprio_dim = int(proprio_dim)
        self.patch_t = int(patch_t)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.d_model = int(d_model)
        self.depth = int(depth)
        self.condition_depth = int(condition_depth)
        self.heads = int(heads)
        self.ffn_dim = int(ffn_dim)
        self.modulation_hidden = int(modulation_hidden)
        self.dropout = float(dropout)
        self.memory_dropout = float(memory_dropout)
        if self.latent_frames % self.patch_t != 0:
            raise ValueError(
                f"latent_frames={self.latent_frames} not divisible by patch_t={self.patch_t}"
            )
        if self.latent_height % self.patch_h != 0 or self.latent_width % self.patch_w != 0:
            raise ValueError(
                f"latent grid ({self.latent_height},{self.latent_width}) not divisible "
                f"by patch ({self.patch_h},{self.patch_w})"
            )
        self.grid_t = self.latent_frames // self.patch_t
        self.grid_h = self.latent_height // self.patch_h
        self.grid_w = self.latent_width // self.patch_w
        self.num_latent_tokens = self.grid_t * self.grid_h * self.grid_w
        self.current_num_tokens = self.grid_h * self.grid_w
        self.patch_dim = (
            self.latent_channels * self.patch_t * self.patch_h * self.patch_w
        )
        self.stem = nn.Conv3d(
            self.latent_channels,
            self.d_model,
            kernel_size=(self.patch_t, self.patch_h, self.patch_w),
            stride=(self.patch_t, self.patch_h, self.patch_w),
        )
        self.modality_embedding = nn.Embedding(self.NUM_MODALITIES, self.d_model)
        self.latent_pos_embedding = nn.Parameter(
            torch.randn(1, self.num_latent_tokens, self.d_model) * 0.02
        )
        self.action_pos_embedding = nn.Parameter(
            torch.randn(1, self.action_horizon, self.d_model) * 0.02
        )
        self.band_pos_embedding = nn.Parameter(
            torch.randn(1, self.bands * self.latent_frames, self.d_model) * 0.02
        )
        self.action_in = nn.Linear(self.action_dim, self.d_model)
        self.action_condition_in = nn.Linear(self.action_dim + 2, self.d_model)
        self.memory_feature_in = nn.Linear(3, self.d_model)
        self.band_in = nn.Linear(3, self.d_model)
        self.context_in = nn.Linear(
            self.context_dim + self.proprio_dim + 1, self.d_model
        )
        self.null_memory_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.null_memory_token, std=0.02)
        self.condition_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    self.heads,
                    self.ffn_dim,
                    dropout=self.dropout,
                )
                for _ in range(self.condition_depth)
            ]
        )
        self.condition_norm = nn.LayerNorm(self.d_model)
        self.time_embed = TimestepEmbedder(self.d_model)
        self.flow_blocks = nn.ModuleList(
            [
                CoupledFlowBlock(
                    self.d_model,
                    self.heads,
                    self.ffn_dim,
                    modulation_hidden=self.modulation_hidden,
                    dropout=self.dropout,
                )
                for _ in range(self.depth)
            ]
        )
        self.final_norm_video = nn.LayerNorm(self.d_model)
        self.final_norm_action = nn.LayerNorm(self.d_model)
        self.video_out = nn.Linear(self.d_model, self.patch_dim)
        self.action_out = nn.Linear(self.d_model, self.action_dim)
        nn.init.zeros_(self.video_out.weight)
        nn.init.zeros_(self.video_out.bias)
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)
        self.register_buffer(
            "band_ids",
            torch.arange(self.bands, dtype=torch.float32).repeat(
                self.latent_frames
            )
            / max(self.bands - 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "band_frame_ids",
            torch.arange(self.latent_frames, dtype=torch.float32)
            .repeat_interleave(self.bands)
            / max(self.latent_frames - 1, 1),
            persistent=False,
        )

    def config(self) -> dict:
        return {
            "latent_channels": self.latent_channels,
            "latent_frames": self.latent_frames,
            "latent_height": self.latent_height,
            "latent_width": self.latent_width,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "bands": self.bands,
            "context_dim": self.context_dim,
            "proprio_dim": self.proprio_dim,
            "patch_t": self.patch_t,
            "patch_h": self.patch_h,
            "patch_w": self.patch_w,
            "d_model": self.d_model,
            "depth": self.depth,
            "condition_depth": self.condition_depth,
            "heads": self.heads,
            "ffn_dim": self.ffn_dim,
            "modulation_hidden": self.modulation_hidden,
            "dropout": self.dropout,
            "memory_dropout": self.memory_dropout,
        }

    def parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))

    def _stem(self, latent: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(latent.float())
        return tokens.flatten(2).transpose(1, 2)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, token_count, _ = tokens.shape
        frames = token_count // (self.grid_h * self.grid_w)
        if frames * self.grid_h * self.grid_w != token_count:
            raise ValueError(
                f"token count {token_count} incompatible with spatial grid "
                f"{self.grid_h}x{self.grid_w}"
            )
        patches = tokens.view(
            batch,
            frames,
            self.grid_h,
            self.grid_w,
            self.latent_channels,
            self.patch_t,
            self.patch_h,
            self.patch_w,
        )
        patches = patches.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return patches.view(
            batch,
            self.latent_channels,
            frames * self.patch_t,
            self.grid_h * self.patch_h,
            self.grid_w * self.patch_w,
        )

    def _retime_map(self, values: torch.Tensor, retime, retime_frames: int):
        if retime is None or values.shape[1] <= 1:
            return values
        return retime_latent(
            values.unsqueeze(1).float(), retime, int(retime_frames)
        ).squeeze(1)

    def _memory_mask(self, batch: int, device, memory_mask=None) -> torch.Tensor:
        if memory_mask is not None:
            return memory_mask.float().to(device).view(-1)
        if self.training and self.memory_dropout > 0.0:
            keep = (torch.rand((batch,), device=device) >= self.memory_dropout).float()
            if float(keep.sum()) == 0.0:
                keep[0] = 1.0
            return keep
        return torch.ones(batch, device=device, dtype=torch.float32)

    def encode_condition(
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = memory_latent.device
        batch = int(memory_latent.shape[0])
        memory = memory_latent.float()
        current = current_latent.float()
        if current.ndim == 4:
            current = current.unsqueeze(0)
        if current.shape[0] == 1 and batch > 1:
            current = current.expand(batch, -1, -1, -1, -1)
        frames = memory.shape[2]
        height, width = memory.shape[-2:]
        if memory_reliability is None:
            reliability = torch.ones(
                batch, frames, height, width, device=device, dtype=torch.float32
            )
        else:
            reliability = memory_reliability.float().to(device)
            if reliability.ndim == 3:
                reliability = reliability.unsqueeze(0)
            if reliability.shape[0] == 1 and batch > 1:
                reliability = reliability.expand(batch, -1, -1, -1)
        if memory_variance is None:
            variance = torch.full_like(reliability, 0.25)
        else:
            variance = memory_variance.float().to(device)
            if variance.ndim == 3:
                variance = variance.unsqueeze(0)
            if variance.shape[0] == 1 and batch > 1:
                variance = variance.expand(batch, -1, -1, -1)
        if retime is not None:
            memory = retime_latent(memory, retime, int(retime_frames))
            reliability = self._retime_map(reliability, retime, int(retime_frames))
            variance = self._retime_map(variance, retime, int(retime_frames))
        anchored = memory + (current - memory[:, :, 0:1])
        anchored = torch.cat([current, anchored[:, :, 1:]], dim=2)

        if memory_band_precision is None:
            band_precision = torch.full(
                (batch, self.bands, frames),
                0.5,
                device=device,
                dtype=torch.float32,
            )
        else:
            band_precision = memory_band_precision.float().to(device)
            if band_precision.ndim == 2:
                band_precision = band_precision.unsqueeze(0)
            if band_precision.shape[0] == 1 and batch > 1:
                band_precision = band_precision.expand(batch, -1, -1)
            if band_precision.shape[1:] != (self.bands, frames):
                raise ValueError(
                    f"band_precision shape {tuple(band_precision.shape)} "
                    f"!= {(self.bands, frames)}"
                )

        keep = self._memory_mask(batch, device, memory_mask)
        memory_keep = keep.view(batch, 1, 1)
        null_token = self.null_memory_token.expand(batch, 1, self.d_model)

        memory_tokens = self._stem(anchored)
        pooled_reliability = F.avg_pool3d(
            reliability.unsqueeze(1),
            kernel_size=(1, self.patch_h, self.patch_w),
            stride=(1, self.patch_h, self.patch_w),
        )
        pooled_variance = F.avg_pool3d(
            torch.log1p(variance.clamp_min(0.0)).unsqueeze(1),
            kernel_size=(1, self.patch_h, self.patch_w),
            stride=(1, self.patch_h, self.patch_w),
        )
        if frame_confidence is None:
            confidence = torch.ones(
                batch, frames, device=device, dtype=torch.float32
            )
        else:
            confidence = frame_confidence.float().to(device)
            if confidence.ndim == 1:
                confidence = confidence.unsqueeze(0)
            if confidence.shape[0] == 1 and batch > 1:
                confidence = confidence.expand(batch, -1)
        confidence_map = confidence[:, :, None, None].expand(
            batch, frames, height, width
        )
        pooled_confidence = F.avg_pool3d(
            confidence_map.unsqueeze(1),
            kernel_size=(1, self.patch_h, self.patch_w),
            stride=(1, self.patch_h, self.patch_w),
        )
        scalar_features = torch.cat(
            [
                pooled_reliability.flatten(2).transpose(1, 2),
                pooled_variance.flatten(2).transpose(1, 2),
                pooled_confidence.flatten(2).transpose(1, 2),
            ],
            dim=-1,
        )
        memory_tokens = (
            memory_tokens
            + self.memory_feature_in(scalar_features)
            + self.latent_pos_embedding
            + self.modality_embedding.weight[self.MODALITY_MEMORY]
        )
        memory_tokens = memory_tokens * memory_keep + (1.0 - memory_keep) * null_token

        current_tokens = self._stem(current)
        current_tokens = (
            current_tokens
            + self.latent_pos_embedding[:, : self.current_num_tokens]
            + self.modality_embedding.weight[self.MODALITY_CURRENT]
        )

        band_features = torch.stack(
            [
                band_precision.permute(0, 2, 1).reshape(batch, -1),
                self.band_ids.view(1, -1).expand(batch, -1),
                self.band_frame_ids.view(1, -1).expand(batch, -1),
            ],
            dim=-1,
        )
        band_tokens = (
            self.band_in(band_features)
            + self.band_pos_embedding
            + self.modality_embedding.weight[self.MODALITY_BAND]
        )
        band_tokens = band_tokens * memory_keep + (1.0 - memory_keep) * null_token

        if action_prior_norm is None:
            prior = torch.zeros(
                batch, self.action_horizon, self.action_dim, device=device
            )
        else:
            prior = action_prior_norm.float().to(device)
            if prior.ndim == 2:
                prior = prior.unsqueeze(0)
        if action_prior_weights is None:
            weights = torch.ones(
                batch, self.action_horizon, device=device, dtype=torch.float32
            )
        else:
            weights = action_prior_weights.float().to(device)
            if weights.ndim == 1:
                weights = weights.unsqueeze(0)
        if action_quality is None:
            quality = torch.ones(batch, device=device, dtype=torch.float32)
        else:
            quality = action_quality.float().to(device).view(batch)
        action_condition_features = torch.cat(
            [
                prior,
                weights.unsqueeze(-1),
                quality[:, None, None].expand(batch, self.action_horizon, 1),
            ],
            dim=-1,
        )
        action_condition_tokens = (
            self.action_condition_in(action_condition_features)
            + self.action_pos_embedding
            + self.modality_embedding.weight[self.MODALITY_ACTION_CONDITION]
        )
        action_condition_tokens = (
            action_condition_tokens * memory_keep
            + (1.0 - memory_keep) * null_token
        )

        if context is None:
            context_values = torch.zeros(
                batch, self.context_dim, device=device, dtype=torch.float32
            )
        else:
            context_values = context.float().to(device)
            if context_values.ndim == 1:
                context_values = context_values.unsqueeze(0)
        if proprio is None:
            proprio_values = torch.zeros(
                batch, self.proprio_dim, device=device, dtype=torch.float32
            )
        else:
            proprio_values = proprio.float().to(device)
            if proprio_values.ndim == 1:
                proprio_values = proprio_values.unsqueeze(0)
        global_features = torch.cat(
            [context_values, proprio_values, quality.unsqueeze(-1)], dim=-1
        )
        global_token = (
            self.context_in(global_features).unsqueeze(1)
            + self.modality_embedding.weight[self.MODALITY_CONTEXT]
        )

        condition = torch.cat(
            [
                memory_tokens,
                current_tokens,
                band_tokens,
                action_condition_tokens,
                global_token,
            ],
            dim=1,
        )
        static_length = (
            memory_tokens.shape[1] + current_tokens.shape[1] + band_tokens.shape[1]
        )
        condition_mask = torch.ones(
            condition.shape[1],
            condition.shape[1],
            dtype=torch.bool,
            device=condition.device,
        )
        # Static token queries never attend to trajectory/dynamic condition keys,
        # while action tokens can read both banks.
        condition_mask[:static_length, static_length:] = False
        for block in self.condition_blocks:
            condition = block(condition, attention_mask=condition_mask)
        condition = self.condition_norm(condition)
        static_condition = condition[:, :static_length]
        return condition, static_condition, keep

    def _velocity_from_condition(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        condition_tokens: torch.Tensor,
        static_condition_tokens: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        time_embedding = self.time_embed(timesteps)
        for block in self.flow_blocks:
            video_tokens, action_tokens = block(
                video_tokens,
                action_tokens,
                condition_tokens,
                static_condition_tokens,
                time_embedding,
            )
        video_tokens = self.final_norm_video(video_tokens)
        action_tokens = self.final_norm_action(action_tokens)
        video_tokens = self.video_out(video_tokens)
        action_tokens = self.action_out(action_tokens)
        video_velocity = self._unpatchify(video_tokens)
        return video_velocity, action_tokens

    def forward(
        self,
        *,
        video_latent: torch.Tensor,
        action_latent: torch.Tensor,
        timestep: torch.Tensor,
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
    ) -> dict[str, torch.Tensor]:
        """Predict video/action velocities for a noisy latent state."""
        condition, static_condition, keep = self.encode_condition(
            memory_latent=memory_latent,
            current_latent=current_latent,
            retime=retime,
            retime_frames=retime_frames,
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
        video_tokens = (
            self._stem(video_latent)
            + self.latent_pos_embedding
            + self.modality_embedding.weight[self.MODALITY_VIDEO]
        )
        action_tokens = (
            self.action_in(action_latent.float())
            + self.action_pos_embedding
            + self.modality_embedding.weight[self.MODALITY_ACTION]
        )
        video_velocity, action_velocity = self._velocity_from_condition(
            video_tokens, action_tokens, condition, static_condition, timestep
        )
        return {
            "video_velocity": video_velocity,
            "action_velocity": action_velocity,
            "memory_mask": keep,
            "condition_tokens": condition,
            "static_condition_tokens": static_condition,
        }

    @torch.no_grad()
    def sample(
        self,
        *,
        memory_latent: torch.Tensor,
        current_latent: torch.Tensor,
        steps: int = 4,
        handoff_t: float = 0.5,
        cfg_scale: float = 1.0,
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
        video_noise: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        """Integrate the prior flow from noise ``t=1`` to ``handoff_t``."""
        batch = memory_latent.shape[0]
        device = memory_latent.device
        if video_noise is None:
            video_noise = torch.randn(
                (
                    batch,
                    self.latent_channels,
                    self.latent_frames,
                    self.latent_height,
                    self.latent_width,
                ),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        if action_noise is None:
            action_noise = torch.randn(
                (batch, self.action_horizon, self.action_dim),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        video_state = video_noise.float().clone()
        action_state = action_noise.float().clone()
        handoff_t = float(max(0.0, min(1.0, handoff_t)))
        if steps <= 0 or handoff_t >= 1.0:
            return {
                "video_latent": video_state,
                "action_latent": action_state,
                "video_noise": video_noise,
                "action_noise": action_noise,
                "timesteps": [],
            }
        condition_kwargs = {
            "memory_latent": memory_latent,
            "current_latent": current_latent,
            "retime": retime,
            "retime_frames": retime_frames,
            "frame_confidence": frame_confidence,
            "memory_reliability": memory_reliability,
            "memory_variance": memory_variance,
            "memory_band_precision": memory_band_precision,
            "action_prior_norm": action_prior_norm,
            "action_prior_weights": action_prior_weights,
            "action_quality": action_quality,
            "context": context,
            "proprio": proprio,
        }
        condition_cond, static_cond, _ = self.encode_condition(
            memory_mask=torch.ones(batch, device=device), **condition_kwargs
        )
        condition_uncond = None
        static_uncond = None
        if abs(float(cfg_scale) - 1.0) > 1e-6:
            condition_uncond, static_uncond, _ = self.encode_condition(
                memory_mask=torch.zeros(batch, device=device), **condition_kwargs
            )
        schedule = torch.linspace(
            1.0, handoff_t, int(steps) + 1, device=device, dtype=torch.float32
        )
        trajectory = []
        for index in range(int(steps)):
            timestep_value = schedule[index]
            timesteps = timestep_value.expand(batch)
            video_tokens = (
                self._stem(video_state)
                + self.latent_pos_embedding
                + self.modality_embedding.weight[self.MODALITY_VIDEO]
            )
            action_tokens = (
                self.action_in(action_state)
                + self.action_pos_embedding
                + self.modality_embedding.weight[self.MODALITY_ACTION]
            )
            video_velocity, action_velocity = self._velocity_from_condition(
                video_tokens,
                action_tokens,
                condition_cond,
                static_cond,
                timesteps,
            )
            if condition_uncond is not None:
                video_uncond, action_uncond = self._velocity_from_condition(
                    video_tokens,
                    action_tokens,
                    condition_uncond,
                    static_uncond,
                    timesteps,
                )
                video_velocity = video_uncond + float(cfg_scale) * (
                    video_velocity - video_uncond
                )
                action_velocity = action_uncond + float(cfg_scale) * (
                    action_velocity - action_uncond
                )
            delta = schedule[index + 1] - schedule[index]
            video_state = video_state + delta * video_velocity
            action_state = action_state + delta * action_velocity
            trajectory.append(
                {
                    "timestep": float(timestep_value.item()),
                    "video_norm": float(video_state.pow(2).mean().sqrt().item()),
                    "action_norm": float(action_state.pow(2).mean().sqrt().item()),
                }
            )
        return {
            "video_latent": video_state,
            "action_latent": action_state,
            "video_noise": video_noise,
            "action_noise": action_noise,
            "timesteps": trajectory,
        }
