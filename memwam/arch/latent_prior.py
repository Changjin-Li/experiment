"""Memory-conditioned latent prior and coupled flow denoiser."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from memwam.arch.blocks import (
    ConditionBlock,
    CoupledFlowBlock,
    TimestepEmbedder,
)


def patchify_video_latent(
    latent: torch.Tensor,
    patch_t: int = 1,
    patch_h: int = 4,
    patch_w: int = 7,
) -> torch.Tensor:
    batch, channels, frames, height, width = latent.shape
    gt = frames // patch_t
    gh = height // patch_h
    gw = width // patch_w
    if gt * patch_t != frames or gh * patch_h != height or gw * patch_w != width:
        raise ValueError(
            f"latent shape {tuple(latent.shape)} not divisible by patch "
            f"{(patch_t, patch_h, patch_w)}"
        )
    tokens = latent.reshape(
        batch, channels, gt, patch_t, gh, patch_h, gw, patch_w
    )
    tokens = tokens.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    patch_dim = channels * patch_t * patch_h * patch_w
    return tokens.view(batch, gt * gh * gw, patch_dim)


def unpatchify_video_latent(
    tokens: torch.Tensor,
    channels: int,
    frames: int,
    height: int,
    width: int,
    patch_t: int = 1,
    patch_h: int = 4,
    patch_w: int = 7,
) -> torch.Tensor:
    batch = tokens.shape[0]
    gt = frames // patch_t
    gh = height // patch_h
    gw = width // patch_w
    values = tokens.view(
        batch,
        gt,
        gh,
        gw,
        channels,
        patch_t,
        patch_h,
        patch_w,
    )
    values = values.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return values.view(batch, channels, frames, height, width)


class MemoryConditionedLatentPrior(nn.Module):
    """Predict memory-conditioned video/action latent distributions."""

    def __init__(
        self,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        latent_channels: int = 48,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        action_horizon: int = 8,
        action_dim: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.patch_t = int(patch_t)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.grid_t = self.latent_frames // self.patch_t
        self.grid_h = self.latent_height // self.patch_h
        self.grid_w = self.latent_width // self.patch_w
        self.num_video_tokens = self.grid_t * self.grid_h * self.grid_w
        self.patch_dim = (
            self.latent_channels * self.patch_t * self.patch_h * self.patch_w
        )
        self.video_queries = nn.Parameter(
            torch.randn(1, self.num_video_tokens, d_model) * 0.02
        )
        self.video_pos = nn.Parameter(
            torch.randn(1, self.num_video_tokens, d_model) * 0.02
        )
        self.action_queries = nn.Parameter(
            torch.randn(1, self.action_horizon, d_model) * 0.02
        )
        self.action_pos = nn.Parameter(
            torch.randn(1, self.action_horizon, d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(2, d_model) * 0.02
        )
        self.condition_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    d_model,
                    heads,
                    ffn_dim=2 * d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(layers), 1))
            ]
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=max(int(layers), 1)
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.video_mu = nn.Linear(d_model, self.patch_dim)
        self.video_logvar = nn.Linear(d_model, self.patch_dim)
        self.action_mu = nn.Linear(d_model, self.action_dim)
        self.action_logvar = nn.Linear(d_model, self.action_dim)
        self.condition_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = condition_tokens.shape[0]
        if condition_mask is None:
            condition_mask = torch.ones(
                condition_tokens.shape[:2],
                device=condition_tokens.device,
                dtype=torch.bool,
            )
        fused = condition_tokens
        for block in self.condition_blocks:
            fused = block(fused, self_mask=condition_mask)
        fused = self.condition_norm(fused)
        video_query = (
            self.video_queries + self.video_pos + self.type_embedding[0]
        ).expand(batch, -1, -1)
        action_query = (
            self.action_queries + self.action_pos + self.type_embedding[1]
        ).expand(batch, -1, -1)
        queries = torch.cat([video_query, action_query], dim=1)
        decoded = self.decoder(
            queries,
            fused,
            memory_key_padding_mask=~condition_mask,
        )
        decoded = self.output_norm(decoded)
        video_hidden = decoded[:, : self.num_video_tokens]
        action_hidden = decoded[:, self.num_video_tokens :]
        video_mu = self.video_mu(video_hidden)
        video_logvar = self.video_logvar(video_hidden).clamp(-6.0, 2.0)
        action_mu = self.action_mu(action_hidden)
        action_logvar = self.action_logvar(action_hidden).clamp(-6.0, 2.0)
        return {
            "video_mu": video_mu,
            "video_logvar": video_logvar,
            "action_mu": action_mu,
            "action_logvar": action_logvar,
        }

    def sample(
        self,
        prior_outputs: dict[str, torch.Tensor],
        noise_video: torch.Tensor | None = None,
        noise_action: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        video_mu = prior_outputs["video_mu"]
        action_mu = prior_outputs["action_mu"]
        video_std = torch.exp(
            0.5 * prior_outputs["video_logvar"]
        )
        action_std = torch.exp(
            0.5 * prior_outputs["action_logvar"]
        )
        if noise_video is None:
            noise_video = torch.randn_like(video_mu)
        if noise_action is None:
            noise_action = torch.randn_like(action_mu)
        return {
            "video_sample": video_mu + video_std * noise_video,
            "action_sample": action_mu + action_std * noise_action,
            "video_mu": video_mu,
            "action_mu": action_mu,
        }

    def unpatchify(self, video_tokens: torch.Tensor) -> torch.Tensor:
        return unpatchify_video_latent(
            video_tokens,
            self.latent_channels,
            self.latent_frames,
            self.latent_height,
            self.latent_width,
            self.patch_t,
            self.patch_h,
            self.patch_w,
        )

    def config_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "latent_channels": self.latent_channels,
            "latent_frames": self.latent_frames,
            "latent_height": self.latent_height,
            "latent_width": self.latent_width,
            "patch_t": self.patch_t,
            "patch_h": self.patch_h,
            "patch_w": self.patch_w,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "num_video_tokens": self.num_video_tokens,
            "patch_dim": self.patch_dim,
        }


class MemoryConditionedLatentFlow(nn.Module):
    """Coupled memory-conditioned flow denoiser over video/action latents."""

    def __init__(
        self,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        latent_channels: int = 48,
        latent_frames: int = 3,
        latent_height: int = 24,
        latent_width: int = 42,
        patch_t: int = 1,
        patch_h: int = 4,
        patch_w: int = 7,
        action_horizon: int = 8,
        action_dim: int = 3,
        modulation_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.patch_t = int(patch_t)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.grid_t = self.latent_frames // self.patch_t
        self.grid_h = self.latent_height // self.patch_h
        self.grid_w = self.latent_width // self.patch_w
        self.num_video_tokens = self.grid_t * self.grid_h * self.grid_w
        self.patch_dim = (
            self.latent_channels * self.patch_t * self.patch_h * self.patch_w
        )
        self.video_in = nn.Linear(self.patch_dim, d_model)
        self.action_in = nn.Linear(action_dim, d_model)
        self.video_position = nn.Parameter(
            torch.randn(1, self.num_video_tokens, d_model) * 0.02
        )
        self.action_position = nn.Parameter(
            torch.randn(1, self.action_horizon, d_model) * 0.02
        )
        self.time_embed = TimestepEmbedder(d_model)
        self.condition_blocks = nn.ModuleList(
            [
                ConditionBlock(
                    d_model,
                    heads,
                    ffn_dim=2 * d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(layers), 1))
            ]
        )
        self.condition_norm = nn.LayerNorm(d_model)
        self.flow_blocks = nn.ModuleList(
            [
                CoupledFlowBlock(
                    d_model,
                    heads,
                    ffn_dim=2 * d_model,
                    modulation_hidden=modulation_hidden,
                    dropout=dropout,
                )
                for _ in range(max(int(layers), 1))
            ]
        )
        self.norm_video = nn.LayerNorm(d_model)
        self.norm_action = nn.LayerNorm(d_model)
        self.video_out = nn.Linear(d_model, self.patch_dim)
        self.action_out = nn.Linear(d_model, action_dim)
        nn.init.zeros_(self.video_out.weight)
        nn.init.zeros_(self.video_out.bias)
        nn.init.zeros_(self.action_out.weight)
        nn.init.zeros_(self.action_out.bias)

    def forward(
        self,
        *,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if condition_mask is None:
            condition_mask = torch.ones(
                condition_tokens.shape[:2],
                device=condition_tokens.device,
                dtype=torch.bool,
            )
        fused = condition_tokens
        for block in self.condition_blocks:
            fused = block(fused, self_mask=condition_mask)
        fused = self.condition_norm(fused)
        video_tokens = (
            self.video_in(video_tokens)
            + self.video_position
        )
        action_tokens = (
            self.action_in(action_tokens)
            + self.action_position
        )
        time_embedding = self.time_embed(timesteps)
        for block in self.flow_blocks:
            video_tokens, action_tokens = block(
                video_tokens,
                action_tokens,
                fused,
                fused,
                time_embedding,
                condition_mask=condition_mask,
            )
        video_velocity = self.video_out(
            self.norm_video(video_tokens)
        )
        action_velocity = self.action_out(
            self.norm_action(action_tokens)
        )
        return {
            "video_velocity": video_velocity,
            "action_velocity": action_velocity,
        }

    def unpatchify(self, video_tokens: torch.Tensor) -> torch.Tensor:
        return unpatchify_video_latent(
            video_tokens,
            self.latent_channels,
            self.latent_frames,
            self.latent_height,
            self.latent_width,
            self.patch_t,
            self.patch_h,
            self.patch_w,
        )

    def config_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "latent_channels": self.latent_channels,
            "latent_frames": self.latent_frames,
            "latent_height": self.latent_height,
            "latent_width": self.latent_width,
            "patch_t": self.patch_t,
            "patch_h": self.patch_h,
            "patch_w": self.patch_w,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "num_video_tokens": self.num_video_tokens,
            "patch_dim": self.patch_dim,
        }
