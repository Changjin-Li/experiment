"""Spectral-anchored memory initialization for the frozen SimWAM world model."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from memwam.memflow.video.flow_model import MemoryConditionedFlowPrior
from memwam.memflow.video.spectral import (
    combine_bands,
    radial_band_masks,
    split_bands,
)


class SpectralMemoryInitializer(MemoryConditionedFlowPrior):
    """One-step spectral memory initializer instead of full latent generation.

    The static/video branch predicts only the spectral residual relative to the
    current-frame latent, gated per band by memory band confidence and per cell
    by posterior reliability.  The future latent estimate is converted into a
    SimWAM initial state ``(1 - sigma0) * z_hat + sigma0 * noise`` at inference,
    keeping the frozen world model unchanged.
    """

    uses_spectral_initialization = True

    def __init__(self, **kwargs) -> None:
        self.variance_precision = bool(kwargs.pop("variance_precision", True))
        super().__init__(**kwargs)
        self.cell_gate_out = nn.Linear(self.d_model, 1)
        nn.init.xavier_uniform_(self.cell_gate_out.weight)
        self.cell_gate_out.weight.data.mul_(0.05)
        nn.init.zeros_(self.cell_gate_out.bias)
        self.band_gate_out = nn.Linear(self.d_model, self.bands)
        nn.init.xavier_uniform_(self.band_gate_out.weight)
        self.band_gate_out.weight.data.mul_(0.05)
        with torch.no_grad():
            self.band_gate_out.bias.copy_(
                torch.linspace(0.0, -2.0, self.bands)
            )
        masks = radial_band_masks(
            self.latent_height, self.latent_width, self.bands
        )
        self.register_buffer("spectral_band_masks", masks, persistent=False)

    def config(self) -> dict:
        payload = super().config()
        payload["variance_precision"] = self.variance_precision
        return payload

    def _current_latent(
        self, current_latent: torch.Tensor, batch: int, device: torch.device
    ) -> torch.Tensor:
        current = current_latent.float().to(device)
        if current.ndim == 4:
            current = current.unsqueeze(0)
        if current.shape[0] == 1 and batch > 1:
            current = current.expand(batch, -1, -1, -1, -1)
        if current.shape[1:] != (
            self.latent_channels,
            1,
            self.latent_height,
            self.latent_width,
        ):
            raise ValueError(
                f"current latent shape {tuple(current.shape)} incompatible"
            )
        return current

    def _reliability_map(
        self,
        memory_reliability: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
        retime=None,
        retime_frames: int = 9,
    ) -> torch.Tensor:
        if memory_reliability is None:
            reliability = torch.ones(
                (batch, self.latent_frames, self.latent_height, self.latent_width),
                device=device,
                dtype=torch.float32,
            )
        else:
            reliability = memory_reliability.float().to(device)
            if reliability.ndim == 3:
                reliability = reliability.unsqueeze(0)
            if reliability.shape[0] == 1 and batch > 1:
                reliability = reliability.expand(batch, -1, -1, -1)
            if retime is not None:
                reliability = self._retime_map(
                    reliability, retime, int(retime_frames)
                )
        return reliability.clamp(0.0, 1.0)

    def _precision_map(
        self,
        memory_variance: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
        retime=None,
        retime_frames: int = 9,
    ) -> torch.Tensor:
        if memory_variance is None:
            return torch.ones(
                (batch, self.latent_frames, self.latent_height, self.latent_width),
                device=device,
                dtype=torch.float32,
            )
        variance = memory_variance.float().to(device)
        if variance.ndim == 3:
            variance = variance.unsqueeze(0)
        if variance.shape[0] == 1 and batch > 1:
            variance = variance.expand(batch, -1, -1, -1)
        if retime is not None:
            variance = self._retime_map(variance, retime, int(retime_frames))
        return (1.0 / (1.0 + variance.clamp_min(0.0))).clamp(0.0, 1.0)

    def _band_confidence(
        self,
        memory_band_precision: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
    ) -> torch.Tensor:
        if memory_band_precision is None:
            return torch.ones((batch, self.bands), device=device, dtype=torch.float32)
        band = memory_band_precision.float().to(device)
        if band.ndim == 2:
            band = band.unsqueeze(0)
        if band.shape[0] == 1 and batch > 1:
            band = band.expand(batch, -1, -1)
        if band.shape[1:] != (self.bands, self.latent_frames):
            raise ValueError(
                f"band precision shape {tuple(band.shape)} != "
                f"{(self.bands, self.latent_frames)}"
            )
        return band.clamp(0.0, 1.0).mean(dim=2)

    def _action_prior(
        self,
        action_prior_norm: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
    ) -> torch.Tensor:
        if action_prior_norm is None:
            return torch.zeros(
                (batch, self.action_horizon, self.action_dim),
                device=device,
                dtype=torch.float32,
            )
        prior = action_prior_norm.float().to(device)
        if prior.ndim == 2:
            prior = prior.unsqueeze(0)
        if prior.shape[0] == 1 and batch > 1:
            prior = prior.expand(batch, -1, -1)
        if prior.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(f"action prior shape {tuple(prior.shape)} incompatible")
        return prior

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
        precision_summary = precision.mean(dim=(1, 2, 3))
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
        delta_action = self.action_out(action_tokens).float()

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
        if self.variance_precision:
            cell_confidence = reliability[:, None] * precision[:, None]
            precision_summary = precision.mean(dim=(1, 2, 3))
        else:
            cell_confidence = reliability[:, None]
            precision_summary = torch.ones(batch, device=device)
        cell_scale = torch.sigmoid(cell_logits) * (0.25 + 0.75 * cell_confidence)
        band_logits = self.band_gate_out(
            static_condition.float().mean(dim=1)
        ).float()
        band_gates = torch.sigmoid(band_logits) * (
            0.25 + 0.75 * band_confidence * precision_summary[:, None]
        )
        parts = split_bands(delta_video, self.spectral_band_masks)
        delta_video = combine_bands(parts, band_gates) * cell_scale
        z_hat = current.expand(
            -1, -1, self.latent_frames, -1, -1
        ) + delta_video
        z_hat = z_hat.clone()
        z_hat[:, :, 0:1] = current
        action_hat = prior + delta_action
        return {
            "video_latent": z_hat,
            "action_latent": action_hat,
            "video_delta": delta_video,
            "band_gates": band_gates,
            "cell_gate": cell_scale,
            "condition_tokens": condition,
            "static_condition_tokens": static_condition,
            "memory_mask": keep,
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
        action_modes: Optional[torch.Tensor] = None,
        action_mode_weights: Optional[torch.Tensor] = None,
        candidate_features: Optional[torch.Tensor] = None,
        static_features: Optional[torch.Tensor] = None,
        behavior_features: Optional[torch.Tensor] = None,
        route_bev: Optional[torch.Tensor] = None,
        video_noise: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        """Build SimWAM initial states from the spectral clean-latent estimate."""
        batch = int(memory_latent.shape[0])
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
        if getattr(self, "use_retrieval_posterior", False):
            condition_kwargs.update(
                {
                    "action_modes": action_modes,
                    "action_mode_weights": action_mode_weights,
                    "candidate_features": candidate_features,
                    "static_features": static_features,
                    "behavior_features": behavior_features,
                }
            )
        if getattr(self, "use_route_bev", False):
            condition_kwargs["route_bev"] = route_bev
        outputs = self.predict_clean(
            memory_mask=torch.ones(batch, device=device), **condition_kwargs
        )
        video_clean = outputs["video_latent"]
        action_clean = outputs["action_latent"]
        if abs(float(cfg_scale) - 1.0) > 1e-6:
            uncond = self.predict_clean(
                memory_mask=torch.zeros(batch, device=device), **condition_kwargs
            )
            video_clean = video_clean + (float(cfg_scale) - 1.0) * (
                video_clean - uncond["video_latent"]
            )
            action_clean = action_clean + (float(cfg_scale) - 1.0) * (
                action_clean - uncond["action_latent"]
            )
        handoff = float(max(0.0, min(1.0, float(handoff_t))))
        current = self._current_latent(current_latent, batch, device)
        video_state = (1.0 - handoff) * video_clean + handoff * video_noise.float()
        video_state[:, :, 0:1] = current
        action_state = (
            (1.0 - handoff) * action_clean + handoff * action_noise.float()
        )
        return {
            "video_latent": video_state,
            "action_latent": action_state,
            "video_clean": video_clean,
            "action_clean": action_clean,
            "video_noise": video_noise,
            "action_noise": action_noise,
            "timesteps": [],
        }
