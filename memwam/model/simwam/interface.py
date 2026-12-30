"""Interface between MemWAM memory modules and the frozen SimWAM host."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn

from ..memwam import MemWAM


class SimWAMMemWAM(nn.Module):
    """Wrap a frozen SimWAM host with MemWAM memory initialization.

    The host keeps its released model and sampling code. This wrapper provides:
    * memory-conditioned initial video/action latents at a handoff time t0;
    * projected memory tokens and forward hooks for SimWAM DiT blocks;
    * null-memory baseline path where gates stay zero and t0=1 uses pure noise.
    """

    def __init__(
        self,
        memwam: MemWAM,
        host: object | None = None,
    ) -> None:
        super().__init__()
        self.memwam = memwam
        self.host = host
        self.host_attached = False
        if host is not None:
            self.attach_host(host)

    def attach_host(self, host: object) -> None:
        self.host = host
        inner = getattr(host, "_model", host)
        if not isinstance(inner, nn.Module):
            raise TypeError("SimWAM host must expose a torch.nn.Module")
        self.memwam.attach_simwam(inner)
        self.host_attached = True

    @contextmanager
    def memory_context(self, memory_output: dict[str, Any]):
        if not self.host_attached:
            yield None
            return
        with self.memwam.bind_simwam_memory(memory_output) as tokens:
            yield tokens

    def initial_latents(
        self,
        memory_output: dict[str, Any],
        prior_outputs: dict[str, torch.Tensor],
        *,
        handoff_time: float = 0.5,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Build SimWAM-compatible video/action latent states at handoff."""
        sample_video_mu = prior_outputs["video_mu"]
        sample_action_mu = prior_outputs["action_mu"]
        video_std = torch.exp(0.5 * prior_outputs["video_logvar"])
        action_std = torch.exp(0.5 * prior_outputs["action_logvar"])
        if deterministic:
            video_clean = sample_video_mu
            action_clean = sample_action_mu
        else:
            video_clean = sample_video_mu + video_std * torch.randn_like(
                sample_video_mu
            )
            action_clean = sample_action_mu + action_std * torch.randn_like(
                sample_action_mu
            )
        video_latent = self.memwam.latent_prior.unpatchify(video_clean)
        action_latent = action_clean
        t0 = float(handoff_time)
        if 0.0 < t0 < 1.0:
            noise_video = (
                torch.zeros_like(video_latent)
                if deterministic
                else torch.randn_like(video_latent)
            )
            noise_action = (
                torch.zeros_like(action_latent)
                if deterministic
                else torch.randn_like(action_latent)
            )
            init_video = (1.0 - t0) * video_latent + t0 * noise_video
            init_action = (1.0 - t0) * action_latent + t0 * noise_action
        elif t0 >= 1.0:
            init_video = (
                torch.zeros_like(video_latent)
                if deterministic
                else torch.randn_like(video_latent)
            )
            init_action = (
                torch.zeros_like(action_latent)
                if deterministic
                else torch.randn_like(action_latent)
            )
        else:
            init_video = video_latent
            init_action = action_latent
        projected = self.memwam.project_memory_for_simwam(memory_output)
        return {
            "video_latent_t0": init_video,
            "action_t0": init_action,
            "video_prior_latent": video_latent,
            "action_prior": action_latent,
            "video_memory_tokens": projected["video"],
            "action_memory_tokens": projected["action"],
            "memory_mask": projected["mask"],
            "handoff_time": torch.tensor(t0),
        }
