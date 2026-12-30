"""Top-level MemWAM architecture and SimWAM bridge integration."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn

from memwam.model.checkpoint import load_state_dict_compatible
from memwam.model.generation.critic import WorldPDMCritic
from memwam.model.generation.latent_prior import (
    MemoryConditionedLatentFlow,
    MemoryConditionedLatentPrior,
)
from memwam.model.generation.planner import MultimodalPlannerHead
from memwam.model.memory.banks import (
    EpisodicMemoryBank,
    MemoryKeyEncoder,
    MemoryValueEncoder,
    PrototypeMemory,
    StaticMemoryEncoder,
    StaticMetaEncoder,
)
from memwam.model.memory.reader import (
    MemoryFusionTransformer,
    MemoryReader,
)
from memwam.model.scene.encoder import SceneEncoder
from memwam.model.simwam.adapters import SimWAMMemoryBridge


DEFAULT_CONFIG: dict[str, Any] = {
    "d_model": 256,
    "heads": 4,
    "scene_layers": 2,
    "fusion_layers": 2,
    "prior_layers": 2,
    "flow_layers": 2,
    "dropout": 0.1,
    "latent_channels": 48,
    "latent_frames": 3,
    "latent_height": 24,
    "latent_width": 42,
    "patch_t": 1,
    "patch_h": 4,
    "patch_w": 7,
    "action_horizon": 8,
    "action_dim": 3,
    "context_dim": 9,
    "proprio_dim": 8,
    "agent_dim": 11,
    "route_in_channels": 8,
    "route_patch_size": 8,
    "visual_dim": 0,
    "prototype_count": 32,
    "prototype_slots": 8,
    "memory_top_k": 8,
    "static_meta_tokens": 4,
    "num_memory_tokens": 8,
    "planner_modes": 4,
    "critic_hidden_dim": 256,
    "simwam_video_dim": 3072,
    "simwam_action_dim": 1024,
    "simwam_heads": 24,
}


class MemWAM(nn.Module):
    """Memory-Initialized World-Action Model wrapping a frozen SimWAM host."""

    def __init__(self, **config: Any) -> None:
        super().__init__()
        merged = dict(DEFAULT_CONFIG)
        merged.update(config)
        self.config = merged
        self.d_model = int(merged["d_model"])
        self.visual_dim = int(merged.get("visual_dim") or 0)
        self.scene_encoder = SceneEncoder(
            d_model=self.d_model,
            heads=int(merged["heads"]),
            layers=int(merged["scene_layers"]),
            dropout=float(merged["dropout"]),
            route_in_channels=int(merged["route_in_channels"]),
            route_patch_size=int(merged["route_patch_size"]),
            agent_dim=int(merged["agent_dim"]),
            proprio_dim=int(merged["proprio_dim"]),
            context_dim=int(merged["context_dim"]),
            visual_dim=self.visual_dim if self.visual_dim > 0 else None,
        )
        self.static_encoder = StaticMemoryEncoder(
            self.d_model,
            latent_channels=int(merged["latent_channels"]),
            patch_t=int(merged["patch_t"]),
            patch_h=int(merged["patch_h"]),
            patch_w=int(merged["patch_w"]),
            latent_frames=int(merged["latent_frames"]),
            latent_height=int(merged["latent_height"]),
            latent_width=int(merged["latent_width"]),
        )
        self.static_meta_encoder = StaticMetaEncoder(
            d_model=self.d_model,
            heads=int(merged["heads"]),
            num_tokens=int(merged.get("static_meta_tokens", 4)),
            latent_frames=int(merged["latent_frames"]),
            latent_height=int(merged["latent_height"]),
            latent_width=int(merged["latent_width"]),
            patch_t=int(merged["patch_t"]),
            patch_h=int(merged["patch_h"]),
            patch_w=int(merged["patch_w"]),
            dropout=float(merged["dropout"]),
        )
        self.memory_key_encoder = MemoryKeyEncoder(
            self.d_model, self.d_model
        )
        self.memory_value_encoder = MemoryValueEncoder(
            self.d_model,
            latent_channels=int(merged["latent_channels"]),
            patch_t=int(merged["patch_t"]),
            patch_h=int(merged["patch_h"]),
            patch_w=int(merged["patch_w"]),
        )
        self.prototype_memory = PrototypeMemory(
            self.d_model,
            count=int(merged["prototype_count"]),
            heads=int(merged["heads"]),
            dropout=float(merged["dropout"]),
            slots=int(merged.get("prototype_slots", 8)),
        )
        self.memory_reader = MemoryReader(
            self.d_model,
            key_dim=self.d_model,
            top_k=int(merged.get("memory_top_k", 8)),
            heads=int(merged["heads"]),
            dropout=float(merged["dropout"]),
        )
        self.memory_fusion = MemoryFusionTransformer(
            self.d_model,
            heads=int(merged["heads"]),
            layers=int(merged["fusion_layers"]),
            num_memory_tokens=int(merged["num_memory_tokens"]),
            dropout=float(merged["dropout"]),
        )
        self.latent_prior = MemoryConditionedLatentPrior(
            d_model=self.d_model,
            heads=int(merged["heads"]),
            layers=int(merged["prior_layers"]),
            dropout=float(merged["dropout"]),
            latent_channels=int(merged["latent_channels"]),
            latent_frames=int(merged["latent_frames"]),
            latent_height=int(merged["latent_height"]),
            latent_width=int(merged["latent_width"]),
            patch_t=int(merged["patch_t"]),
            patch_h=int(merged["patch_h"]),
            patch_w=int(merged["patch_w"]),
            action_horizon=int(merged["action_horizon"]),
            action_dim=int(merged["action_dim"]),
        )
        self.latent_flow = MemoryConditionedLatentFlow(
            d_model=self.d_model,
            heads=int(merged["heads"]),
            layers=int(merged["flow_layers"]),
            dropout=float(merged["dropout"]),
            latent_channels=int(merged["latent_channels"]),
            latent_frames=int(merged["latent_frames"]),
            latent_height=int(merged["latent_height"]),
            latent_width=int(merged["latent_width"]),
            patch_t=int(merged["patch_t"]),
            patch_h=int(merged["patch_h"]),
            patch_w=int(merged["patch_w"]),
            action_horizon=int(merged["action_horizon"]),
            action_dim=int(merged["action_dim"]),
        )
        self.planner = MultimodalPlannerHead(
            d_model=self.d_model,
            heads=int(merged["heads"]),
            layers=int(merged["prior_layers"]),
            modes=int(merged["planner_modes"]),
            action_horizon=int(merged["action_horizon"]),
            action_dim=int(merged["action_dim"]),
            dropout=float(merged["dropout"]),
        )
        self.critic = WorldPDMCritic(
            d_model=self.d_model,
            hidden_dim=int(merged["critic_hidden_dim"]),
            action_horizon=int(merged["action_horizon"]),
            action_dim=int(merged["action_dim"]),
            dropout=float(merged["dropout"]),
        )
        self.memory_bank = EpisodicMemoryBank(
            key_dim=self.d_model, value_dim=self.d_model
        )
        video_dim = int(
            merged.get("simwam_video_dim", 3072)
        )
        action_dim = int(
            merged.get("simwam_action_dim", 1024)
        )
        self.memory_to_video = nn.Linear(self.d_model, video_dim)
        self.memory_to_action = nn.Linear(self.d_model, action_dim)
        self.memory_bridge = SimWAMMemoryBridge(
            video_d_model=video_dim,
            action_d_model=action_dim,
            heads=int(merged.get("simwam_heads", 24)),
            dropout=float(merged["dropout"]),
        )
        self.simwam_attached_modules: list[str] = []

    def set_memory_bank(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        tokens: torch.Tensor | None = None,
    ) -> None:
        self.memory_bank.update(keys, values, tokens)

    def encode_scene(self, batch: dict) -> dict[str, torch.Tensor]:
        return self.scene_encoder(
            route_bev=batch.get("route_bev"),
            agent_features=batch.get("agent_features"),
            agent_mask=batch.get("agent_mask"),
            proprio=batch.get("proprio"),
            context=batch.get("context"),
            visual_features=batch.get("visual_features"),
        )

    def encode_memory(
        self,
        scene_output: dict[str, torch.Tensor],
        memory_latent: torch.Tensor,
        bank_keys: torch.Tensor | None = None,
        bank_values: torch.Tensor | None = None,
        bank_mask: torch.Tensor | None = None,
        memory_reliability: torch.Tensor | None = None,
        memory_variance: torch.Tensor | None = None,
        memory_band_precision: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        static_tokens = self.static_encoder(memory_latent)
        static_meta_tokens = None
        if (
            memory_reliability is not None
            and memory_variance is not None
            and memory_band_precision is not None
        ):
            static_meta_tokens = self.static_meta_encoder(
                memory_reliability,
                memory_variance,
                memory_band_precision,
            )
        prototypes = self.prototype_memory(
            scene_output["tokens"], scene_output["token_mask"]
        )
        if bank_keys is None and len(self.memory_bank) > 0:
            bank_keys = self.memory_bank.keys
            bank_values = self.memory_bank.values
        query_keys = self.memory_key_encoder(scene_output["pooled"])
        episodic = self.memory_reader(
            query_keys,
            bank_keys,
            bank_values,
            bank_mask=bank_mask,
        )
        episodic_tokens = None
        episodic_mask = None
        if episodic["weights"] is not None:
            episodic_tokens = episodic["tokens"]
            episodic_mask = episodic["slot_mask"]
        source_tokens = dict(scene_output.get("source_tokens", {}))
        if static_meta_tokens is not None:
            source_tokens["static_meta"] = static_meta_tokens
        fused = self.memory_fusion(
            scene_output["tokens"],
            scene_output["token_mask"],
            episodic_tokens=episodic_tokens,
            episodic_mask=episodic_mask,
            prototype_tokens=prototypes["tokens"],
            static_tokens=static_tokens,
            source_tokens=source_tokens,
        )
        condition_tokens = torch.cat(
            [
                fused["scene_tokens"],
                fused["memory_tokens"],
                static_tokens,
            ],
            dim=1,
        )
        condition_mask = torch.cat(
            [
                scene_output["token_mask"].bool(),
                torch.ones(
                    fused["memory_tokens"].shape[:2],
                    device=scene_output["tokens"].device,
                    dtype=torch.bool,
                ),
                torch.ones(
                    static_tokens.shape[:2],
                    device=scene_output["tokens"].device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )
        return {
            "memory_tokens": fused["memory_tokens"],
            "scene_tokens": fused["scene_tokens"],
            "static_tokens": static_tokens,
            "condition_tokens": condition_tokens,
            "condition_mask": condition_mask,
            "episodic_tokens": episodic["tokens"],
            "episodic_weights": episodic["weights"],
            "episodic_similarities": episodic["similarities"],
            "episodic_slot_mask": episodic["slot_mask"],
            "episodic_active": episodic["active"],
            "prototype_weights": prototypes["weights"],
            "prototype_balance_loss": prototypes["balance_loss"],
            "static_meta_tokens": static_meta_tokens,
            "source_gates": fused.get("source_gates"),
        }

    def encode_scene_memory(
        self,
        batch: dict,
        bank_keys: torch.Tensor | None = None,
        bank_values: torch.Tensor | None = None,
        bank_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        scene_output = self.encode_scene(batch)
        memory_output = self.encode_memory(
            scene_output,
            batch["memory_latent"],
            bank_keys=bank_keys,
            bank_values=bank_values,
            bank_mask=bank_mask,
            memory_reliability=batch.get("memory_reliability"),
            memory_variance=batch.get("memory_variance"),
            memory_band_precision=batch.get("memory_band_precision"),
        )
        return scene_output, memory_output

    def predict_prior(
        self, memory_output: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        return self.latent_prior(
            memory_output["condition_tokens"],
            memory_output["condition_mask"],
        )

    def predict_flow(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        memory_output: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return self.latent_flow(
            video_tokens=video_tokens,
            action_tokens=action_tokens,
            timesteps=timesteps,
            condition_tokens=memory_output["condition_tokens"],
            condition_mask=memory_output["condition_mask"],
        )

    def predict_planner(
        self,
        scene_output: dict[str, torch.Tensor],
        memory_output: dict[str, Any],
        video_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.planner(
            memory_output["scene_tokens"],
            scene_output["token_mask"],
            memory_tokens=memory_output["memory_tokens"],
            video_tokens=video_tokens,
        )

    def predict_critic(
        self,
        scene_output: dict[str, torch.Tensor],
        memory_output: dict[str, Any],
        action_trajectory: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return self.critic(
            memory_output["scene_tokens"],
            scene_output["token_mask"],
            memory_output["memory_tokens"],
            memory_output["static_tokens"],
            action_trajectory,
        )

    def project_memory_for_simwam(
        self, memory_output: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        tokens = memory_output["memory_tokens"]
        mask = torch.ones(
            tokens.shape[:2],
            device=tokens.device,
            dtype=torch.bool,
        )
        return {
            "video": self.memory_to_video(tokens),
            "action": self.memory_to_action(tokens),
            "mask": mask,
        }

    @contextmanager
    def bind_simwam_memory(self, memory_output: dict[str, Any]):
        projected = self.project_memory_for_simwam(memory_output)
        with self.memory_bridge.with_memory(
            projected["video"],
            projected["mask"],
            action_memory_tokens=projected["action"],
        ):
            yield projected

    def attach_simwam(self, host_model: nn.Module) -> None:
        self.memory_bridge.attach_simwam(host_model)

    def sample_latents(
        self,
        memory_output: dict[str, Any],
        prior_outputs: dict[str, torch.Tensor],
        *,
        handoff_time: float = 0.5,
        steps: int = 4,
        deterministic: bool = False,
        video_noise: torch.Tensor | None = None,
        action_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prior_sample = self.latent_prior.sample(
            prior_outputs,
            noise_video=torch.zeros_like(prior_outputs["video_mu"])
            if deterministic
            else video_noise,
            noise_action=torch.zeros_like(prior_outputs["action_mu"])
            if deterministic
            else action_noise,
        )
        video_tokens = prior_sample["video_sample"]
        action_tokens = prior_sample["action_sample"]
        t0 = float(handoff_time)
        batch = video_tokens.shape[0]
        device = video_tokens.device
        if 0.0 < t0 < 1.0:
            start_noise_v = (
                torch.zeros_like(video_tokens)
                if deterministic
                else torch.randn_like(video_tokens)
            )
            start_noise_a = (
                torch.zeros_like(action_tokens)
                if deterministic
                else torch.randn_like(action_tokens)
            )
            video_tokens = (1.0 - t0) * video_tokens + t0 * start_noise_v
            action_tokens = (1.0 - t0) * action_tokens + t0 * start_noise_a
        if steps > 0 and t0 > 0.0:
            schedule = torch.linspace(t0, 0.0, int(steps) + 1, device=device)
            for index in range(int(steps)):
                current = schedule[index].expand(batch)
                target_time = schedule[index + 1]
                velocity = self.predict_flow(
                    video_tokens,
                    action_tokens,
                    current,
                    memory_output,
                )
                delta = float(target_time - schedule[index])
                video_tokens = (
                    video_tokens
                    + delta * velocity["video_velocity"]
                )
                action_tokens = (
                    action_tokens
                    + delta * velocity["action_velocity"]
                )
        return {
            "video_tokens": video_tokens,
            "video_latent": self.latent_prior.unpatchify(video_tokens),
            "action_trajectory": action_tokens,
            "prior_outputs": prior_outputs,
        }

    def trainable_parameters(self, stage: str = "world"):
        if stage == "critic":
            modules = [self.critic]
        elif stage == "memory":
            modules = [
                self.scene_encoder,
                self.memory_key_encoder,
                self.memory_value_encoder,
            ]
        elif stage == "adapter":
            modules = [
                self.memory_to_video,
                self.memory_to_action,
                self.memory_bridge,
            ]
        elif stage == "all":
            return list(self.parameters())
        else:
            modules = [
                self.scene_encoder,
                self.static_encoder,
                self.static_meta_encoder,
                self.prototype_memory,
                self.memory_reader,
                self.memory_fusion,
                self.latent_prior,
                self.latent_flow,
                self.planner,
            ]
        return [p for module in modules for p in module.parameters()]

    def set_trainable(self, stage: str = "world") -> None:
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for parameter in self.trainable_parameters(stage):
            parameter.requires_grad_(True)

    def config_dict(self) -> dict[str, Any]:
        return dict(self.config)

    def save(self, path: str, extra: dict | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "model_config": self.config_dict(),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(
        cls, path: str, map_location: str | torch.device = "cpu"
    ) -> "MemWAM":
        payload = torch.load(
            path, map_location=map_location, weights_only=False
        )
        model = cls(**payload["model_config"])
        load_state_dict_compatible(model, payload["state_dict"])
        return model
