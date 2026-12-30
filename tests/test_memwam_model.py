"""Tests for the end-to-end MemWAM architecture."""

from __future__ import annotations

import torch
import torch.nn as nn

from memwam.model import MemWAM
from memwam.model.checkpoint import load_state_dict_compatible
from memwam.model.generation.latent_prior import (
    patchify_video_latent,
    unpatchify_video_latent,
)
from memwam.model.objectives import (
    flow_matching_loss,
    gaussian_prior_loss,
    memory_alignment_loss,
    planner_imitation_loss,
)
from memwam.model.simwam import LoRALinear, SimWAMMemWAM, SimWAMMemoryBridge


def make_model() -> MemWAM:
    return MemWAM(
        d_model=32,
        heads=2,
        scene_layers=1,
        fusion_layers=1,
        prior_layers=1,
        flow_layers=1,
        dropout=0.0,
        latent_channels=8,
        latent_frames=1,
        latent_height=8,
        latent_width=14,
        patch_t=1,
        patch_h=4,
        patch_w=7,
        action_horizon=4,
        action_dim=3,
        context_dim=9,
        proprio_dim=8,
        agent_dim=11,
        route_in_channels=8,
        route_patch_size=8,
        visual_dim=16,
        prototype_count=4,
        num_memory_tokens=2,
        planner_modes=3,
        critic_hidden_dim=32,
        simwam_video_dim=32,
        simwam_action_dim=32,
        simwam_heads=2,
    )


def make_batch() -> dict[str, torch.Tensor]:
    batch = 2
    return {
        "route_bev": torch.randn(batch, 8, 32, 32),
        "agent_features": torch.randn(batch, 8, 11),
        "agent_mask": torch.ones(batch, 8, dtype=torch.bool),
        "proprio": torch.randn(batch, 8),
        "context": torch.randn(batch, 9),
        "visual_features": torch.randn(batch, 16),
        "memory_latent": torch.randn(batch, 8, 1, 8, 14),
        "memory_reliability": torch.randn(batch, 1, 8, 14),
        "memory_variance": torch.randn(batch, 1, 8, 14),
        "memory_band_precision": torch.randn(batch, 4, 3),
        "video_target": torch.randn(batch, 8, 1,8, 14),
        "action_target": torch.randn(batch, 4, 3),
    }


def test_patchify_roundtrip() -> None:
    latent = torch.randn(2, 8, 1, 8, 14)
    tokens = patchify_video_latent(latent, 1, 4, 7)
    restored = unpatchify_video_latent(tokens, 8, 1, 8, 14, 1, 4, 7)
    assert torch.allclose(latent, restored)
    assert tokens.shape == (2, 4, 8 * 1 * 4 * 7)


def test_memwam_forward_and_losses() -> None:
    model = make_model()
    batch = make_batch()
    bank_keys = torch.randn(5, 32)
    bank_values = torch.randn(5, 32)
    scene, memory = model.encode_scene_memory(
        batch, bank_keys=bank_keys, bank_values=bank_values
    )
    assert scene["tokens"].shape[0] == 2
    assert memory["memory_tokens"].shape == (2, 2, 32)
    assert memory["episodic_weights"].shape == (2, 5)
    assert memory["episodic_tokens"].shape == (2, 5, 32)
    assert memory["episodic_slot_mask"].shape == (2, 5)
    assert memory["episodic_similarities"].shape == (2, 5)
    assert memory["prototype_weights"].shape == (2, 8, 4)
    assert memory["static_meta_tokens"].shape == (2, 4, 32)
    assert memory["source_gates"].shape == (3,)
    assert memory["condition_tokens"].shape[1] > 4
    prior = model.predict_prior(memory)
    assert prior["video_mu"].shape == (2, 4, 8 * 1 * 4 * 7)
    assert prior["action_mu"].shape == (2, 4, 3)
    prior_losses = gaussian_prior_loss(
        prior,
        batch["video_target"],
        batch["action_target"],
        patch_t=1,
        patch_h=4,
        patch_w=7,
    )
    assert torch.isfinite(prior_losses["prior_loss"])
    video_clean = patchify_video_latent(batch["video_target"], 1, 4, 7)
    timesteps = torch.rand(2)
    noise_video = torch.randn_like(video_clean)
    noise_action = torch.randn_like(batch["action_target"])
    t_view = timesteps[:, None, None]
    noisy_video = (1 - t_view) * video_clean + t_view * noise_video
    noisy_action = (
        (1 - t_view) * batch["action_target"] + t_view * noise_action
    )
    flow_outputs = model.predict_flow(
        noisy_video, noisy_action, timesteps, memory
    )
    flow_losses = flow_matching_loss(
        flow_outputs,
        batch["video_target"],
        batch["action_target"],
        patch_t=1,
        patch_h=4,
        patch_w=7,
        timesteps=timesteps,
        noise_video=noise_video,
        noise_action=noise_action,
    )
    assert torch.isfinite(flow_losses["flow_loss"])
    planner = model.predict_planner(
        scene, memory, video_tokens=memory["static_tokens"]
    )
    planner_losses = planner_imitation_loss(
        planner, batch["action_target"]
    )
    assert torch.isfinite(planner_losses["planner_loss"])
    keys = model.memory_key_encoder(scene["pooled"])
    values = model.memory_value_encoder(
        batch["video_target"], batch["action_target"]
    )
    assert keys.shape == values.shape == (2, 32)
    assert torch.isfinite(memory_alignment_loss(keys, values))
    assert torch.isfinite(
        memory_alignment_loss(
            keys, values, mask=torch.eye(2, dtype=torch.bool)
        )
    )
    sampled = model.sample_latents(
        memory, prior, handoff_time=0.5, steps=2, deterministic=True
    )
    assert sampled["video_latent"].shape == batch["video_target"].shape
    assert sampled["action_trajectory"].shape == batch["action_target"].shape
    critic = model.predict_critic(
        scene, memory, batch["action_target"]
    )
    assert critic["pdms"].shape == (2,)
    loss = (
        prior_losses["prior_loss"]
        + flow_losses["flow_loss"]
        + planner_losses["planner_loss"]
    )
    loss.backward()
    assert any(
        parameter.grad is not None
        for parameter in model.scene_encoder.parameters()
    )


def test_world_stage_freezes_memory_encoders() -> None:
    model = make_model()
    world_params = {id(p) for p in model.trainable_parameters("world")}
    assert not any(
        id(p) in world_params
        for p in model.memory_key_encoder.parameters()
    )
    assert not any(
        id(p) in world_params
        for p in model.memory_value_encoder.parameters()
    )
    assert any(
        id(p) in world_params
        for p in model.static_meta_encoder.parameters()
    )


def test_memory_bridge_and_lora() -> None:
    class FakeBlock(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.proj = nn.Linear(d_model, d_model)

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return self.proj(hidden)

    bridge = SimWAMMemoryBridge(
        video_d_model=16,
        action_d_model=16,
        heads=2,
        dropout=0.0,
    )
    block = FakeBlock(16)
    bridge.attach_blocks([block], "video")
    hidden = torch.randn(2, 5, 16)
    memory = torch.randn(2, 3, 16)
    plain = block(hidden)
    with bridge.with_memory(memory):
        gated_zero = block(hidden)
        assert torch.allclose(plain, gated_zero)
        with torch.no_grad():
            bridge.video_adapter.gate.fill_(0.5)
        gated = block(hidden)
        assert not torch.allclose(plain, gated)
    bridge.detach()
    linear = nn.Linear(16, 16)
    lora = LoRALinear(linear, rank=4)
    inputs = torch.randn(2, 16)
    assert torch.allclose(linear(inputs), lora(inputs))
    lora.up.weight.data.normal_()
    assert not torch.allclose(linear(inputs), lora(inputs))


def test_bridge_patches_mot_post_block() -> None:
    class FakeBlock(nn.Module):
        pass

    class FakeExpert(nn.Module):
        def __init__(self, block: nn.Module) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([block])

    class FakeMot(nn.Module):
        def _apply_expert_post_block(
            self,
            block,
            residual_x,
            mixed_attn_out,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            context_payload,
        ):
            return residual_x

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.video_expert = FakeExpert(FakeBlock())
            self.action_expert = FakeExpert(FakeBlock())
            self.mot = FakeMot()

    model = FakeModel()
    bridge = SimWAMMemoryBridge(
        video_d_model=16,
        action_d_model=16,
        heads=2,
        dropout=0.0,
    )
    bridge.attach_simwam(model)
    assert bridge._patched_mot is not None
    assert len(bridge._modality_by_id) == 2
    hidden = torch.randn(2, 4, 16)
    memory = torch.randn(2, 3, 16)
    kwargs = {
        "mixed_attn_out": None,
        "gate_msa": None,
        "shift_mlp": None,
        "scale_mlp": None,
        "gate_mlp": None,
        "context_payload": None,
    }
    with bridge.with_memory(memory):
        plain = model.mot._apply_expert_post_block(
            block=model.video_expert.blocks[0],
            residual_x=hidden,
            **kwargs,
        )
        assert torch.allclose(plain, hidden)
        with torch.no_grad():
            bridge.video_adapter.gate.fill_(0.5)
        gated = model.mot._apply_expert_post_block(
            block=model.video_expert.blocks[0],
            residual_x=hidden,
            **kwargs,
        )
        assert not torch.allclose(gated, hidden)
    bridge.detach()
    assert bridge._patched_mot is None


def test_load_state_dict_compatible() -> None:
    module = nn.Module()
    module.current = nn.Linear(2, 2)
    state = {
        "current.weight": torch.zeros(2, 2),
        "current.bias": torch.zeros(2),
        "current.legacy": torch.zeros(5, 5),
        "removed.weight": torch.zeros(3, 3),
    }
    report = load_state_dict_compatible(module, state)
    assert "removed.weight" in report["unexpected_keys"]
    assert "current.legacy" in report["unexpected_keys"]


def test_simwam_memwam_interface() -> None:
    class FakeBlock(nn.Module):
        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden

    class FakeMot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.video_dit = nn.Module()
            self.video_dit.blocks = nn.ModuleList([FakeBlock()])
            self.action_dit = nn.Module()
            self.action_dit.blocks = nn.ModuleList([FakeBlock()])

    class FakeHost:
        def __init__(self) -> None:
            self._model = nn.Module()
            self._model.mot = FakeMot()

    model = make_model()
    wrapper = SimWAMMemWAM(model, FakeHost())
    assert wrapper.host_attached
    batch = make_batch()
    scene, memory = model.encode_scene_memory(batch)
    projected = model.project_memory_for_simwam(memory)
    assert projected["video"].shape == (2, 2, 32)
    assert projected["action"].shape == (2, 2, 32)
    assert projected["mask"].shape == (2, 2)
    prior = model.predict_prior(memory)
    init = wrapper.initial_latents(
        memory, prior, handoff_time=0.0, deterministic=True
    )
    assert init["video_latent_t0"].shape == batch["video_target"].shape
    assert init["action_t0"].shape == batch["action_target"].shape
    with wrapper.memory_context(memory):
        hidden = torch.randn(2, 4, 32)
        out = wrapper.host._model.mot.video_dit.blocks[0](hidden)
        assert torch.allclose(out, hidden)
