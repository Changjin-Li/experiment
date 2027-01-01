"""Unit tests for episodic memory encoders and non-parametric bank."""

from __future__ import annotations

import numpy as np
import torch

from memwam.data.episodic_memory import EpisodicMemoryBank
from memwam.model.memory.episodic_memory import (
    EpisodeEncoder,
    FutureRegisterEncoder,
    episodic_retrieval_loss,
    future_register_reconstruction_loss,
)


def _scene_inputs(batch: int = 2):
    generator = torch.Generator().manual_seed(0)
    return {
        "route_bev": torch.randn(
            batch, 8, 32, 32, generator=generator
        ),
        "agent_features": torch.randn(
            batch, 8, 11, generator=generator
        ),
        "agent_mask": torch.ones(batch, 8, dtype=torch.bool),
        "proprio": torch.randn(batch, 8, generator=generator),
        "context": torch.randn(batch, 9, generator=generator),
        "visual_features": torch.randn(
            batch, 12, generator=generator
        ),
    }


def test_future_register_encoder_reconstruction() -> None:
    torch.manual_seed(0)
    encoder = FutureRegisterEncoder(
        d_model=32,
        heads=4,
        blocks=1,
        register_tokens=4,
        latent_channels=4,
        latent_frames=2,
        latent_height=8,
        latent_width=14,
        patch_h=4,
        patch_w=7,
        agent_steps=4,
        agent_slots=2,
        agent_feat=6,
    )
    latent = torch.randn(2, 4, 2, 8, 14)
    agents = torch.randn(2, 4, 2, 6)
    mask = torch.ones(2, 4, 2, dtype=torch.bool)
    out = encoder(
        future_latent=latent,
        future_agents=agents,
        future_mask=mask,
    )
    assert out["registers"].shape == (2, 4, 32)
    assert out["recon_latent"].shape == (2, 4, 2, 8, 14)
    assert out["recon_agents"].shape == (2, 4, 2, 6)
    losses = future_register_reconstruction_loss(
        out, latent, agents, mask
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert encoder.register_queries.grad is not None
    embedding = encoder.target_embedding(out["registers"].detach())
    assert embedding.shape == (2, 32)
    assert torch.allclose(
        embedding.norm(dim=-1), torch.ones(2), atol=1e-4
    )


def test_episode_encoder_and_retrieval_loss() -> None:
    torch.manual_seed(0)
    encoder = EpisodeEncoder(
        d_model=32,
        heads=4,
        key_dim=16,
        blocks=1,
        visual_dim=12,
        register_tokens=4,
        action_horizon=8,
        action_dim=3,
    )
    out = encoder(**_scene_inputs())
    assert out["tokens"].shape == (2, 27, 32)
    assert out["token_mask"].shape == (2, 27)
    assert out["pooled"].shape == (2, 32)
    assert out["keys"].shape == (2, 16)
    aux = encoder.auxiliary_outputs(out)
    assert aux["action"].shape == (2, 8, 3)
    assert aux["registers"].shape == (2, 4, 32)
    target = torch.randn(2, 16)
    loss, accuracy = episodic_retrieval_loss(out["keys"], target)
    assert torch.isfinite(loss)
    assert 0.0 <= float(accuracy) <= 1.0
    loss.backward()
    assert encoder.key_head[1].weight.grad is not None


def test_episodic_memory_bank_retrieval_and_gather(tmp_path) -> None:
    count = 10
    keys = np.random.RandomState(0).randn(count, 8).astype(np.float32)
    registers = keys.reshape(count, 2, 4).astype(np.float16)
    agents = np.zeros((count, 4, 2, 6), dtype=np.float16)
    future_mask = np.ones((count, 4, 2), dtype=np.bool_)
    actions = np.zeros((count, 8, 3), dtype=np.float32)
    logs = np.asarray(
        ["log_a" if index < 5 else "log_b" for index in range(count)],
        dtype=object,
    )
    tokens = np.asarray([f"t{index}" for index in range(count)], dtype=object)
    path = tmp_path / "bank.npz"
    np.savez(
        path,
        tokens=tokens,
        logs=logs,
        keys=keys,
        registers=registers,
        agents=agents,
        future_mask=future_mask,
        actions=actions,
    )
    bank = EpisodicMemoryBank(
        str(path), torch.device("cpu"), scene_key_dim=8
    )
    query = torch.randn(2, 8)
    indices = bank.retrieve(
        query,
        mode="on",
        top_m=2,
        query_logs=["log_a", "log_b"],
    )
    assert indices.shape == (2, 2)
    assert all(int(index) >= 5 for index in indices[0])
    assert all(int(index) < 5 for index in indices[1])
    shuffled = bank.retrieve(query, mode="shuffled", top_m=2)
    assert shuffled.shape == (2, 2)
    fallback = bank.retrieve(query, mode="fallback", top_m=2)
    assert fallback is None
    gathered = bank.gather(indices)
    assert gathered["registers"].shape == (2, 2, 2, 4)
    assert gathered["agents"].shape == (2, 2, 4, 2, 6)
    assert gathered["future_mask"].shape == (2, 2, 4, 2)
    assert gathered["actions"].shape == (2, 2, 8, 3)
    assert gathered["keys"].shape == (2, 2, 8)
