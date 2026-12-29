"""Unit tests for maneuver-aligned memory and MAM-Flow generator."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from memwam.memflow.action.mam_flow import (
    MAMFlowGenerator,
    mam_flow_loss,
    sample_mam_flow,
)
from memwam.memflow.action.memory_dataset import (
    build_retrieval_prior,
    scene_numeric_arrays,
)
from memwam.memflow.action.scene_memory import (
    SceneTrajectoryAligner,
    retrieve_topk,
    scene_trajectory_alignment_loss,
)


def test_aligner_forward_and_alignment_loss():
    model = SceneTrajectoryAligner(
        maneuver_num_dim=16,
        interaction_num_dim=12,
        route_in_channels=8,
        route_dim=16,
        maneuver_dim=32,
        interaction_dim=16,
        trajectory_dim=24,
        hidden_dim=64,
        prototype_count=8,
    )
    maneuver = torch.randn(6, 16)
    interaction = torch.randn(6, 12)
    route = torch.randn(6, 8, 32, 32)
    target = torch.randn(6, 24)
    labels = torch.tensor([0, 1, 2, 3, 0, 1])
    outputs = model(maneuver, interaction, route, target)
    assert outputs["maneuver"].shape == (6, 32)
    assert outputs["trajectory_embedding"].shape == (6, 32)
    loss, metrics = scene_trajectory_alignment_loss(
        outputs, target, labels
    )
    assert torch.isfinite(loss)
    assert set(metrics) == {
        "loss",
        "align_loss",
        "prototype_loss",
        "reconstruction_loss",
        "uniformity_loss",
    }


def test_retrieve_topk_masks_same_log():
    query = {
        "maneuver": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "route": np.ones((2, 2), dtype=np.float32),
        "interaction": np.ones((2, 2), dtype=np.float32),
    }
    bank = {
        "maneuver": np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32
        ),
        "route": np.ones((3, 2), dtype=np.float32),
        "interaction": np.ones((3, 2), dtype=np.float32),
    }
    result = retrieve_topk(
        query,
        bank,
        weights=(1.0, 0.0, 0.0),
        top_k=2,
        temperature=0.1,
        query_logs=["a", "b"],
        bank_logs=["a", "b", "c"],
        chunk_size=8,
        device="cpu",
    )
    assert result["indices"][0, 0] == 2
    assert result["indices"][1, 0] == 0
    assert result["valid"].all()
    assert np.allclose(result["weights"].sum(axis=1), 1.0)


def test_build_retrieval_prior_shapes():
    retrieval = {
        "indices": np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        "scores": np.asarray([[0.9, 0.8], [0.7, 0.6]], dtype=np.float32),
        "weights": np.asarray([[0.6, 0.4], [0.5, 0.5]], dtype=np.float32),
        "valid": np.ones((2, 2), dtype=bool),
    }
    bank_residual = np.zeros((2, 8, 3), dtype=np.float32)
    bank_residual[0, :, 0] = 1.0
    bank_residual[1, :, 1] = 0.5
    anchor = np.zeros((2, 8, 3), dtype=np.float32)
    base = np.zeros((2, 8, 3), dtype=np.float32)
    prior = build_retrieval_prior(
        retrieval, bank_residual, anchor, base
    )
    assert prior["prior_norm"].shape == (2, 8, 3)
    assert prior["memory_tokens"].shape == (2, 2, 26)
    assert prior["retrieval_stats"].shape == (2, 4)
    assert np.isfinite(prior["prior_resid"]).all()


def test_generator_forward_loss_and_sampling():
    model = MAMFlowGenerator(
        context_dim=48,
        memory_dim=26,
        trajectory_dim=24,
        d_model=32,
        heads=4,
        layers=2,
        time_dim=16,
    )
    context = torch.randn(4, 48)
    memory = torch.randn(4, 3, 26)
    prior = torch.randn(4, 24)
    target = torch.randn(4, 24)
    noise = torch.randn(4, 24)
    timesteps = torch.rand(4)
    state = (1.0 - timesteps[:, None]) * target + timesteps[:, None] * noise
    outputs = model(state, timesteps, context, memory, prior)
    assert outputs["velocity"].shape == (4, 24)
    assert outputs["x0"].shape == (4, 24)
    loss, metrics = mam_flow_loss(outputs, target, noise)
    assert torch.isfinite(loss)
    assert "velocity_loss" in metrics
    sampled = sample_mam_flow(
        model,
        context,
        memory,
        prior,
        steps=2,
        init_t0=0.25,
        noise=noise,
    )
    assert sampled["residual_flow"].shape == (4, 24)
    assert sampled["residual_x0"].shape == (4, 24)
    assert torch.isfinite(sampled["residual_flow"]).all()


def test_scene_numeric_arrays_shapes():
    raw = {
        "proprio": np.zeros((2, 8), dtype=np.float32),
        "history": np.zeros((2, 36), dtype=np.float32),
        "context": np.zeros((2, 9), dtype=np.float32),
        "quality": np.ones((2,), dtype=np.float32),
        "query_context": np.zeros((2, 96), dtype=np.float32),
    }
    maneuver, interaction = scene_numeric_arrays(raw)
    assert maneuver.shape == (2, 44)
    assert interaction.shape == (2, 106)
