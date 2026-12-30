"""Tests for episodic memory bank encoding, storage and masking."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from memwam.memory.episodic.builder import encode_memory_bank
from memwam.memory.episodic.storage import (
    build_bank_mask,
    load_memory_bank,
    load_memory_bank_tensors,
    pairwise_exclusion_mask,
    record_exclusion_keys,
    save_memory_bank,
    validate_memory_bank,
)


class _KeyEncoder(nn.Module):
    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return F.normalize(pooled[:, :3], dim=-1)


class _ValueEncoder(nn.Module):
    def forward(
        self, video_target: torch.Tensor, action_target: torch.Tensor
    ) -> torch.Tensor:
        return action_target.mean(dim=1)


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.d_model = 3
        self.memory_key_encoder = _KeyEncoder()
        self.memory_value_encoder = _ValueEncoder()

    def encode_scene(self, batch: dict) -> dict[str, torch.Tensor]:
        return {"pooled": batch["context"]}


def test_encode_memory_bank() -> None:
    model = _FakeModel()
    batch = {
        "context": torch.randn(2, 9),
        "video_target": torch.randn(2, 48, 3, 24, 42),
        "action_target": torch.randn(2, 8, 3),
        "token": ["token_a", "token_b"],
        "log": ["log_a", "log_b"],
    }
    messages = []
    keys, values, records = encode_memory_bank(
        model,
        [batch],
        device=torch.device("cpu"),
        log_fn=messages.append,
    )
    assert keys.shape == (2, 3)
    assert values.shape == (2, 3)
    assert records == [
        {"token": "token_a", "log": "log_a"},
        {"token": "token_b", "log": "log_b"},
    ]
    assert np.allclose(np.linalg.norm(keys, axis=-1), 1.0, atol=1e-5)
    assert messages


def test_bank_storage_and_leakage_mask(tmp_path) -> None:
    keys = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    values = np.asarray([[0.5, 0.5], [0.2, 0.8]], dtype=np.float32)
    records = [
        {"token": "a", "log": "log_1"},
        {"token": "b", "log": "log_2"},
    ]
    path = tmp_path / "bank.npz"
    stats = save_memory_bank(str(path), keys, values, records)
    assert stats["entries"] == 2
    assert stats["key_dim"] == 2
    loaded = load_memory_bank(str(path))
    assert np.allclose(loaded["keys"], keys)
    assert loaded["records"] == records
    tensors_k, tensors_v, loaded_records = load_memory_bank_tensors(
        str(path), "cpu"
    )
    assert tensors_k.shape == (2, 2)
    assert tensors_v.shape == (2, 2)
    assert loaded_records == records
    assert record_exclusion_keys(records) == ["log_1", "log_2"]
    mask = build_bank_mask(
        records, ["a", "c"], ["log_1", "log_3"], torch.device("cpu")
    )
    assert mask is not None
    assert mask.shape == (2, 2)
    assert mask[0].tolist() == [False, True]
    assert mask[1].tolist() == [True, True]
    with pytest.raises(ValueError):
        validate_memory_bank(
            np.asarray([[np.nan, 0.0]], dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
        )


def test_masked_alignment_excludes_blocked_negatives() -> None:
    from memwam.model.objectives import memory_alignment_loss

    keys = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=torch.float32
    )
    values = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=torch.float32
    )
    identity_mask = torch.eye(3, dtype=torch.bool)
    masked_loss = memory_alignment_loss(
        keys, values, mask=identity_mask
    )
    assert float(masked_loss) < 1e-6


def test_pairwise_exclusion_mask() -> None:
    mask = pairwise_exclusion_mask(
        ["a", "b", "c"],
        ["log_1", "log_1", "log_2"],
        torch.device("cpu"),
    )
    assert mask[0].tolist() == [True, False, True]
    assert mask[1].tolist() == [False, True, True]
    assert mask[2].tolist() == [True, True, True]
