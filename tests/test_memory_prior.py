"""Tests for the learned memory prior gate."""

from __future__ import annotations

import numpy as np
import torch

from dcrm.rfwm.memory.prior import (
    META_NAMES,
    MemoryPriorConfig,
    MemoryPriorGate,
    meta_features,
)

CHANNELS = 8
FRAMES = 3


def make_inputs(batch: int = 2, dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    memory = torch.randn((batch, CHANNELS, FRAMES, 6, 8), generator=generator).to(dtype)
    first = torch.randn((batch, CHANNELS, 1, 6, 8), generator=generator).to(dtype)
    meta = torch.zeros((batch, len(META_NAMES)))
    return memory, first, meta


def test_identity_at_initialization():
    gate = MemoryPriorGate(MemoryPriorConfig(channels=CHANNELS, frames=FRAMES, hidden=32))
    memory, first, meta = make_inputs()
    prototype, gate_map, level = gate(memory, first, meta)
    assert prototype.shape == memory.shape
    assert torch.allclose(prototype[:, :, 0], first[:, :, 0])
    assert torch.allclose(prototype[:, :, 1:], memory[:, :, 1:], atol=1e-6)
    assert float(gate_map.min()) >= 0.0 and float(gate_map.max()) <= 1.0
    assert torch.allclose(level.sum(dim=-1), torch.ones(level.shape[0]), atol=1e-5)
    sigma = gate.injection_level(level)
    assert float(sigma.min()) >= min(gate.config.levels) - 1e-5
    assert float(sigma.max()) <= max(gate.config.levels) + 1e-5


def test_parameter_budget_is_small_but_not_trivial():
    gate = MemoryPriorGate(MemoryPriorConfig(channels=48, frames=3, hidden=128))
    assert 150_000 < gate.n_parameters < 600_000


def test_gradients_reach_every_parameter():
    gate = MemoryPriorGate(MemoryPriorConfig(channels=CHANNELS, frames=FRAMES, hidden=32))
    # The gate head is multiplied by ``delta``, which starts at zero, so open the
    # residual a little to check that both branches receive gradients.
    with torch.no_grad():
        gate.delta.weight.normal_(0.0, 1e-3)
    memory, first, meta = make_inputs()
    meta = torch.randn_like(meta)
    prototype, _, level = gate(memory, first, meta)
    loss = (prototype[:, :, 1:] - 1.0).pow(2).mean() + level.pow(2).mean()
    loss.backward()
    missing = [
        name
        for name, parameter in gate.named_parameters()
        if parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0
    ]
    assert missing == []


def test_bf16_input_roundtrip():
    gate = MemoryPriorGate(MemoryPriorConfig(channels=CHANNELS, frames=FRAMES, hidden=32))
    memory, first, meta = make_inputs(dtype=torch.bfloat16)
    prototype, gate_map, level = gate(memory, first, meta)
    assert prototype.dtype == torch.bfloat16
    assert gate_map.dtype == torch.float32
    assert level.dtype == torch.float32


def test_meta_features():
    record = {
        "mem_ade_raw": 2.5,
        "dpos": 1.2,
        "dyaw": 0.3,
        "speed_ratio": 1.1,
        "dt": -9000.0,
        "n_mem": 37,
        "speed": 12.0,
        "accel": 0.4,
    }
    values = meta_features(record)
    assert values.shape == (len(META_NAMES),)
    assert np.all(np.isfinite(values))
    assert np.all(np.abs(values) < 4.0)
    empty = meta_features({})
    assert np.all(np.isfinite(empty))
