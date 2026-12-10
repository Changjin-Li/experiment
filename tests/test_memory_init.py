"""Tests for memory-based rollout initialization."""

import numpy as np

from dcrm.rfwm.rollout.memory_init import (
    align_prototype,
    cond_repeat,
    init_from_memory,
    resample_horizon,
)


def _clip(channels=2, frames=3, height=2, width=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(channels, frames, height, width)).astype(np.float32)


def test_align_preserves_delta_and_pins_first_frame():
    proto = _clip()
    cond = _clip(channels=2, frames=1, seed=1)[:, 0]
    aligned = align_prototype(proto, cond)
    assert np.allclose(aligned[:, 0], cond)
    assert np.allclose(aligned[:, 1:], cond[:, None] + (proto[:, 1:] - proto[:, 0:1]))


def test_resample_identity_and_midpoint():
    clip = _clip(frames=3)
    times = [0.0, 0.5, 1.0]
    assert np.allclose(resample_horizon(clip, times, times), clip)

    mid = resample_horizon(clip, times, [0.25])
    assert np.allclose(mid[:, 0], 0.5 * (clip[:, 0] + clip[:, 1]))


def test_init_from_memory_pins_condition():
    proto = _clip()
    cond = _clip(channels=2, frames=1, seed=2)[:, 0]
    aligned = init_from_memory(proto, cond, t0=0.5, layout="aligned")
    raw = init_from_memory(proto, cond, t0=0.5, layout="raw")
    assert np.allclose(aligned[:, 0], cond)
    assert np.allclose(raw[:, 0], cond)
    assert not np.allclose(aligned, raw)


def test_cond_repeat_shape_and_pin():
    cond = _clip(channels=2, frames=1, seed=3)[:, 0]
    out = cond_repeat(cond, frames=4, t0=0.4)
    assert out.shape == (2, 4, 2, 2)
    assert np.allclose(out[:, 0], cond)
