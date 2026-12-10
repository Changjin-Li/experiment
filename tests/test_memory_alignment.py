"""Tests for temporal gating and residual memory candidates."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

H = 8


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_memory_policy.py"
    spec = importlib.util.spec_from_file_location("train_memory_policy", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


train_memory_policy = _load_module()

Pose = tuple[float, float, float]


def _visit(
    stamp: float,
    x: float = 0.0,
    yaw: float = 0.0,
    speed: float = 5.0,
    command: tuple[int, ...] = (0, 0, 0, 1),
    log: str = "log_a",
) -> dict:
    future = np.stack([[1.0 * (step + 1), 0.0] for step in range(H)])
    cv = future.copy()
    return {
        "log": log,
        "token": f"tok-{log}-{stamp}",
        "pose": np.array([x, 0.0, yaw], dtype=np.float64),
        "future": future,
        "cv": cv,
        "speed": speed,
        "accel": 0.0,
        "time": stamp,
        "dt": 0.5,
        "command": command,
        "hard_brakes": 0.0,
        "min_accel": 0.0,
        "mean_speed": speed,
        "path_len": 10.0,
    }


def test_memory_only_uses_past_visits():
    places = {"p": [_visit(0.0), _visit(1000.0)]}
    samples = train_memory_policy.build_samples(places)

    assert [sample["exposure"] for sample in samples] == [1, 2]
    assert not samples[0]["has_memory"]
    assert samples[0]["n_mem"] == 0.0
    assert [item["kind"] for item in samples[0]["pool"]] == ["cv"]
    assert samples[1]["has_memory"]
    assert samples[1]["n_mem"] == 1.0


def test_gate_rejects_spatial_mismatch():
    places = {"p": [_visit(0.0, x=5.0), _visit(1000.0)]}
    samples = train_memory_policy.build_samples(places)
    assert not samples[1]["has_memory"]


def test_gate_rejects_heading_speed_and_command():
    for memory in (
        _visit(0.0, yaw=np.deg2rad(20.0)),
        _visit(0.0, speed=20.0),
        _visit(0.0, command=(0, 0, 1, 0)),
        _visit(990.0),
        _visit(-40.0 * 86400.0),
    ):
        samples = train_memory_policy.build_samples({"p": [memory, _visit(1000.0)]})
        assert not samples[1]["has_memory"]


def test_same_log_exclusion():
    places = {"p": [_visit(0.0, log="same"), _visit(1000.0, log="same")]}
    samples = train_memory_policy.build_samples(places, exclude_same_log=True)
    assert not samples[1]["has_memory"]


def test_pool_contains_residual_candidates():
    places = {"p": [_visit(0.0), _visit(1000.0)]}
    samples = train_memory_policy.build_samples(places, alphas=(0.5, 1.0))
    kinds = [item["kind"] for item in samples[1]["pool"]]
    assert kinds[0] == "cv"
    assert kinds.count("res_mean") == 2
    assert "res_median" in kinds
    assert "cand" in kinds
    assert samples[1]["oracle_pool_ade"] <= samples[1]["pool"][0]["ade"] + 1e-9


def test_candidate_gate_bounds():
    gate = train_memory_policy.candidate_gate
    assert gate(np.zeros(2), 0.0, 600.0, 1.0, True)
    assert not gate(np.array([3.0, 0.0]), 0.0, 600.0, 1.0, True)
    assert not gate(np.zeros(2), 0.5, 600.0, 1.0, True)
    assert not gate(np.zeros(2), 0.0, 10.0, 1.0, True)
    assert not gate(np.zeros(2), 0.0, 600.0, 5.0, True)
    assert not gate(np.zeros(2), 0.0, 600.0, 1.0, False)


def test_weighted_median():
    values = np.array([[0.0], [10.0], [100.0]])
    weights = np.array([1.0, 1.0, 8.0])
    assert train_memory_policy.weighted_median(values, weights)[0] == 100.0

    pair = np.array([[0.0, 0.0], [2.0, 4.0]])
    balanced = train_memory_policy.weighted_median(pair, np.array([1.0, 1.0]))
    assert np.allclose(balanced, np.array([0.0, 0.0]))
