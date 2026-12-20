"""Tests for the memwam_test dense spatial route retrieval."""

from __future__ import annotations

import numpy as np

from memwam.memory import MemoryConfig, retrieve_memory
from memwam_test.memory_retrieval.index import build_route_point_index
from memwam_test.memory_retrieval.retrieve import (
    EnhancedRetrievalConfig,
    retrieve_memory_enhanced,
)


def _geometry(forward: bool = True) -> dict:
    n = 9
    progress = np.linspace(0.0, 24.0, n).tolist()
    forward_coord = np.linspace(0.0, 24.0, n).tolist()
    zeros = [0.0] * n
    return {
        "progress": progress,
        "x_mean": zeros,
        "z_mean": forward_coord if forward else zeros,
        "yaw_mean": zeros,
        "x_std": [0.3] * n,
        "z_std": [0.3] * n,
        "yaw_std": [0.05] * n,
        "speed_median": [8.0] * n,
        "speed_q10": [7.0] * n,
        "speed_q90": [9.0] * n,
        "curvature_mean": zeros,
        "curvature_std": zeros,
        "confidence": [0.8] * n,
        "consistency": [0.9] * n,
        "mean_consistency": 0.9,
    }


def _segment(key: str, frame: list[float]) -> dict:
    return {
        "segment_key": key,
        "canonical_frame": frame,
        "n_source_visits": 3,
        "n_valid_visits": 3,
        "geometry": _geometry(),
        "motion": {},
        "trajectory_modes": [],
        "prototypes": [
            {"clip_path": "clip.npz", "reliability": 0.8, "appearance": None}
        ],
        "structure_visits": [],
        "reliability": 0.8,
        "source_visits": [],
    }


def _memory() -> dict:
    first = _segment("g:10:10:4:0-1-0-0", [100.0, 100.0, 0.0])
    second = _segment("g:16:10:4:0-1-0-0", [124.0, 100.0, 0.0])
    return {
        "config": {},
        "segments": {
            first["segment_key"]: first,
            second["segment_key"]: second,
        },
    }


def test_spatial_search_recovers_unindexed_mid_segment_query():
    memory = _memory()
    index = build_route_point_index(memory)
    query = {
        "pose": [112.0, 100.0, 0.0],
        "ego": [8.0, 0.0, 0.0, 0.0],
        "cmd": [0, 1, 0, 0],
        "log": "test",
    }
    config = MemoryConfig.from_mapping(
        {"min_retrieval_score": 0.2, "top_k_prototypes": 1}
    )
    original = retrieve_memory(memory, query, config, query_signature=None)
    assert original["abstain"]
    enhanced = retrieve_memory_enhanced(
        memory,
        index,
        query,
        config,
        enhanced=EnhancedRetrievalConfig(enable_chaining=False),
    )
    assert not enhanced["abstain"]
    assert abs(enhanced["current_progress"] - 12.0) <= 3.1
    assert enhanced["semantics"]["corridor_half_width"] >= 1.0
    assert enhanced["confidence"]["command_match"]


def test_route_chaining_extends_geometry_past_segment_end():
    memory = _memory()
    index = build_route_point_index(memory)
    query = {
        "pose": [121.0, 100.0, 0.0],
        "ego": [8.0, 0.0, 0.0, 0.0],
        "cmd": [0, 1, 0, 0],
        "log": "test",
    }
    config = MemoryConfig.from_mapping(
        {"min_retrieval_score": 0.2, "top_k_prototypes": 1}
    )
    enhanced = retrieve_memory_enhanced(
        memory,
        index,
        query,
        config,
        enhanced=EnhancedRetrievalConfig(
            enable_chaining=True, chain_min_remaining=6.0
        ),
    )
    assert not enhanced["abstain"]
    assert enhanced["used_chain"]
    geometry = enhanced["geometry"]
    assert len(geometry["progress"]) > len(_geometry()["progress"])
    assert geometry["progress"][-1] > 35.0
    assert enhanced["chain"] and enhanced["chain"][0]["segment_key"] == "g:16:10:4:0-1-0-0"
