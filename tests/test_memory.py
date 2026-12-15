"""Tests for layered memory construction and causal retrieval."""

from __future__ import annotations

import numpy as np

from dcrm.memory import MemoryConfig, build_memory, load_memory, retrieve_memory, save_memory
from dcrm.memory.segments import candidate_keys, extract_visit, segment_key


def _entries(log_name: str, count: int = 20, speed: float = 6.0, offset: float = 0.0) -> list[dict]:
    entries = []
    for i in range(count):
        entries.append(
            {
                "i": i,
                "token": f"{log_name}_{i}",
                "path": f"/fake/{log_name}_{i}.jpg",
                "ts": int(i * 0.5 * 1e6),
                "cmd": [0, 1, 0, 0],
                "ego": [speed, 0.0, 0.0, 0.0],
                "pose": [i * speed * 0.5 + offset, 0.0, 0.0],
                "scene_token": f"scene_{log_name}",
            }
        )
    return entries


def _config(**overrides) -> MemoryConfig:
    values = {
        "frames": 5,
        "frame_dt": 0.5,
        "segment_length_m": 10.0,
        "cell_size": 20.0,
        "heading_bins": 8,
        "min_entry_speed": 1.0,
        "min_progress_coverage": 0.8,
        "max_visits_per_segment": 4,
        "max_prototypes": 2,
        "appearance_threshold": 0.99,
        "min_visits_for_confidence": 2.0,
        "min_retrieval_score": 0.3,
        "top_k_prototypes": 2,
        "visual_enabled": 0,
    }
    values.update(overrides)
    return MemoryConfig.from_mapping(values)


def test_segment_keys_and_extract_visit():
    entries = _entries("a")
    key = segment_key(entries[3]["pose"], entries[3]["cmd"], 20.0, 8)
    assert key.startswith("g:")
    assert key in candidate_keys(entries[3]["pose"], entries[3]["cmd"], 20.0, 8)
    visit = extract_visit(entries, 3, frames=5, segment_length_m=10.0)
    assert visit is not None
    assert len(visit["progress"]) == 5
    assert bool(np.all(visit["valid"]))
    assert visit["coverage"] == 1.0
    assert visit["z"][-1] == 10.0


def test_build_geometry_memory_and_save_load(tmp_path):
    raw = {"log_a": _entries("a"), "log_b": _entries("b", offset=0.2)}
    config = _config()
    memory = build_memory(raw, config)
    assert memory["stats"]["n_segments"] >= 1
    assert memory["stats"]["n_visits"] >= 2
    segment = next(iter(memory["segments"].values()))
    assert segment["n_valid_visits"] == 2
    assert segment["geometry"]["x_mean"][0] is not None
    assert segment["geometry"]["confidence"][0] > 0.0
    assert segment["reliability"] > 0.0
    path = save_memory(memory, str(tmp_path))
    loaded = load_memory(path)
    assert loaded["stats"] == memory["stats"]


def test_build_visual_prototypes_and_retrieval(tmp_path):
    raw = {"log_a": _entries("a"), "log_b": _entries("b")}

    def encode_fn(paths: list[str]):
        source = "a" if "/a_" in paths[0] else "b"
        value = 1.0 if source == "a" else 2.0
        latent = np.full((4, 2, 2, 3), value, dtype=np.float16)
        signature = np.asarray([1.0, 0.0] if source == "a" else [0.0, 1.0], dtype=np.float32)
        return latent, signature

    config = _config(visual_enabled=1)
    clips_dir = str(tmp_path / "clips")
    memory = build_memory(raw, config, encode_fn=encode_fn, clips_dir=clips_dir)
    segment = next(iter(memory["segments"].values()))
    assert len(segment["prototypes"]) == 2
    for prototype in segment["prototypes"]:
        assert (tmp_path / prototype["clip_path"]).exists()
        assert len(prototype["appearance"]) == 2
    save_memory(memory, str(tmp_path))
    loaded = load_memory(str(tmp_path / "memory_index.json"))

    entry = raw["log_a"][4]
    query = {"pose": entry["pose"], "ego": entry["ego"], "cmd": entry["cmd"]}
    result = retrieve_memory(loaded, query, config, query_signature=np.asarray([1.0, 0.0]))
    assert not result["abstain"]
    assert result["segment_key"] is not None
    assert result["confidence"]["retrieval_score"] > 0.0
    assert len(result["prototypes"]) == 2
    first, second = result["prototypes"][:2]
    assert first["appearance_score"] >= second["appearance_score"]
    assert len(result["retime"]) == config.frames
    assert abs(result["prototypes"][0]["weight"] + result["prototypes"][1]["weight"] - 1.0) < 1e-5


def test_retrieval_abstains_for_unseen_pose(tmp_path):
    raw = {"log_a": _entries("a"), "log_b": _entries("b")}
    config = _config()
    memory = build_memory(raw, config)
    query = {
        "pose": [5000.0, 5000.0, 0.0],
        "ego": [6.0, 0.0, 0.0, 0.0],
        "cmd": [0, 1, 0, 0],
    }
    result = retrieve_memory(memory, query, config)
    assert result["abstain"]
    assert result["prototypes"] == []
    assert result["segment_key"] is None
