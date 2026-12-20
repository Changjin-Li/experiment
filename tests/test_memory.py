"""Tests for layered memory construction and causal retrieval."""

from __future__ import annotations

import numpy as np

from memwam.memory import MemoryConfig, build_memory, load_memory, retrieve_memory, save_memory
from memwam.memory.segments import candidate_keys, extract_visit, segment_key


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


def test_behavior_modes_and_segment_candidates():
    base_entries = _entries("log_a")
    shifted_entries = []
    for index, entry in enumerate(base_entries):
        shifted = dict(entry)
        shifted["pose"] = [entry["pose"][0], 3.0, 0.0]
        shifted["token"] = f"shifted_{index}"
        shifted["path"] = f"/fake/shifted_{index}.jpg"
        shifted_entries.append(shifted)
    raw = {"log_a": base_entries, "log_b": shifted_entries}
    config = _config(
        trajectory_modes=4,
        trajectory_mode_distance=0.5,
        max_segment_candidates=2,
    )
    memory = build_memory(raw, config)
    segment = next(iter(memory["segments"].values()))
    assert segment["trajectory_modes"]
    assert abs(
        sum(mode["weight"] for mode in segment["trajectory_modes"]) - 1.0
    ) < 1e-4
    entry = base_entries[4]
    query = {"pose": entry["pose"], "ego": entry["ego"], "cmd": entry["cmd"]}
    result = retrieve_memory(memory, query, config)
    assert result["trajectory_modes"]
    assert result["segment_candidates"]
    assert result["segment_candidates"][0]["segment_key"] == result["segment_key"]


def test_path_storage_prototypes_cluster_and_rank_appearance(tmp_path):
    import cv2

    def make_entries(log_name: str, pattern: str, offset: float):
        entries = []
        for index in range(9):
            path = str(tmp_path / f"{log_name}_{index}.png")
            image = np.zeros((32, 48, 3), dtype=np.uint8)
            if pattern == "left":
                image[:, :24] = (230, 40, 40)
                image[:, 24:] = (20, 20, 20)
            else:
                image[:, :24] = (20, 20, 20)
                image[:, 24:] = (40, 40, 230)
            image[index % 8 : index % 8 + 4, :, :] = 200
            cv2.imwrite(path, image)
            entries.append(
                {
                    "i": index,
                    "token": f"{log_name}_{index}",
                    "path": path,
                    "ts": int(index * 0.5 * 1e6),
                    "cmd": [0, 1, 0, 0],
                    "ego": [6.0, 0.0, 0.0, 0.0],
                    "pose": [index * 3.0 + offset, 0.0, 0.0],
                    "scene_token": f"scene_{log_name}",
                }
            )
        return entries

    raw = {
        "log_a": make_entries("a", "left", 0.0),
        "log_b": make_entries("b", "right", 0.1),
    }
    config = _config(
        visual_enabled=1,
        visual_storage="paths",
        max_visual_candidates=2,
        appearance_threshold=0.99,
        min_retrieval_score=0.0,
    )
    memory = build_memory(raw, config)
    segments = list(memory["segments"].values())
    assert segments
    prototypes = segments[0]["prototypes"]
    assert len(prototypes) == 2
    for prototype in prototypes:
        assert prototype["frame_paths"]
        assert len(prototype["appearance"]) == 3 * config.appearance_pool**2
        assert len(prototype["members"]) == prototype["cluster_size"]
        assert (tmp_path / prototype["clip_path"]).parent.name == "clips"

    entry = raw["log_a"][3]
    query = {"pose": entry["pose"], "ego": entry["ego"], "cmd": entry["cmd"]}
    from memwam.memory.appearance import image_descriptor

    query_signature = image_descriptor(entry["path"], size=config.appearance_pool)
    result = retrieve_memory(memory, query, config, query_signature=query_signature)
    assert not result["abstain"]
    assert result["prototypes"]
    assert result["confidence"]["appearance_score"] is not None
    assert result["prototypes"][0]["appearance_score"] >= result["prototypes"][-1]["appearance_score"]


def test_structure_visits_and_low_frequency_fusion(tmp_path):
    from memwam.memory.structure import (
        fuse_prototype_from_visits,
        fuse_structure_with_confidence,
        low_frequency_part,
    )

    raw = {"log_a": _entries("a"), "log_b": _entries("b", offset=0.2)}
    config = _config(min_visits_per_segment=2)
    memory = build_memory(raw, config)
    segment = next(iter(memory["segments"].values()))
    assert segment["structure_visits"]
    assert len(segment["structure_visits"][0]["frame_paths"]) == config.frames

    rng = np.random.default_rng(0)
    low = rng.normal(size=(2, 2, 8, 8)).astype(np.float32)
    low = low_frequency_part(low, bands=4, structure_bands=2)
    prototype = low + 0.5 * rng.normal(size=low.shape).astype(np.float32)
    visit_one = low + 0.5 * rng.normal(size=low.shape).astype(np.float32)
    visit_two = low + 0.5 * rng.normal(size=low.shape).astype(np.float32)
    fused = fuse_prototype_from_visits(
        prototype,
        [visit_one, visit_two],
        [1.0, 1.0],
        bands=4,
        structure_bands=2,
        structure_weight=1.0,
    )
    assert fused.shape == prototype.shape
    assert np.isfinite(fused).all()
    original_low = low_frequency_part(prototype, bands=4, structure_bands=2)
    fused_low = low_frequency_part(fused, bands=4, structure_bands=2)
    assert np.mean((fused_low - low) ** 2) <= np.mean((original_low - low) ** 2)

    # Region-level disagreement should lower the consensus confidence map.
    clean = [low.copy(), low.copy()]
    noisy = low.copy()
    noisy[:, :, 2:4, 2:4] += 5.0
    _, _, consistency_clean = fuse_structure_with_confidence(
        clean, [1.0, 1.0], bands=4, structure_bands=2
    )
    _, confidence_noisy, consistency_noisy = fuse_structure_with_confidence(
        [low.copy(), noisy], [1.0, 1.0], bands=4, structure_bands=2
    )
    assert consistency_clean >= consistency_noisy
    assert confidence_noisy.min() < confidence_noisy.max()


def test_action_memory_prior_and_normalization_roundtrip():
    from memwam.injection.action_memory import (
        denormalize_action_poses,
        memory_action_prior,
        normalize_action_poses,
    )

    geometry = {
        "progress": [0.0, 3.0, 6.0, 9.0],
        "x_mean": [0.0, 0.0, 0.0, 0.0],
        "z_mean": [0.0, 3.0, 6.0, 9.0],
        "yaw_mean": [0.0, 0.0, 0.0, 0.0],
        "speed_median": [6.0, 6.0, 6.0, 6.0],
    }
    entry = {"pose": [0.0, 0.0, 0.0], "ego": [6.0, 0.0, 0.0, 0.0], "cmd": [0, 1, 0, 0]}
    result = {
        "geometry": geometry,
        "canonical_frame": [0.0, 0.0, 0.0],
        "current_progress": 0.0,
        "confidence": {"speed_ratio": 1.0},
    }
    prior = memory_action_prior(entry, result, horizon=8)
    assert prior.shape == (8, 3)
    assert np.isfinite(prior).all()
    assert np.all(np.diff(prior[:, 0]) > 0.0)
    normalized = normalize_action_poses(prior)
    restored = denormalize_action_poses(normalized)
    assert np.allclose(restored, prior, atol=1e-4)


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
