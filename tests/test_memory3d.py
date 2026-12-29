"""Tests for the SSM static-scene 3D memory modules."""

from __future__ import annotations

import numpy as np

from memwam.memory.static3d.alignment import latent_progress_positions
from memwam.memory.static3d.fusion import appearance_weights_from_descriptors
from memwam.memory.static3d.geometry import (
    align_similarity,
    camera_intrinsics,
    camera_rotation,
    estimate_road_depth_scale,
    local_to_map,
    map_to_local,
    posterior_latent_bins,
)
from memwam.memory.static3d.reconstruction import VisitReconstruction, choose_sampled_slots
from memwam.memory.static3d.static_memory import compose_static_memory
from memwam.memory.static3d.surfel import (
    build_segment_surfels,
    build_visit_surfels,
    fuse_surfels_for_prototype,
)
from memwam.memory.static3d.visibility import build_visibility_consensus


def test_local_map_conversion_round_trip():
    pose = np.asarray([100.0, -50.0, 0.7])
    points = np.asarray([[1.0, 2.0, 3.0], [-4.0, 0.5, 12.0]], dtype=np.float64)
    mapped = local_to_map(points, pose)
    restored = map_to_local(mapped, pose)
    assert np.allclose(restored, points, atol=1e-4)
    # Positive yaw turns left: forward maps toward negative local x.
    forward = camera_rotation(0.5) @ np.asarray([0.0, 0.0, 1.0])
    assert forward[0] < 0.0 and forward[2] > 0.0


def test_road_depth_scale_recovers_synthetic_scale():
    height, width = 90, 160
    intrinsic = camera_intrinsics(width, height)
    grid_y = np.arange(height, dtype=np.float64)[:, None]
    grid_x = np.arange(width, dtype=np.float64)[None, :]
    fy, cx, cy = intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
    road_depth = 1.7 * fy / np.maximum(grid_y - cy, 1.0)
    depth = np.broadcast_to(road_depth, (2, height, width)).astype(np.float32) / 10.0
    confidence = np.ones_like(depth)
    scale = estimate_road_depth_scale(
        depth, confidence, intrinsic, ground_height=1.7
    )
    assert abs(scale - 10.0) < 0.5


def test_similarity_alignment_recovers_scale_and_offset():
    yaws = [0.0, 0.2, 0.4]
    rotations = np.stack([camera_rotation(yaw) for yaw in yaws], axis=0)
    known_centers = np.asarray(
        [[0.0, 0.0, 0.0], [0.8, 0.0, 4.0], [1.5, 0.0, 8.0]], dtype=np.float64
    )
    scale = 3.0
    translation = np.asarray([1.0, -2.0, 5.0], dtype=np.float64)
    vggt_centers = (known_centers - translation) / scale
    fitted_scale, rotation, fitted_translation = align_similarity(
        rotations, vggt_centers, rotations, known_centers
    )
    assert abs(fitted_scale - scale) < 1e-6
    assert np.allclose(rotation, np.eye(3), atol=1e-6)
    assert np.allclose(fitted_translation, translation, atol=1e-6)


def test_sampled_slots_deduplicate_resampled_frames():
    window_entries = [{"path": f"/fake/{index}.jpg"} for index in range(9)]
    visit_indices = [0, 1, 2, 3, 4, 4, 5, 6, 7]
    positions, window_indices, paths = choose_sampled_slots(
        window_entries, visit_indices, total_frames=9, n_vggt_frames=5
    )
    assert len(positions) == len(window_indices) == len(paths)
    assert len(set(window_indices)) == len(window_indices)
    assert paths[0].endswith("/fake/0.jpg")


def test_latent_temporal_bins():
    bins = posterior_latent_bins(9, 3, [0, 2, 4, 6, 8])
    assert bins == {0: [0], 1: [1, 2], 2: [3, 4]}


def test_latent_progress_positions():
    assert latent_progress_positions(9, 3) == [0, 3, 7]
    assert latent_progress_positions(9, 1) == [0]


def test_appearance_weights_prefer_similar_visit():
    prototype = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    descriptors = [
        np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
    ]
    weights = appearance_weights_from_descriptors(
        descriptors, prototype, floor=0.05, power=4.0
    )
    assert weights[0] > weights[1]
    assert abs(float(weights[0]) - 1.0) < 1e-5
    assert abs(float(weights[1]) - 0.0625) < 1e-5


def test_resolve_segment_visits_expands_source_visits():
    from memwam.memory.config import MemoryConfig
    from memwam.memory.static3d.pipeline import _resolve_segment_visits

    def entries(log_name, offset):
        rows = []
        for index in range(20):
            rows.append(
                {
                    "i": index,
                    "token": f"{log_name}_{index}",
                    "path": f"/fake/{log_name}_{index}.jpg",
                    "ts": int(index * 0.5 * 1e6),
                    "cmd": [0, 1, 0, 0],
                    "ego": [6.0, 0.0, 0.0, 0.0],
                    "pose": [index * 3.0 + offset, 0.0, 0.0],
                }
            )
        return rows

    raw = {"a": entries("a", 0.0), "b": entries("b", 0.1)}
    positions = {
        (log_name, row["token"]): index
        for log_name, table in raw.items()
        for index, row in enumerate(table)
    }
    segment = {
        "source_visits": [
            {"log": "a", "token": "a_2", "ts": 1, "quality": 1.0},
            {"log": "b", "token": "b_2", "ts": 2, "quality": 0.8},
        ]
    }
    config = MemoryConfig.from_mapping(
        {
            "frames": 5,
            "frame_dt": 0.5,
            "segment_length_m": 10.0,
            "min_progress_coverage": 0.8,
        }
    )
    visits = _resolve_segment_visits(segment, raw, positions, config, max_visits=5)
    assert len(visits) == 2
    assert len(visits[0]["frame_paths"]) == 5
    assert len(visits[0]["window_entries"]) == 5
    assert len(visits[0]["frame_indices"]) == 5
    limited = _resolve_segment_visits(segment, raw, positions, config, max_visits=1)
    assert len(limited) == 1


def test_build_visit_surfels_aggregates_latent_cells():
    latent = np.zeros((2, 3, 4, 6), dtype=np.float32)
    latent[0, 2, 1, 3] = 5.0
    latent[1, 2, 1, 3] = -2.0
    points = np.asarray(
        [[1.0, 0.0, 10.0], [1.2, 0.0, 10.2], [0.8, 0.0, 9.8]], dtype=np.float32
    )
    reconstruction = VisitReconstruction(
        points=points,
        point_conf=np.asarray([0.9, 0.8, 0.7], dtype=np.float32),
        frame_slots=np.asarray([2, 2, 2], dtype=np.int64),
        pixel_y=np.asarray([4, 4, 4], dtype=np.int64),
        pixel_x=np.asarray([8, 8, 8], dtype=np.int64),
        sampled_positions=[0, 4, 8],
        frame_window_indices=[0, 4, 8],
        image_shape=(16, 16),
        total_frames=9,
        depth_scale=1.0,
    )
    surfels = build_visit_surfels(
        reconstruction, points, latent, visit_index=1, sigma_min=0.1, sigma_span=0.5
    )
    assert len(surfels["positions"]) == 1
    weights = np.asarray([0.9, 0.8, 0.7], dtype=np.float64)
    expected = (points * weights[:, None]).sum(axis=0) / weights.sum()
    assert np.allclose(surfels["positions"][0], expected, atol=1e-5)
    assert surfels["variance"][0] >= 0.01
    assert surfels["quality"][0] > 0.0
    assert np.allclose(surfels["features"][0], np.asarray([5.0, -2.0]))
    assert surfels["visit_index"][0] == 1


def test_build_visit_surfels_filters_dynamic_points_with_static_weight():
    latent = np.zeros((2, 3, 4, 6), dtype=np.float32)
    latent[0, 2, 1, 3] = 7.0
    latent[1, 2, 1, 3] = -3.0
    points = np.asarray(
        [
            [1.0, 0.0, 10.0],
            [1.2, 0.0, 10.2],
            [50.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )
    reconstruction = VisitReconstruction(
        points=points,
        point_conf=np.asarray([0.9, 0.8, 0.9], dtype=np.float32),
        frame_slots=np.asarray([2, 2, 2], dtype=np.int64),
        pixel_y=np.asarray([4, 4, 4], dtype=np.int64),
        pixel_x=np.asarray([8, 8, 8], dtype=np.int64),
        sampled_positions=[0, 4, 8],
        frame_window_indices=[0, 4, 8],
        image_shape=(16, 16),
        total_frames=9,
        depth_scale=1.0,
    )
    surfels = build_visit_surfels(
        reconstruction,
        points,
        latent,
        visit_index=0,
        point_weight=np.asarray([1.0, 1.0, 0.0], dtype=np.float32),
    )
    assert len(surfels["positions"]) == 1
    assert surfels["positions"][0][0] < 2.0
    assert surfels["quality"][0] > 0.0


def test_build_segment_surfels_clusters_shared_voxel():
    latent = np.ones((2, 3, 4, 6), dtype=np.float32)
    reconstruction = VisitReconstruction(
        points=np.zeros((1, 3), dtype=np.float32),
        point_conf=np.asarray([0.8], dtype=np.float32),
        frame_slots=np.asarray([2], dtype=np.int64),
        pixel_y=np.asarray([4], dtype=np.int64),
        pixel_x=np.asarray([8], dtype=np.int64),
        sampled_positions=[0, 4, 8],
        frame_window_indices=[0, 4, 8],
        image_shape=(16, 16),
        total_frames=9,
        depth_scale=1.0,
    )
    first = np.asarray([[1.0, 0.0, 10.0]], dtype=np.float32)
    second = np.asarray([[1.1, 0.0, 10.1]], dtype=np.float32)
    surfels = build_segment_surfels(
        [
            {"reconstruction": reconstruction, "canonical_points": first},
            {"reconstruction": reconstruction, "canonical_points": second},
        ],
        [latent, latent],
        voxel_size=0.5,
    )
    assert surfels is not None
    assert len(surfels["positions"]) == 2
    assert len(np.unique(surfels["voxel_ids"])) == 1
    assert set(surfels["visit_index"].tolist()) == {0, 1}


def test_fuse_surfels_renders_to_prototype_view():
    image_h, image_w = 64, 96
    latent_shape = (1, 4, 6)
    intrinsics = camera_intrinsics(image_w, image_h)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    cell_y, cell_x = 1, 2
    u = (cell_x + 0.5) * image_w / latent_shape[2]
    v = (cell_y + 0.5) * image_h / latent_shape[1]
    z = 10.0
    local_point = np.asarray(
        [[(u - cx) * z / fx, (v - cy) * z / fy, z]], dtype=np.float32
    )
    surfels = {
        "positions": local_point,
        "variance": np.asarray([0.05], dtype=np.float32),
        "quality": np.asarray([0.9], dtype=np.float32),
        "features": np.asarray([[1.0, 2.0]], dtype=np.float32),
        "visit_index": np.asarray([0], dtype=np.int64),
        "voxel_ids": np.asarray([0], dtype=np.int64),
    }
    frames = [
        (np.zeros(3), np.zeros(3), camera_rotation(0.0))
        for _ in range(latent_shape[0])
    ]
    rendered = fuse_surfels_for_prototype(
        surfels,
        [0],
        [1.0],
        frames,
        np.zeros(3),
        (image_h, image_w),
        latent_shape,
        intrinsics=intrinsics,
        n_visits=1,
    )
    assert rendered is not None
    latent = rendered["latent"]
    assert latent.shape == (2, *latent_shape)
    assert rendered["confidence"][0, cell_y, cell_x] > 0.3
    assert np.allclose(latent[:, 0, cell_y, cell_x], [1.0, 2.0], atol=1e-4)
    assert rendered["stats"]["fused_surfels"] == 1


def _plane_points(
    image_size: tuple[int, int],
    grid_scale: int,
    depth: float,
    cells: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    image_h, image_w = image_size
    intrinsic = camera_intrinsics(image_w, image_h)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    grid_h = max(image_h // grid_scale, 4)
    grid_w = max(image_w // grid_scale, 4)
    if cells is None:
        cells = [
            (row, column)
            for row in range(grid_h)
            for column in range(grid_w)
        ]
    points = []
    for row, column in cells:
        u = (column + 0.5) * image_w / grid_w
        v = (row + 0.5) * image_h / grid_h
        points.append(
            [
                (u - cx) * depth / fx,
                (v - cy) * depth / fy,
                depth,
            ]
        )
    return np.asarray(points, dtype=np.float32)


def test_visibility_consensus_rejects_free_space_conflicts():
    image_size = (32, 48)
    frames = [(np.zeros(3), np.zeros(3), camera_rotation(0.0))]
    plane = _plane_points(image_size, 4, 10.0)
    dynamic = _plane_points(
        image_size,
        4,
        5.0,
        cells=[(row, column) for row in range(2, 4) for column in range(3, 6)],
    )
    visits = [np.concatenate([plane, dynamic], axis=0), plane, plane]
    consensus = build_visibility_consensus(
        visits,
        [frames, frames, frames],
        np.zeros(3),
        image_size,
        voxel_size=0.5,
        min_visits=1,
        conflict_weight=1.0,
        max_conflict_fraction=0.5,
        grid_scale=4,
    )
    assert consensus["stats"]["rejected_by_visibility"] > 0
    assert len(consensus["static_points"]) > 0
    assert np.all(consensus["static_points"][:, 2] > 8.0)
    weights = consensus["point_static_weight"][0]
    plane_count = len(plane)
    assert np.all(weights[:plane_count] > 0.0)
    assert np.all(weights[plane_count:] == 0.0)


def test_visibility_consensus_does_not_penalize_occlusion():
    image_size = (32, 48)
    frames = [(np.zeros(3), np.zeros(3), camera_rotation(0.0))]
    plane = _plane_points(image_size, 4, 10.0)
    occluder = _plane_points(image_size, 4, 3.0)
    consensus = build_visibility_consensus(
        [plane, plane, occluder],
        [frames, frames, frames],
        np.zeros(3),
        image_size,
        voxel_size=0.5,
        min_visits=2,
        conflict_weight=1.0,
        max_conflict_fraction=0.5,
        grid_scale=4,
    )
    assert consensus["stats"]["static_voxels"] > 0
    assert np.all(consensus["static_points"][:, 2] > 8.0)
    plane_count = len(plane)
    assert np.all(consensus["point_static_weight"][0][:plane_count] > 0.0)
    assert np.all(consensus["point_static_weight"][2] == 0.0)


def test_static_memory_replaces_only_reliable_cells():
    prototype = np.zeros((2, 1, 2, 2), dtype=np.float32)
    rendered = np.ones((2, 1, 2, 2), dtype=np.float32)
    confidence = np.asarray([[[0.5, 0.0], [0.25, 1.0]]], dtype=np.float32)
    composed = compose_static_memory(
        prototype,
        rendered,
        confidence,
        reliability_target=0.5,
        replacement_weight=1.0,
    )
    reliability = composed["reliability"]
    assert np.allclose(reliability, [[[1.0, 0.0], [0.5, 1.0]]], atol=1e-6)
    assert np.allclose(
        composed["latent"][0, 0], [[1.0, 0.0], [0.5, 1.0]], atol=1e-6
    )
