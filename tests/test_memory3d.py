"""Tests for the 3D-consensus multi-visit memory fusion modules."""

from __future__ import annotations

import numpy as np

from dcrm.memory3d.consensus import build_visit_static_maps, build_voxel_consensus
from dcrm.memory3d.fusion import (
    appearance_weights_from_descriptors,
    fuse_prototype_with_3d_consensus,
)
from dcrm.memory3d.geometry import (
    align_similarity,
    camera_intrinsics,
    camera_rotation,
    estimate_road_depth_scale,
    local_to_map,
    map_to_local,
    posterior_latent_bins,
)
from dcrm.memory3d.alignment import (
    latent_progress_positions,
    render_static_points_to_latent_view,
    warp_visit_to_prototype_view,
)
from dcrm.memory3d.reconstruction import VisitReconstruction, choose_sampled_slots
from dcrm.memory3d.static_memory import compose_static_memory
from dcrm.memory3d.surfel import (
    build_segment_surfels,
    build_visit_surfels,
    fuse_surfels_for_prototype,
)
from dcrm.memory3d.visibility import build_visibility_consensus
from dcrm.memory3d.rgbd import (
    build_colored_voxel_surface,
    fill_render_holes,
    pool_frame_masks_to_latent,
    render_colored_surface,
)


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
    scale = estimate_road_depth_scale(depth, confidence, intrinsic, ground_height=1.7)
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


def test_voxel_consensus_keeps_cross_visit_static_points():
    static = np.asarray(
        [[1.0, 2.0, 10.0], [1.05, 2.02, 10.05], [2.0, 3.0, 15.0]], dtype=np.float32
    )
    dynamic = np.asarray([[5.0, 1.0, 8.0], [5.02, 1.01, 8.01]], dtype=np.float32)
    visit_one = np.concatenate([static, dynamic], axis=0)
    visit_two = static + np.asarray([0.01, 0.0, 0.0], dtype=np.float32)
    visit_three = static + np.asarray([0.0, 0.02, 0.0], dtype=np.float32)
    consensus = build_voxel_consensus(
        [visit_one, visit_two, visit_three], voxel_size=0.3, min_visits=2
    )
    assert consensus["stats"]["static_voxels"] > 0
    support_one = consensus["point_support"][0]
    assert support_one[:3].min() >= 2
    assert support_one[3:].max() == 1
    static_points = consensus["static_points"]
    assert len(static_points) > 0
    assert np.all(static_points[:, 2] > 5.0)


def test_latent_progress_positions():
    assert latent_progress_positions(9, 3) == [0, 3, 7]
    assert latent_progress_positions(9, 1) == [0]


def test_render_and_warp_identity_in_prototype_view():
    image_h, image_w = 64, 96
    latent_shape = (3, 4, 6)
    intrinsics = camera_intrinsics(image_w, image_h)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    first_pose = np.asarray([0.0, 0.0, 0.0])
    frames = [
        (first_pose, np.zeros(3), camera_rotation(0.0))
        for _ in range(latent_shape[0])
    ]
    points = []
    for row in range(latent_shape[1]):
        for column in range(latent_shape[2]):
            u = (column + 0.5) * image_w / latent_shape[2]
            v = (row + 0.5) * image_h / latent_shape[1]
            z = 10.0
            cam = np.asarray(
                [(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float32
            )
            points.append(local_to_map(cam[None, :], first_pose)[0])
    static_points_map = np.stack(points, axis=0)
    target_points, target_valid = render_static_points_to_latent_view(
        static_points_map, frames, (image_h, image_w), latent_shape, intrinsics
    )
    assert target_valid.mean() > 0.9
    rng = np.random.default_rng(3)
    latent = rng.normal(
        size=(2, latent_shape[0], latent_shape[1], latent_shape[2])
    ).astype(np.float32)
    static_map = np.ones((latent_shape[0], latent_shape[1], latent_shape[2]), dtype=np.float32)
    observed_map = static_map.copy()
    warped, warped_static, warped_observed, stats = warp_visit_to_prototype_view(
        latent,
        static_map,
        observed_map,
        frames,
        target_points,
        target_valid,
        (image_h, image_w),
        intrinsics,
    )
    assert stats["warp_coverage"] > 0.9
    assert np.allclose(warped[:, target_valid], latent[:, target_valid], atol=1e-5)
    assert warped_static is not None and warped_observed is not None


def test_colored_surface_voxelization_and_rendering():
    local_points = np.asarray(
        [
            [0.0, 0.0, 10.0],
            [0.0, 0.01, 10.01],
            [5.0, 0.0, 10.0],
        ],
        dtype=np.float32,
    )
    points = local_to_map(local_points, np.zeros(3))
    colors = np.asarray([[200, 50, 10], [100, 50, 10], [20, 30, 240]], dtype=np.uint8)
    weights = np.asarray([1.0, 3.0, 1.0], dtype=np.float32)
    centers, voxel_colors = build_colored_voxel_surface(
        points, colors, weights, voxel_size=1.0
    )
    assert len(centers) == 2
    assert voxel_colors.shape == (2, 3)
    frames, masks = render_colored_surface(
        centers,
        voxel_colors,
        [([0.0, 0.0, 0.0], np.zeros(3), camera_rotation(0.0))],
        (64, 96),
        camera_intrinsics(96, 64),
    )
    assert frames.shape == (1, 64, 96, 3)
    assert masks.any()
    filled = fill_render_holes(frames, masks)
    assert filled.shape == frames.shape
    assert np.any(filled > 0)
    coverage = pool_frame_masks_to_latent(
        np.repeat(masks, 9, axis=0), (3, 4, 6)
    )
    assert coverage.shape == (3, 4, 6)
    assert np.all((coverage >= 0.0) & (coverage <= 1.0))


def test_voxel_consensus_adaptive_fraction_and_confidence():
    visit_one = np.asarray([[1.0, 2.0, 10.0], [2.0, 2.0, 12.0]], dtype=np.float32)
    visit_two = np.asarray([[1.4, 2.0, 10.0], [2.0, 2.0, 12.0]], dtype=np.float32)
    visit_three = np.asarray([[2.0, 2.0, 12.0]], dtype=np.float32)
    visit_four = np.asarray([[2.0, 2.0, 12.0]], dtype=np.float32)
    points = [visit_one, visit_two, visit_three, visit_four]
    confs = [
        np.asarray([0.1, 0.9], dtype=np.float32),
        np.asarray([0.9, 0.9], dtype=np.float32),
        np.asarray([0.9], dtype=np.float32),
        np.asarray([0.9], dtype=np.float32),
    ]
    loose = build_voxel_consensus(points, voxel_size=1.0, min_visits=2)
    strict = build_voxel_consensus(
        points,
        voxel_size=1.0,
        min_visits=2,
        min_visit_fraction=0.75,
        point_conf_per_visit=confs,
    )
    assert loose["stats"]["min_required_visits"] == 2
    assert strict["stats"]["min_required_visits"] == 3
    assert len(strict["static_points"]) >= 1
    strict_static = strict["static_points"]
    # The 4-visit voxel is kept; the 2-visit voxel is rejected at threshold 3.
    assert np.all(strict_static[:, 2] > 11.0)
    assert strict["point_support"][0][0] == 2


def test_static_maps_follow_consensus_support():
    slots = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    pixel_y = np.asarray([0, 0, 4, 4], dtype=np.int64).repeat(2)
    pixel_x = np.asarray([0, 4, 0, 4], dtype=np.int64).repeat(2)
    support = np.asarray([3, 1, 3, 1], dtype=np.int32).repeat(2)
    maps = build_visit_static_maps(
        slots,
        pixel_y,
        pixel_x,
        support,
        image_shape=(16, 16),
        sampled_positions=[0, 4],
        total_frames=9,
        latent_shape=(3, 4, 4),
        support_tau=1.0,
    )
    assert maps.shape == (3, 4, 4)
    assert maps[0, 0, 0] > 0.5
    assert maps[1, 1, 0] > 0.5
    assert maps[1, 1, 1] < 0.1
    assert maps[2, 1, 0] > 0.5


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


def test_unobserved_pixels_are_not_penalized():
    rng = np.random.default_rng(2)
    signal = rng.normal(size=(3, 2, 6, 6)).astype(np.float32)
    prototype = signal.copy()
    visit_latents = [
        signal + 0.05 * rng.normal(size=signal.shape).astype(np.float32)
        for _ in range(3)
    ]
    static_maps = [np.ones((2, 6, 6), dtype=np.float32) for _ in range(3)]
    observed_maps = [np.zeros((2, 6, 6), dtype=np.float32) for _ in range(3)]
    observed_maps[0][:, :, :3] = 1.0
    static_maps[0][:, :, :3] = 0.0
    fused, diagnostics = fuse_prototype_with_3d_consensus(
        prototype,
        visit_latents,
        [1.0, 1.0, 1.0],
        static_maps,
        observed_maps=observed_maps,
        unobserved_weight=0.5,
        support_floor=0.05,
    )
    assert fused.shape == prototype.shape
    assert diagnostics["visits"] == 3
    assert diagnostics["mean_static_mass"] > 0.0


def test_3d_consensus_fusion_suppresses_dynamic_outlier():
    rng = np.random.default_rng(0)
    shape = (4, 2, 8, 8)
    signal = rng.normal(size=shape).astype(np.float32)
    clean_visits = [
        signal + 0.05 * rng.normal(size=shape).astype(np.float32)
        for _ in range(5)
    ]
    outlier = signal.copy()
    outlier[:, :, :, :4] += 4.0
    visit_latents = [outlier] + clean_visits
    prototype = signal + 0.3 * rng.normal(size=shape).astype(np.float32)
    static_maps = [np.zeros((2, 8, 8), dtype=np.float32)] + [
        np.ones((2, 8, 8), dtype=np.float32) for _ in clean_visits
    ]
    qualities = [1.0] * len(visit_latents)
    fused, diagnostics = fuse_prototype_with_3d_consensus(
        prototype,
        visit_latents,
        qualities,
        static_maps,
        support_floor=0.0,
        structure_weight=1.0,
    )
    assert fused.shape == prototype.shape
    assert diagnostics["visits"] == len(visit_latents)
    assert diagnostics["mean_static_mass"] > 0.0
    region = slice(0, 4)
    clean_mean = np.mean([latent[:, :, :, region] for latent in clean_visits], axis=0)
    error_fused = float(np.mean((fused[None, :, :, :, region] - clean_mean) ** 2))
    error_proto = float(
        np.mean((prototype[None, :, :, :, region] - clean_mean) ** 2)
    )
    assert error_fused < error_proto


def test_resolve_segment_visits_expands_source_visits():
    from dcrm.memory import MemoryConfig
    from dcrm.memory3d.pipeline import _resolve_segment_visits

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
    frames = [
        (np.zeros(3), np.zeros(3), camera_rotation(0.0))
    ]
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
    frames = [
        (np.zeros(3), np.zeros(3), camera_rotation(0.0))
    ]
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


def test_static_memory_replaces_only_reliable_cells():
    prototype = np.zeros((2, 1, 2, 2), dtype=np.float32)
    rendered = np.ones((2, 1, 2, 2), dtype=np.float32)
    confidence = np.asarray(
        [[[0.5, 0.0], [0.25, 1.0]]], dtype=np.float32
    )
    composed = compose_static_memory(
        prototype,
        rendered,
        confidence,
        reliability_target=0.5,
        replacement_weight=1.0,
    )
    reliability = composed["reliability"]
    assert np.allclose(
        reliability, [[[1.0, 0.0], [0.5, 1.0]]], atol=1e-6
    )
    assert np.allclose(
        composed["latent"][0, 0], [[1.0, 0.0], [0.5, 1.0]], atol=1e-6
    )


def test_attention_low_frequency_matches_numpy_structure():
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    from dcrm.memory.structure import low_frequency_part
    from dcrm.memory3d.attention import low_frequency_structure

    rng = np.random.default_rng(5)
    latent = rng.normal(size=(2, 2, 8, 12)).astype(np.float32)
    expected = low_frequency_part(latent, bands=4, structure_bands=2)
    result = low_frequency_structure(
        torch.from_numpy(latent), bands=4, structure_bands=2
    ).numpy()
    assert np.allclose(result, expected, atol=1e-4)


def test_geometry_attention_fusion_shapes_and_attention():
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    from dcrm.memory3d.attention import GeometryConditionedFusion

    torch.manual_seed(0)
    channels, frames, height, width, visits = 4, 2, 8, 12, 3
    module = GeometryConditionedFusion(
        channels=channels,
        geometry_channels=3,
        scalar_dim=2,
        hidden=8,
        bands=4,
        structure_bands=2,
        confidence_tau=4.0,
    )
    latents = torch.randn(visits, channels, frames, height, width)
    static = torch.rand(visits, frames, height, width)
    observed = torch.rand(visits, frames, height, width)
    geometry = torch.stack([static, observed, static * observed], dim=1)
    scalars = torch.tensor(
        [[1.0, 1.0], [0.5, 0.8], [0.2, 0.9]], dtype=torch.float32
    )
    output = module(
        latents,
        geometry,
        scalars,
        return_attention=True,
        return_stats=True,
    )
    assert output["structure"].shape == (channels, frames, height, width)
    assert output["confidence"].shape == (frames, height, width)
    assert torch.all(output["confidence"] >= 0.0)
    assert torch.all(output["confidence"] <= 1.0)
    attention = output["attention"]
    assert attention.shape == (visits, frames, height, width)
    assert torch.allclose(
        attention.sum(dim=0), torch.ones(frames, height, width), atol=1e-5
    )
    assert "mean_max_attention" in output["attention_stats"]


def test_fusion_confidence_grows_with_consistent_visits():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(3, 2, 6, 6)).astype(np.float32)
    prototype = signal + 0.2 * rng.normal(size=signal.shape).astype(np.float32)
    few = [
        signal + 0.05 * rng.normal(size=signal.shape).astype(np.float32)
        for _ in range(2)
    ]
    many = [
        signal + 0.05 * rng.normal(size=signal.shape).astype(np.float32)
        for _ in range(8)
    ]
    maps = [np.ones((2, 6, 6), dtype=np.float32)]
    _, diag_few = fuse_prototype_with_3d_consensus(
        prototype, few, [1.0, 1.0], maps * 2
    )
    _, diag_many = fuse_prototype_with_3d_consensus(
        prototype, many, [1.0] * 8, maps * 8
    )
    assert diag_many["mean_effective_visits"] > diag_few["mean_effective_visits"]
    assert diag_many["mean_confidence"] > diag_few["mean_confidence"]
