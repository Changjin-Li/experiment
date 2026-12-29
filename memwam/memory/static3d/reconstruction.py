"""VGGT visit reconstruction on top of the clip-index ego trajectory."""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

from memwam.data.clip_index import relative_track
from memwam.memory.static3d.geometry import (
    align_similarity,
    camera_intrinsics,
    camera_poses_from_extrinsic,
    camera_rotation,
    estimate_road_depth_scale,
    local_to_map,
)


@dataclass
class VisitReconstruction:
    """Reconstructed multi-frame point samples of one memory visit."""

    points: np.ndarray  # [N, 3] map coordinates (X, Y, y_down)
    point_conf: np.ndarray  # [N] normalized VGGT depth confidence
    frame_slots: np.ndarray  # [N] sampled-slot index
    pixel_y: np.ndarray  # [N] sampled VGGT image row
    pixel_x: np.ndarray  # [N] sampled VGGT image column
    sampled_positions: list[int]  # progress-grid positions of sampled slots
    frame_window_indices: list[int]  # sampled slot -> clip-index window position
    image_shape: tuple[int, int]  # VGGT depth map (height, width)
    total_frames: int  # full clip length, e.g. 9
    depth_scale: float


def load_vggt_model(vggt_root: str, checkpoint: str, device: str = "cuda"):
    """Load the frozen VGGT-1B checkpoint directly on the target device."""
    if vggt_root not in sys.path:
        sys.path.insert(0, vggt_root)
    import torch
    from vggt.models.vggt import VGGT

    with torch.device(device):
        model = VGGT()
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    del state
    model = model.to(device).eval()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return model


def _autocast_context(device: str):
    import torch

    if str(device).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def predict_visit_outputs(
    model,
    frame_paths: list[str],
    device: str = "cuda",
    cache_path: Optional[str] = None,
) -> dict[str, np.ndarray]:
    """Run VGGT on one visit's sampled frames and return depth, confidence, cameras."""
    if cache_path and os.path.exists(cache_path):
        try:
            with np.load(cache_path) as payload:
                if "extrinsic" in payload and "intrinsic" in payload:
                    return {
                        "depth": np.asarray(payload["depth"], dtype=np.float32),
                        "depth_conf": np.asarray(payload["depth_conf"], dtype=np.float32),
                        "extrinsic": np.asarray(payload["extrinsic"], dtype=np.float32),
                        "intrinsic": np.asarray(payload["intrinsic"], dtype=np.float32),
                    }
        except Exception:
            pass
    import torch
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = load_and_preprocess_images(list(frame_paths), mode="crop")
    input_tensor = images[None].to(device)
    with torch.no_grad(), _autocast_context(device):
        predictions = model(input_tensor)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    depth = predictions["depth"][0, ..., 0].float().cpu().numpy().astype(np.float32)
    confidence = predictions["depth_conf"][0].float().cpu().numpy().astype(np.float32)
    extrinsic = extrinsic[0].float().cpu().numpy().astype(np.float32)
    intrinsic = intrinsic[0].float().cpu().numpy().astype(np.float32)
    del predictions, input_tensor, images
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    if cache_path:
        cache_abs = os.path.abspath(cache_path)
        os.makedirs(os.path.dirname(cache_abs), exist_ok=True)
        temp_path = (
            os.path.splitext(cache_abs)[0] + f".tmp{os.getpid()}.npz"
        )
        np.savez_compressed(
            temp_path,
            depth=depth.astype(np.float16),
            depth_conf=confidence.astype(np.float16),
            extrinsic=extrinsic.astype(np.float32),
            intrinsic=intrinsic.astype(np.float32),
        )
        os.replace(temp_path, cache_abs)
    return {
        "depth": depth,
        "depth_conf": confidence,
        "extrinsic": extrinsic,
        "intrinsic": intrinsic,
    }


def choose_sampled_slots(
    window_entries: list[dict],
    visit_frame_indices: list[int],
    total_frames: int,
    n_vggt_frames: int = 5,
) -> tuple[list[int], list[int], list[str]]:
    """Pick evenly spaced clip positions while respecting resampled frames.

    ``extract_visit`` resamples a visit onto an arc-length progress grid, so
    several progress positions can point at the same source frame.  The returned
    ``sampled_positions`` stay on the progress grid for latent temporal binning,
    while the VGGT input uses unique source frames.
    """
    count = max(int(n_vggt_frames), 2)
    positions = (
        np.linspace(0, int(total_frames) - 1, count).round().astype(int).tolist()
    )
    sampled_positions = []
    window_indices = []
    paths = []
    seen = set()
    for position in positions:
        clipped = max(0, min(int(total_frames) - 1, int(position)))
        window_index = int(visit_frame_indices[clipped])
        if window_index in seen:
            continue
        seen.add(window_index)
        sampled_positions.append(clipped)
        window_indices.append(window_index)
        paths.append(str(window_entries[window_index]["path"]))
    if len(window_indices) < 2:
        first = int(visit_frame_indices[0])
        last = int(
            visit_frame_indices[min(len(visit_frame_indices) - 1, total_frames - 1)]
        )
        if first == last:
            return [0], [first], [str(window_entries[first]["path"])]
        return (
            [0, total_frames - 1],
            [first, last],
            [str(window_entries[first]["path"]), str(window_entries[last]["path"])],
        )
    return sampled_positions, window_indices, paths


def _sample_pixels(
    depth_frame: np.ndarray,
    conf_frame: np.ndarray,
    *,
    conf_quantile: float,
    max_depth: float,
    point_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = depth_frame.shape
    depth_values = depth_frame.astype(np.float64)
    confidence_values = conf_frame.astype(np.float64)
    valid = (
        np.isfinite(depth_values)
        & (depth_values > 0.05)
        & (depth_values < float(max_depth))
        & np.isfinite(confidence_values)
        & (confidence_values > 0.0)
    )
    if conf_quantile > 0.0 and np.any(valid):
        threshold = float(np.quantile(confidence_values[valid], float(conf_quantile)))
        valid &= confidence_values >= threshold
    stride = max(int(point_stride), 1)
    sample_y = np.arange(0, height, stride)
    sample_x = np.arange(0, width, stride)
    grid = valid[np.ix_(sample_y, sample_x)]
    yy, xx = np.meshgrid(sample_y, sample_x, indexing="ij")
    py = yy[grid]
    px = xx[grid]
    if len(py) == 0:
        return py, px, np.zeros((0,), dtype=np.float32)
    selected_conf = confidence_values[py, px]
    scale = float(np.quantile(confidence_values[valid], 0.9))
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = float(selected_conf.max()) if selected_conf.size else 1.0
    normalized = np.clip(selected_conf / max(scale, 1e-6), 0.0, 1.0)
    return py, px, normalized.astype(np.float32)


def reconstruct_visit(
    model,
    window_entries: list[dict],
    visit_frame_indices: list[int],
    *,
    total_frames: int = 9,
    n_vggt_frames: int = 5,
    point_stride: int = 2,
    conf_quantile: float = 0.5,
    ground_height: float = 1.7,
    max_depth: float = 120.0,
    device: str = "cuda",
    cache_path: Optional[str] = None,
    unprojection: str = "vggt",
) -> VisitReconstruction:
    """Reconstruct one visit's metric point cloud in global map coordinates."""
    sampled_positions, window_indices, paths = choose_sampled_slots(
        window_entries,
        visit_frame_indices,
        total_frames=total_frames,
        n_vggt_frames=n_vggt_frames,
    )
    outputs = predict_visit_outputs(model, paths, device=device, cache_path=cache_path)
    depth = outputs["depth"]
    confidence = outputs["depth_conf"]
    extrinsic = outputs["extrinsic"]
    intrinsic_vggt = outputs["intrinsic"]
    frames, height, width = depth.shape
    known_intrinsic = camera_intrinsics(width, height)
    yaws = [float(entry["pose"][2]) for entry in window_entries]
    speeds = [
        float(np.hypot(entry["ego"][0], entry["ego"][1])) for entry in window_entries
    ]
    timestamps = [float(entry["ts"]) / 1e6 for entry in window_entries]
    track = relative_track(
        yaw=np.asarray(yaws, dtype=np.float64),
        speed=np.asarray(speeds, dtype=np.float64),
        timestamps=np.asarray(timestamps, dtype=np.float64),
    )
    visit_pose = np.asarray(window_entries[0]["pose"][:3], dtype=np.float64)

    if unprojection == "known":
        depth_scale = estimate_road_depth_scale(
            depth,
            confidence,
            known_intrinsic,
            ground_height=ground_height,
        )
        cam_to_world = [
            (
                camera_rotation(float(track[int(window_indices[slot]), 2])),
                np.asarray(
                    [
                        float(track[int(window_indices[slot]), 0]),
                        0.0,
                        float(track[int(window_indices[slot]), 1]),
                    ],
                    dtype=np.float64,
                ),
                known_intrinsic,
                float(depth_scale),
            )
            for slot in range(len(window_indices))
        ]
        similarity = None
    elif unprojection in ("vggt", "hybrid"):
        vggt_centers, vggt_rotations = camera_poses_from_extrinsic(extrinsic)
        known_rotations = np.stack(
            [camera_rotation(float(track[int(index), 2])) for index in window_indices],
            axis=0,
        )
        known_centers = np.stack(
            [
                [
                    float(track[int(index), 0]),
                    0.0,
                    float(track[int(index), 1]),
                ]
                for index in window_indices
            ],
            axis=0,
        )
        depth_scale, rotation, translation = align_similarity(
            vggt_rotations, vggt_centers, known_rotations, known_centers
        )
        if unprojection == "hybrid":
            similarity = None
            cam_to_world = [
                (
                    known_rotations[slot],
                    known_centers[slot],
                    intrinsic_vggt[slot].astype(np.float64),
                    float(depth_scale),
                )
                for slot in range(len(window_indices))
            ]
        else:
            similarity = (depth_scale, rotation, translation)
            cam_to_world = [
                (
                    vggt_rotations[slot],
                    vggt_centers[slot],
                    intrinsic_vggt[slot].astype(np.float64),
                    1.0,
                )
                for slot in range(len(window_indices))
            ]
    else:
        raise ValueError(f"unsupported unprojection: {unprojection}")

    points_list = []
    conf_list = []
    slot_list = []
    pixel_y_list = []
    pixel_x_list = []
    for slot in range(frames):
        py, px, pixel_conf = _sample_pixels(
            depth[slot],
            confidence[slot],
            conf_quantile=conf_quantile,
            max_depth=max_depth,
            point_stride=point_stride,
        )
        if len(py) == 0:
            continue
        rotation, center, intrinsic, depth_multiplier = cam_to_world[slot]
        fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
        ds = depth[slot][py, px].astype(np.float64) * float(depth_multiplier)
        x_cam = (px.astype(np.float64) - cx) * ds / fx
        y_cam = (py.astype(np.float64) - cy) * ds / fy
        z_cam = ds
        camera_points = np.stack([x_cam, y_cam, z_cam], axis=-1)
        local_points = camera_points @ rotation.T + center[None, :]
        if similarity is not None and unprojection == "vggt":
            scale, similarity_rotation, translation = similarity
            local_points = scale * (local_points @ similarity_rotation.T) + translation
        map_points = local_to_map(local_points, visit_pose)
        points_list.append(map_points.astype(np.float32))
        conf_list.append(pixel_conf.astype(np.float32))
        slot_list.append(np.full(len(map_points), slot, dtype=np.int16))
        pixel_y_list.append(py.astype(np.int16))
        pixel_x_list.append(px.astype(np.int16))

    if points_list:
        points = np.concatenate(points_list, axis=0)
        point_conf = np.concatenate(conf_list, axis=0)
        frame_slots = np.concatenate(slot_list, axis=0)
        pixel_y = np.concatenate(pixel_y_list, axis=0)
        pixel_x = np.concatenate(pixel_x_list, axis=0)
    else:
        points = np.zeros((0, 3), dtype=np.float32)
        point_conf = np.zeros((0,), dtype=np.float32)
        frame_slots = np.zeros((0,), dtype=np.int16)
        pixel_y = np.zeros((0,), dtype=np.int16)
        pixel_x = np.zeros((0,), dtype=np.int16)
    return VisitReconstruction(
        points=points,
        point_conf=point_conf,
        frame_slots=frame_slots,
        pixel_y=pixel_y,
        pixel_x=pixel_x,
        sampled_positions=sampled_positions,
        frame_window_indices=window_indices,
        image_shape=(int(height), int(width)),
        total_frames=int(total_frames),
        depth_scale=float(depth_scale),
    )
