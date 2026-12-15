"""Prototype: fuse multiple remembered visits of a place into a static 3D memory.

Existing video-side memory uses one remembered visit per place, so dynamic
objects in that visit can leak into the rollout and other visits only enter
through the place signature.  This experiment uses VGGT (frozen, pretrained) to
reconstruct a metric static scene from several trainval visits of the place:

1. each memory visit contributes a few sampled frames; VGGT predicts depth maps,
   cameras and confidence in the VGGT world frame;
2. the VGGT world frame is aligned to the metric ego frame of the visit with a
   similarity transform fitted to the known ego camera trajectory (we know the
   ego motion from the clip index, so VGGT only supplies geometry);
3. all visits are moved into the target's current ego frame (known map poses),
   depth-confidence filtered and fused by a 3D voxel consensus: a voxel is kept
   only if it is observed by at least ``min_visits`` distinct visits, which
   removes one-off dynamics and parked objects present in only one visit;
4. the static point cloud is splat-rendered along the target's planned
   trajectory into a 9-frame memory clip, encoded with the frozen Wan VAE, and
   written as a memory bank compatible with ``scripts/eval_schema_init.py``.

This is the 56-place test-pair prototype selected for the first comparison.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

from dcrm.data.clip_index import clip_entries, clip_track, load_index
from dcrm.experiments.video_memory import _split_scene_token, build_vae, save_npz
from dcrm.paths import (
    RFWM_CACHE_ROOT,
    RFWM_DATA,
    SIMWAM_ROOT,
    clip_index_path,
    place_index_path,
)
from dcrm.rfwm.injection.geometry import camera_intrinsics

FRAME_SIZE = (384, 672)  # (height, width) used by the Wan VAE / evaluator


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def camera_rotation(yaw: float) -> np.ndarray:
    """Camera-to-local-world rotation for an ego yaw in ``clip_track`` convention.

    Local world axes: X right, Y down, Z forward.  At yaw=0 the camera axes are
    the world axes; positive yaw turns left (forward rotates toward -X).
    """
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array(
        [
            [c, 0.0, -s],
            [0.0, 1.0, 0.0],
            [s, 0.0, c],
        ],
        dtype=np.float64,
    )


def local_to_map(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Move local ``(x right, y down, z forward)`` points to global map coords."""
    x, y, yaw = (float(v) for v in pose[:3])
    xr, yd, zf = points[:, 0], points[:, 1], points[:, 2]
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    map_x = x + xr * s + zf * c
    map_y = y - xr * c + zf * s
    return np.stack([map_x, map_y, yd], axis=1)


def map_to_local(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Inverse of :func:`local_to_map` for the target ego pose."""
    x, y, yaw = (float(v) for v in pose[:3])
    dx = points[:, 0] - x
    dy = points[:, 1] - y
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    xr = dx * s - dy * c
    zf = dx * c + dy * s
    return np.stack([xr, points[:, 2], zf], axis=1)


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation ``R`` minimizing ``||R a_i - b_i||`` over a batch of 3x3 frames."""
    m = np.zeros((3, 3), dtype=np.float64)
    for a_i, b_i in zip(a, b):
        m += b_i @ a_i.T
    u, _, vt = np.linalg.svd(m)
    d = np.ones(3, dtype=np.float64)
    d[2] = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag(d) @ vt


def align_similarity(
    vggt_rotations: np.ndarray,
    vggt_centers: np.ndarray,
    known_rotations: np.ndarray,
    known_centers: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity ``p -> s R p + t`` mapping VGGT world to known local world."""
    rotation = kabsch(vggt_rotations, known_rotations)
    aligned = vggt_centers @ rotation.T
    da = aligned - aligned.mean(axis=0)
    dk = known_centers - known_centers.mean(axis=0)
    denom = float(np.sum(da * da))
    scale = float(np.sum(dk * da) / denom) if denom > 1e-12 else 1.0
    scale = max(scale, 1e-4)
    translation = known_centers.mean(axis=0) - scale * aligned.mean(axis=0)
    return scale, rotation, translation


def unproject_depth(
    depth: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return world points ``[S,H,W,3]`` and camera centers/rotations."""
    frames = depth.shape[0]
    world_points = []
    centers = []
    rotations = []
    for index in range(frames):
        d = depth[index]
        r_w2c = extrinsic[index, :, :3].astype(np.float64)
        t_w2c = extrinsic[index, :, 3].astype(np.float64)
        r_c2w = r_w2c.T
        center = -r_c2w @ t_w2c
        k = intrinsic[index].astype(np.float64)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        h, w = d.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        x_cam = (u - cx) * d / fx
        y_cam = (v - cy) * d / fy
        z_cam = d
        cam = np.stack([x_cam, y_cam, z_cam], axis=-1).astype(np.float64)
        world = cam @ r_w2c + center  # p_world_row = p_cam_row @ R_w2c + C
        world_points.append(world)
        centers.append(center)
        rotations.append(r_c2w)
    return (
        np.stack(world_points, axis=0).astype(np.float32),
        np.stack(centers, axis=0),
        np.stack(rotations, axis=0),
    )


def camera_poses_from_extrinsic(extrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera centers and camera-to-world rotations from ``[S,3,4]`` extrinsics."""
    centers, rotations = [], []
    for index in range(extrinsic.shape[0]):
        r_w2c = extrinsic[index, :, :3].astype(np.float64)
        t_w2c = extrinsic[index, :, 3].astype(np.float64)
        r_c2w = r_w2c.T
        centers.append(-r_c2w @ t_w2c)
        rotations.append(r_c2w)
    return np.stack(centers, axis=0), np.stack(rotations, axis=0)


def sample_visit_points(
    predictions: dict,
    images: torch.Tensor,
    stride: int,
    conf_quantile: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter and subsample one visit's VGGT predictions into colored points."""
    depth = predictions["depth"][0, ..., 0].float().cpu().numpy()
    conf = predictions["depth_conf"][0].float().cpu().numpy()
    extrinsic = predictions["extrinsic"][0].float().cpu().numpy()
    intrinsic = predictions["intrinsic"][0].float().cpu().numpy()
    points_world, centers, rotations = unproject_depth(depth, extrinsic, intrinsic)

    colors = images.permute(0, 2, 3, 1).float().cpu().numpy()  # [S,H,W,3], 0..1
    colors = np.clip(colors * 255.0, 0, 255).astype(np.uint8)

    points_list, colors_list = [], []
    for index in range(depth.shape[0]):
        d = depth[index]
        c = conf[index]
        valid = np.isfinite(d) & (d > 0.05) & np.isfinite(c)
        if not np.any(valid):
            continue
        if conf_quantile > 0:
            threshold = float(np.quantile(c[valid], conf_quantile))
            valid &= c >= threshold
        h, w = d.shape
        ys = np.arange(0, h, stride)
        xs = np.arange(0, w, stride)
        grid = valid[np.ix_(ys, xs)]
        if not np.any(grid):
            continue
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        vv = yy[grid]
        uu = xx[grid]
        points_list.append(points_world[index][vv, uu])
        colors_list.append(colors[index][vv, uu])
    if not points_list:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    return (
        np.concatenate(points_list, axis=0),
        np.concatenate(colors_list, axis=0),
    )


def sample_visit_points_known(
    predictions: dict,
    images: torch.Tensor,
    track: np.ndarray,
    frame_indices: list[int],
    stride: int,
    conf_quantile: float,
    ground_height: float = 1.7,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Unproject VGGT depth with known ego poses/intrinsics and a road-plane scale."""
    depth = predictions["depth"][0, ..., 0].float().cpu().numpy()
    conf = predictions["depth_conf"][0].float().cpu().numpy()
    h, w = depth.shape[1], depth.shape[2]
    base = camera_intrinsics(FRAME_SIZE[1], FRAME_SIZE[0])
    k = base.copy()
    k[0, :] *= w / FRAME_SIZE[1]
    k[1, :] *= h / FRAME_SIZE[0]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]

    colors = images.permute(0, 2, 3, 1).float().cpu().numpy()
    colors = np.clip(colors * 255.0, 0, 255).astype(np.uint8)

    # Estimate the metric scale of VGGT's relative depth on the road plane:
    # a pixel at row v looking at the flat road has metric depth
    # ground_height * fy / (v - cy).
    ratios = []
    ys = np.arange(int(0.72 * h), min(int(0.99 * h), h))
    xs = np.arange(int(0.20 * w), int(0.80 * w))
    vv, uu = np.meshgrid(ys, xs, indexing="ij")
    expected = ground_height * fy / np.maximum(vv.astype(np.float64) - cy, 1.0)
    for index in range(depth.shape[0]):
        d = depth[index][vv, uu]
        c = conf[index][vv, uu]
        valid = np.isfinite(d) & (d > 0.05) & np.isfinite(c)
        if np.any(valid):
            ratios.append(np.median(expected[valid] / d[valid]))
    scale = float(np.median(ratios)) if ratios else 1.0
    if not np.isfinite(scale) or scale <= 1e-4:
        scale = 1.0

    points_list, colors_list = [], []
    for local_index, track_index in enumerate(frame_indices):
        d = depth[local_index]
        c = conf[local_index]
        valid = np.isfinite(d) & (d > 0.05) & np.isfinite(c)
        if conf_quantile > 0 and np.any(valid):
            threshold = float(np.quantile(c[valid], conf_quantile))
            valid &= c >= threshold
        sample_ys = np.arange(0, h, stride)
        sample_xs = np.arange(0, w, stride)
        grid = valid[np.ix_(sample_ys, sample_xs)]
        if not np.any(grid):
            continue
        yy, xx = np.meshgrid(sample_ys, sample_xs, indexing="ij")
        vv = yy[grid]
        uu = xx[grid]
        ds = d[vv, uu].astype(np.float64) * scale
        x_cam = (uu.astype(np.float64) - cx) * ds / fx
        y_cam = (vv.astype(np.float64) - cy) * ds / fy
        z_cam = ds
        cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
        rotation = camera_rotation(float(track[track_index, 2]))
        center = np.array([track[track_index, 0], 0.0, track[track_index, 1]])
        world = cam @ rotation.T + center
        points_list.append(world.astype(np.float32))
        colors_list.append(colors[local_index][vv, uu])
    if not points_list:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), scale
    return (
        np.concatenate(points_list, axis=0).astype(np.float32),
        np.concatenate(colors_list, axis=0),
        scale,
    )


def reconstruct_visit(
    model,
    device: str,
    frame_paths: list[str],
    track: np.ndarray,
    frame_indices: list[int],
    stride: int,
    conf_quantile: float,
    unprojection: str = "known",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run VGGT on sampled frames of one visit and align to its known ego frame."""
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    selected_paths = [frame_paths[i] for i in frame_indices]
    images = load_and_preprocess_images(selected_paths, mode="crop")
    input_tensor = images[None].to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        predictions = model(input_tensor)
    predictions["extrinsic"], predictions["intrinsic"] = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    if unprojection == "known":
        points, colors, scale = sample_visit_points_known(
            predictions, images, track, frame_indices, stride, conf_quantile
        )
        del predictions, input_tensor, images
        torch.cuda.empty_cache()
        return points, colors, np.zeros((0, 3)), np.array([scale])

    points, colors = sample_visit_points(predictions, images, stride, conf_quantile)
    depth = predictions["depth"][0, ..., 0].float().cpu().numpy()
    extrinsic = predictions["extrinsic"][0].float().cpu().numpy()
    del predictions, input_tensor, images
    torch.cuda.empty_cache()

    vggt_centers, vggt_rotations = camera_poses_from_extrinsic(extrinsic)
    known_rotations = np.stack(
        [camera_rotation(float(track[i, 2])) for i in frame_indices], axis=0
    )
    known_centers = np.stack(
        [[track[i, 0], 0.0, track[i, 1]] for i in frame_indices], axis=0
    )
    scale, rotation, translation = align_similarity(
        vggt_rotations, vggt_centers, known_rotations, known_centers
    )
    aligned = scale * (points.astype(np.float64) @ rotation.T) + translation
    return aligned.astype(np.float32), colors, vggt_centers, np.array([scale])


def fuse_voxel_consensus(
    points: list[np.ndarray],
    colors: list[np.ndarray],
    visit_ids: list[np.ndarray],
    voxel_size: float,
    min_visits: int,
    max_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Keep points in voxels observed by at least ``min_visits`` distinct visits."""
    if not points:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), {}
    pts = np.concatenate(points, axis=0).astype(np.float64)
    cols = np.concatenate(colors, axis=0)
    vids = np.concatenate(visit_ids, axis=0).astype(np.int64)
    raw_points = int(len(pts))
    # keep a forward/around bounding region in the target frame
    d2 = pts[:, 0] ** 2 + pts[:, 2] ** 2
    valid = (
        np.isfinite(pts).all(axis=1)
        & (pts[:, 2] > -10.0)
        & (pts[:, 2] < 100.0)
        & (np.abs(pts[:, 0]) < 50.0)
        & (np.abs(pts[:, 1]) < 20.0)
        & (d2 < 100.0**2)
    )
    pts, cols, vids = pts[valid], cols[valid], vids[valid]
    if len(pts) == 0:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.uint8),
            {"raw_points": raw_points},
        )
    keys = np.floor(pts / voxel_size).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    visit_count = int(vids.max()) + 1 if len(vids) else 1
    pair_keys = inverse.astype(np.int64) * max(visit_count, 1) + vids
    unique_pairs = np.unique(pair_keys)
    voxel_ids = unique_pairs // max(visit_count, 1)
    counts = np.bincount(voxel_ids, minlength=len(uniq))
    keep_voxels = counts >= max(int(min_visits), 1)
    keep = keep_voxels[inverse]
    pts, cols = pts[keep], cols[keep]
    stats = {
        "raw_points": raw_points,
        "kept_points": int(len(pts)),
        "voxels": int(len(uniq)),
        "kept_voxels": int(keep_voxels.sum()),
    }
    if len(pts) > max_points:
        chosen = rng.choice(len(pts), size=max_points, replace=False)
        pts, cols = pts[chosen], cols[chosen]
        stats["subsampled_points"] = int(len(pts))
    return pts.astype(np.float32), cols, stats


def render_clip_masked(
    points: np.ndarray,
    colors: np.ndarray,
    track: np.ndarray,
    intrinsics: np.ndarray,
    size: tuple[int, int] = FRAME_SIZE,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Splat one visit's cloud along the target track, returning frames and masks."""
    height, width = size
    fx, fy, cx, cy = (
        float(intrinsics[0, 0]),
        float(intrinsics[1, 1]),
        float(intrinsics[0, 2]),
        float(intrinsics[1, 2]),
    )
    frames, masks = [], []
    for frame_index in range(len(track)):
        xr, zf, yaw = (float(v) for v in track[frame_index, :3])
        center = np.array([xr, 0.0, zf], dtype=np.float64)
        rotation = camera_rotation(yaw)
        cam = (points.astype(np.float64) - center) @ rotation
        z = cam[:, 2]
        valid = z > 0.2
        color_buf = np.zeros((height * width, 3), dtype=np.uint8)
        mask_buf = np.zeros(height * width, dtype=bool)
        if np.any(valid):
            u = fx * cam[valid, 0] / z[valid] + cx
            v = fy * cam[valid, 1] / z[valid] + cy
            ui = np.round(u).astype(np.int64)
            vi = np.round(v).astype(np.int64)
            inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
            idx = vi[inside] * width + ui[inside]
            zk = z[valid][inside]
            ck = colors[valid][inside]
            order = np.argsort(-zk)
            idx, ck = idx[order], ck[order]
            color_buf[idx] = ck
            mask_buf[idx] = True
        frames.append(color_buf.reshape(height, width, 3))
        masks.append(mask_buf.reshape(height, width))
    return frames, masks


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (FRAME_SIZE[1], FRAME_SIZE[0]), interpolation=cv2.INTER_AREA)


def match_color_to_target(colors: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-channel moment matching of one visit's point colors to the target frame."""
    source = colors.astype(np.float32)
    target_float = target.astype(np.float32)
    source_mean = source.mean(axis=0, keepdims=True)
    source_std = source.std(axis=0, keepdims=True).clip(min=1e-3)
    target_mean = target_float.reshape(-1, 3).mean(axis=0, keepdims=True)
    target_std = target_float.reshape(-1, 3).std(axis=0, keepdims=True).clip(min=1e-3)
    matched = (source - source_mean) / source_std * target_std + target_mean
    return np.clip(matched, 0, 255).astype(np.uint8)


def fuse_rendered_views(
    visit_frames: list[tuple[list[np.ndarray], list[np.ndarray]]],
    target_frame: np.ndarray,
    min_coverage: int = 1,
) -> tuple[list[np.ndarray], float]:
    """Robustly combine per-visit rendered frames in target view space.

    Dynamic objects are inconsistent across visits and are rejected by the
    per-pixel median; pixels never observed by any visit are filled by nearest
    observed color.  The conditioning frame (t=0) is the real target image.
    """
    from scipy import ndimage

    count = len(visit_frames)
    frames = [target_frame]
    coverages = []
    for frame_index in range(1, 9):
        stack = np.stack(
            [visit_frames[v][0][frame_index] for v in range(count)], axis=0
        ).astype(np.float32)
        masks = np.stack(
            [visit_frames[v][1][frame_index] for v in range(count)], axis=0
        )
        coverages.append(float(masks.mean()))
        values = stack.copy()
        values[~masks] = np.nan
        valid_count = masks.sum(axis=0)
        valid = valid_count >= max(int(min_coverage), 1)
        observed = valid_count > 0
        if count >= 3:
            merged = np.nanmedian(values, axis=0)
        else:
            merged = np.nanmean(values, axis=0)
        image = np.where(observed[..., None], np.nan_to_num(merged), 0.0)
        image = np.clip(image, 0, 255).astype(np.uint8)
        if not np.all(observed):
            nearest = ndimage.distance_transform_edt(
                ~observed, return_distances=False, return_indices=True
            )
            image = image[nearest[0], nearest[1]]
        frames.append(image)
    return frames, float(np.mean(coverages)) if coverages else 0.0


def encode_frames(
    latents_vae, frames: list[np.ndarray], device: str
) -> tuple[np.ndarray, np.ndarray]:
    """Encode 9 rendered RGB uint8 frames with the frozen Wan VAE."""
    tensors = [
        torch.from_numpy(frame).permute(2, 0, 1).float() / 127.5 - 1.0 for frame in frames
    ]
    video = torch.stack(tensors, dim=1).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        latent = latents_vae.encode([video], device=str(device))[0].float()
    latents = latent.cpu().numpy().astype(np.float16)
    signature = _split_scene_token(latent)
    return latents, signature


def load_vggt(vggt_root: str, checkpoint: str, device: str):
    if vggt_root not in sys.path:
        sys.path.insert(0, vggt_root)
    from vggt.models.vggt import VGGT

    model = VGGT()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pairs", default=os.path.join(RFWM_DATA, "schema_pairs_test_mem-trainval.json")
    )
    parser.add_argument("--memory-places", default=place_index_path("trainval"))
    parser.add_argument("--memory-index", default=clip_index_path("trainval"))
    parser.add_argument("--target-index", default=clip_index_path("test"))
    parser.add_argument(
        "--plan-tracks", default=os.path.join(RFWM_DATA, "plan_tracks_test.json")
    )
    parser.add_argument("--vggt-root", default=os.path.join(SIMWAM_ROOT, "..", "VGGT"))
    parser.add_argument(
        "--vggt-checkpoint",
        default=os.path.join(RFWM_CACHE_ROOT, "vggt_ckpt", "model.pt"),
    )
    parser.add_argument(
        "--out-bank", default=os.path.join(RFWM_CACHE_ROOT, "schema_bank_static_memory_test")
    )
    parser.add_argument(
        "--out-pairs", default=os.path.join(RFWM_DATA, "schema_pairs_test_static_memory.json")
    )
    parser.add_argument("--max-visits", type=int, default=6)
    parser.add_argument("--vggt-frames", type=int, default=5)
    parser.add_argument("--min-coverage", type=int, default=1)
    parser.add_argument("--color-match", type=int, default=1)
    parser.add_argument(
        "--unprojection", choices=("known", "vggt"), default="known"
    )
    parser.add_argument("--point-stride", type=int, default=1)
    parser.add_argument("--conf-quantile", type=float, default=0.5)
    parser.add_argument("--track", choices=("plan", "true"), default="plan")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-previews", type=int, default=3)
    parser.add_argument("--smooth-sigma", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out_bank, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    with open(args.pairs, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload["records"]
    if args.limit:
        records = records[: args.limit]
    with open(args.memory_places, "r", encoding="utf-8") as handle:
        places = json.load(handle)["places"]
    memory_raw, memory_positions = load_index(args.memory_index)
    target_raw, target_positions = load_index(args.target_index)
    plan_tracks = {}
    if os.path.exists(args.plan_tracks):
        with open(args.plan_tracks, "r", encoding="utf-8") as handle:
            plan_tracks = {row["token"]: row for row in json.load(handle)["records"]}
    log(f"records={len(records)} vggt_root={args.vggt_root}")

    model = load_vggt(args.vggt_root, args.vggt_checkpoint, args.device)
    vae = build_vae(args.device)
    intrinsics = camera_intrinsics(FRAME_SIZE[1], FRAME_SIZE[0])
    log("VGGT and VAE ready")

    out_records = []
    started = time.time()
    for number, record in enumerate(records):
        token = record["target"]["token"]
        place = record["place"]
        out_path = os.path.join(args.out_bank, f"{token}_s1.npz")
        meta_path = os.path.join(args.out_bank, f"{token}_meta.json")
        if os.path.exists(out_path) and os.path.exists(meta_path):
            new_record = dict(record)
            new_record["memory"] = {"log": "static", "token": token, "path": out_path}
            with open(meta_path, encoding="utf-8") as handle:
                new_record["static_source"] = json.load(handle)
            out_records.append(new_record)
            log(f"[{number + 1}/{len(records)}] {token} cached")
            continue
        target_entries = clip_entries(
            target_raw,
            target_positions,
            record["target"]["log"],
            token,
            9,
        )
        target_track = clip_track(target_entries)
        if token in plan_tracks:
            plan_key = "track" if args.track == "plan" else "true_track"
            if plan_key in plan_tracks[token]:
                target_track = np.asarray(plan_tracks[token][plan_key], dtype=np.float64)
        target_pose = np.asarray(target_entries[0]["pose"], dtype=np.float64)

        visits = []
        for visit in places[place]["visits"]:
            key = (visit["log"], str(visit["token"]))
            if key not in memory_positions:
                continue
            k = memory_positions[key]
            if k + 9 > len(memory_raw[key[0]]):
                continue
            entries = clip_entries(memory_raw, memory_positions, key[0], key[1], 9)
            visits.append((key, entries))
            if len(visits) >= args.max_visits:
                break

        frame_indices = (
            np.linspace(0, 8, args.vggt_frames).round().astype(int).tolist()
        )
        target_image = read_rgb(target_entries[0]["path"])
        visit_renders = []
        scales = []
        points_total = 0
        for key, entries in visits:
            paths = [entry["path"] for entry in entries]
            visit_track = clip_track(entries)
            try:
                points, colors, _, scale = reconstruct_visit(
                    model,
                    args.device,
                    paths,
                    visit_track,
                    frame_indices,
                    args.point_stride,
                    args.conf_quantile,
                    args.unprojection,
                )
            except Exception as error:
                log(f"visit failed {key}: {error}")
                continue
            if len(points) == 0:
                continue
            visit_pose = np.asarray(entries[0]["pose"], dtype=np.float64)
            map_points = local_to_map(points.astype(np.float64), visit_pose)
            target_points = map_to_local(map_points, target_pose).astype(np.float32)
            if args.color_match:
                colors = match_color_to_target(colors, target_image)
            frames_v, masks_v = render_clip_masked(
                target_points, colors, target_track, intrinsics
            )
            visit_renders.append((frames_v, masks_v))
            points_total += len(points)
            scales.append(float(scale[0]))

        if visit_renders:
            frames, coverage = fuse_rendered_views(
                visit_renders, target_image, args.min_coverage
            )
        else:
            frames = [target_image] + [
                np.full((FRAME_SIZE[0], FRAME_SIZE[1], 3), 128, np.uint8)
            ] * 8
            coverage = 0.0
        if args.smooth_sigma > 0:
            frames = [frames[0]] + [
                cv2.GaussianBlur(frame, (0, 0), args.smooth_sigma)
                for frame in frames[1:]
            ]
        log(
            f"[{number + 1}/{len(records)}] {token} visits={len(visit_renders)} "
            f"points={points_total} coverage={coverage:.3f} "
            f"scale={np.mean(scales) if scales else 0:.2f}"
        )
        if number < args.save_previews:
            preview_dir = os.path.join(args.out_bank, "previews")
            os.makedirs(preview_dir, exist_ok=True)
            strip = np.concatenate(frames, axis=1)
            Image.fromarray(strip).save(os.path.join(preview_dir, f"{token}.png"))

        latents, signature = encode_frames(vae, frames, args.device)
        save_npz(out_path, latents, signature)
        new_record = dict(record)
        new_record["memory"] = {"log": "static", "token": token, "path": out_path}
        new_record["static_source"] = {
            "visits": [[key[0], key[1]] for key, _ in visits],
            "color_match": bool(args.color_match),
            "points": int(points_total),
            "coverage": round(float(coverage), 4),
            "visits_used": int(len(visit_renders)),
        }
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(new_record["static_source"], handle)
        out_records.append(new_record)

    out_payload = dict(payload)
    out_payload["records"] = out_records
    out_payload["static_memory"] = {
        "config": vars(args),
        "n_pairs": len(out_records),
        "mean_points": float(
            np.mean([record["static_source"]["points"] for record in out_records])
        ),
        "mean_coverage": float(
            np.mean([record["static_source"]["coverage"] for record in out_records])
        ),
    }
    with open(args.out_pairs, "w", encoding="utf-8") as handle:
        json.dump(out_payload, handle)
    log(
        f"done {len(out_records)} pairs in {time.time() - started:.0f}s -> {args.out_pairs}"
    )


if __name__ == "__main__":
    main()
