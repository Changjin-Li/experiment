"""High-fidelity multi-visit RGB-D surface reconstruction and rendering."""

from __future__ import annotations

import concurrent.futures

import numpy as np

from dcrm.data.clip_index import relative_track
from dcrm.memory3d.alignment import bilinear_indices
from dcrm.memory3d.consensus import area_pool_ratio
from dcrm.memory3d.geometry import camera_intrinsics, camera_rotation, map_to_local
from dcrm.memory3d.geometry import posterior_latent_bins


def all_frame_cameras(
    window_entries: list[dict], frame_indices: list[int]
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Camera ``(first_pose, center, rotation)`` for every clip-grid frame."""
    yaws = np.asarray([float(entry["pose"][2]) for entry in window_entries])
    speeds = np.asarray(
        [
            float(np.hypot(entry["ego"][0], entry["ego"][1]))
            for entry in window_entries
        ]
    )
    timestamps = np.asarray([float(entry["ts"]) / 1e6 for entry in window_entries])
    track = relative_track(yaws, speeds, timestamps)
    first_pose = np.asarray(window_entries[0]["pose"][:3], dtype=np.float64)
    frames = []
    for position in range(len(frame_indices)):
        window_index = int(frame_indices[position])
        row = track[window_index]
        center = np.asarray([row[0], 0.0, row[1]], dtype=np.float64)
        frames.append((first_pose, center, camera_rotation(float(row[2]))))
    return frames


def sample_static_point_colors(
    window_entries: list[dict],
    reconstruction,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample RGB colors for the selected static points of one visit."""
    import cv2

    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return np.zeros((0, 3), dtype=np.uint8), np.zeros((0,), dtype=np.float32)
    height, width = reconstruction.image_shape
    slots = reconstruction.frame_slots[indices].astype(np.int64)
    rows = reconstruction.pixel_y[indices].astype(np.int64)
    columns = reconstruction.pixel_x[indices].astype(np.int64)
    window_indices = reconstruction.frame_window_indices
    needed = sorted({int(window_indices[slot]) for slot in np.unique(slots)})

    def load_one(window_index: int) -> tuple[int, np.ndarray]:
        path = str(window_entries[window_index]["path"])
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_AREA)
        return window_index, image

    images = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(needed))) as pool:
        for window_index, image in pool.map(load_one, needed):
            images[window_index] = image
    colors = np.zeros((len(indices), 3), dtype=np.uint8)
    for slot_value in np.unique(slots):
        slot = int(slot_value)
        selection = slots == slot
        image = images[int(window_indices[slot])]
        colors[selection] = image[rows[selection], columns[selection]]
    weights = reconstruction.point_conf[indices].astype(np.float32)
    return colors, weights


def build_colored_voxel_surface(
    points_map: np.ndarray,
    colors: np.ndarray,
    weights: np.ndarray,
    voxel_size: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate weighted RGB-D points into a colored surface voxel grid."""
    points = np.asarray(points_map, dtype=np.float64).reshape(-1, 3)
    color_array = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
    weight_array = np.clip(np.asarray(weights, dtype=np.float64), 1e-4, None)
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    keys = np.floor(points / max(float(voxel_size), 1e-4)).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    weight_sum = np.bincount(inverse, weights=weight_array, minlength=len(unique_keys))
    centroids = np.zeros((len(unique_keys), 3), dtype=np.float64)
    for axis in range(3):
        centroids[:, axis] = np.bincount(
            inverse,
            weights=points[:, axis] * weight_array,
            minlength=len(unique_keys),
        ) / np.maximum(weight_sum, 1e-8)
    mean_colors = np.zeros((len(unique_keys), 3), dtype=np.float64)
    for channel in range(3):
        mean_colors[:, channel] = np.bincount(
            inverse,
            weights=color_array[:, channel] * weight_array,
            minlength=len(unique_keys),
        ) / np.maximum(weight_sum, 1e-8)
    return centroids.astype(np.float32), np.clip(mean_colors, 0, 255).astype(np.uint8)


def render_colored_surface(
    points_map: np.ndarray,
    colors: np.ndarray,
    camera_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    image_size: tuple[int, int],
    intrinsics: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Z-buffer render a colored 3D surface into the given camera frames."""
    points = np.asarray(points_map, dtype=np.float64)
    color_array = np.asarray(colors, dtype=np.uint8)
    image_h, image_w = int(image_size[0]), int(image_size[1])
    intrinsic = (
        camera_intrinsics(image_w, image_h)
        if intrinsics is None
        else np.asarray(intrinsics, dtype=np.float64)
    )
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    frames = np.zeros((len(camera_frames), image_h, image_w, 3), dtype=np.uint8)
    masks = np.zeros((len(camera_frames), image_h, image_w), dtype=bool)
    if len(points) == 0:
        return frames, masks
    for slot, (first_pose, center, rotation) in enumerate(camera_frames):
        local = map_to_local(points, first_pose)
        camera_points = (local - center[None, :]) @ rotation
        depth = camera_points[:, 2]
        front = depth > 0.1
        if not np.any(front):
            continue
        front_indices = np.flatnonzero(front)
        cam = camera_points[front]
        depth_front = depth[front]
        u = fx * cam[:, 0] / depth_front + cx
        v = fy * cam[:, 1] / depth_front + cy
        inside = (u >= 0.0) & (u < image_w) & (v >= 0.0) & (v < image_h)
        if not np.any(inside):
            continue
        chosen = front_indices[inside]
        ui = np.clip(u[inside].astype(np.int64), 0, image_w - 1)
        vi = np.clip(v[inside].astype(np.int64), 0, image_h - 1)
        depth_inside = depth_front[inside]
        order = np.argsort(-depth_inside)
        linear = vi[order] * image_w + ui[order]
        flat_colors = frames[slot].reshape(-1, 3)
        flat_mask = masks[slot].reshape(-1)
        flat_colors[linear] = color_array[chosen[order]]
        flat_mask[linear] = True
    return frames, masks


def _downsample_image_mask(
    image: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    pad_h = height % 2
    pad_w = width % 2
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)))
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)))
    height, width = mask.shape
    image = image.reshape(height // 2, 2, width // 2, 2, 3)
    mask_f = mask.astype(np.float64).reshape(height // 2, 2, width // 2, 2)
    count = mask_f.sum(axis=(1, 3))
    color = (
        (image * mask_f[..., None]).sum(axis=(1, 3))
        / np.maximum(count[..., None], 1e-8)
    )
    return color, count > 0


def _upsample_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    return np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)[:height, :width]


def fill_render_holes(
    frames: np.ndarray, masks: np.ndarray, levels: int = 5
) -> np.ndarray:
    """Fill unpainted RGB pixels with a multi-resolution pyramid fill."""
    output = frames.copy()
    for slot in range(frames.shape[0]):
        image = frames[slot].astype(np.float64)
        mask = masks[slot].copy()
        if not np.any(mask):
            continue
        if bool(mask.all()):
            continue
        pyramid = [(image, mask)]
        for _ in range(levels):
            if bool(mask.all()) or min(mask.shape) < 4:
                break
            image, mask = _downsample_image_mask(image, mask)
            if not np.any(mask):
                break
            pyramid.append((image, mask))
        current_image, current_mask = pyramid[-1]
        if np.any(current_mask):
            mean = current_image[current_mask].mean(axis=0)
        else:
            mean = np.full(3, 128.0)
        current_image = np.where(current_mask[..., None], current_image, mean[None, None, :])
        for image, mask in reversed(pyramid[:-1]):
            height, width = mask.shape
            upsampled = _upsample_nearest(current_image, height, width)
            current_image = np.where(mask[..., None], image, upsampled)
        output[slot] = np.clip(current_image, 0, 255).astype(np.uint8)
    return output


def resize_frames_bilinear(
    frames: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """Bilinearly resize ``[T, H, W, 3]`` uint8 frames to ``target_size``."""
    target_h, target_w = int(target_size[0]), int(target_size[1])
    source_h, source_w = frames.shape[1], frames.shape[2]
    if (source_h, source_w) == (target_h, target_w):
        return frames
    row_pos = (np.arange(target_h) + 0.5) * source_h / target_h - 0.5
    column_pos = (np.arange(target_w) + 0.5) * source_w / target_w - 0.5
    y0c, y1c, x0c, x1c, wy, wx = bilinear_indices(
        row_pos[:, None], column_pos[None, :], source_h, source_w
    )
    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx
    resized = np.zeros((frames.shape[0], target_h, target_w, 3), dtype=np.float64)
    data = frames.astype(np.float64)
    for channel in range(3):
        resized[..., channel] = (
            data[:, y0c, x0c, channel] * w00
            + data[:, y0c, x1c, channel] * w01
            + data[:, y1c, x0c, channel] * w10
            + data[:, y1c, x1c, channel] * w11
        )
    return np.clip(resized, 0, 255).astype(np.uint8)


def encode_rgb_frames(vae, frames: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Encode nine rendered RGB uint8 frames with the frozen Wan VAE."""
    import torch

    tensors = [
        torch.from_numpy(frame).permute(2, 0, 1).float() / 127.5 - 1.0
        for frame in frames
    ]
    video = torch.stack(tensors, dim=1).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        latent = vae.encode([video], device=str(device))[0].float().cpu().numpy()
    return latent.astype(np.float32)


def pool_frame_masks_to_latent(
    masks: np.ndarray, latent_shape: tuple[int, int, int]
) -> np.ndarray:
    """Pool per-frame binary render masks into ``[T, h_lat, w_lat]`` coverage."""
    latent_frames, latent_h, latent_w = (int(value) for value in latent_shape)
    frame_count = int(masks.shape[0])
    frame_maps = np.zeros((frame_count, latent_h, latent_w), dtype=np.float32)
    ones = np.ones(masks.shape[1:], dtype=np.float64)
    for frame_index in range(frame_count):
        frame_maps[frame_index] = area_pool_ratio(
            masks[frame_index].astype(np.float64), ones, (latent_h, latent_w)
        )
    bins = posterior_latent_bins(
        frame_count, latent_frames, list(range(frame_count))
    )
    coverage = np.zeros((latent_frames, latent_h, latent_w), dtype=np.float32)
    for latent_index in range(latent_frames):
        assigned = bins.get(latent_index, [])
        if assigned:
            coverage[latent_index] = np.mean(frame_maps[assigned], axis=0)
        else:
            coverage[latent_index] = np.mean(frame_maps, axis=0)
    return np.clip(coverage, 0.0, 1.0).astype(np.float32)
