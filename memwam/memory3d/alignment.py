"""Camera trajectory helpers shared by 3D memory reconstruction."""

from __future__ import annotations

import numpy as np

from memwam.data.clip_index import relative_track
from memwam.memory.segments import extract_visit
from memwam.memory3d.geometry import camera_rotation


def latent_progress_positions(total_frames: int, latent_frames: int) -> list[int]:
    """Representative clip positions for each VAE latent temporal slot."""
    if latent_frames <= 1:
        return [0]
    stride = (float(total_frames) - 1.0) / float(latent_frames - 1)
    positions = [0]
    for index in range(1, latent_frames):
        value = 1.0 + (float(index) - 0.5) * stride
        positions.append(int(round(value)))
    return [max(0, min(int(total_frames) - 1, int(value))) for value in positions]


def visit_camera_frames(
    window_entries: list[dict],
    frame_indices: list[int],
    total_frames: int,
    latent_frames: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Camera ``(first_pose, center, rotation)`` for each latent temporal slot."""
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
    for position in latent_progress_positions(total_frames, latent_frames):
        window_index = int(frame_indices[position])
        row = track[window_index]
        center = np.asarray([row[0], 0.0, row[1]], dtype=np.float64)
        frames.append((first_pose, center, camera_rotation(float(row[2]))))
    return frames


def slot_camera_frames(
    window_entries: list[dict],
    window_indices: list[int],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Camera ``(first_pose, center, rotation)`` for each sampled VGGT frame."""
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
    for index in window_indices:
        row = track[int(index)]
        center = np.asarray([row[0], 0.0, row[1]], dtype=np.float64)
        frames.append((first_pose, center, camera_rotation(float(row[2]))))
    return frames


def resolve_prototype_camera(
    prototype: dict,
    raw_index: dict,
    positions: dict,
    *,
    frames: int,
    frame_dt: float,
    segment_length_m: float,
    min_progress_coverage: float,
) -> tuple[list[dict], list[int]] | None:
    """Recover the source visit's window entries and frame-index mapping."""
    source = prototype.get("source") or {}
    log_name = str(source.get("log", ""))
    token = str(source.get("token", ""))
    key = (log_name, token)
    if not log_name or not token or key not in positions:
        return None
    entries = raw_index.get(log_name)
    if entries is None:
        return None
    start = int(positions[key])
    if start + int(frames) > len(entries):
        return None
    visit = extract_visit(
        entries,
        start,
        frames=int(frames),
        frame_dt=float(frame_dt),
        segment_length_m=float(segment_length_m),
        min_progress_coverage=float(min_progress_coverage),
    )
    if visit is None:
        return None
    return entries[start : start + int(frames)], [int(v) for v in visit["frame_indices"]]
