"""Slice clips out of the per-log clip index and give them an ego track.

``scripts/build/build_clip_index.py`` writes one entry per decoded frame of every log;
a clip is ``count`` consecutive entries starting at one ``(log, token)`` anchor.
Keeping that addressing here means dataset tools read an index the same way
instead of re-deriving the offsets.
"""

from __future__ import annotations

import json
import math

import numpy as np


def load_index(path: str) -> tuple[dict, dict]:
    """Return ``{log: [frame, ...]}`` and ``{(log, token): position}``."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    positions = {}
    for log_name, entries in raw.items():
        for k, entry in enumerate(entries):
            positions[(log_name, str(entry["token"]))] = k
    return raw, positions


def clip_entries(
    raw: dict, positions: dict, log_name: str, token: str, count: int
) -> list[dict]:
    """``count`` consecutive index frames starting at ``(log_name, token)``."""
    k = positions[(log_name, str(token))]
    entries = raw[log_name][k : k + count]
    if len(entries) < count:
        raise IndexError(f"clip {log_name}/{token} has only {len(entries)} frames")
    return entries


def relative_track(
    yaw: np.ndarray, speed: np.ndarray, timestamps: np.ndarray
) -> np.ndarray:
    """Track ``[x right, z forward, yaw]`` relative to the first frame.

    Positions come from integrating the speed along the heading rather than from
    differencing the poses: ego poses are float32 on a global grid of ~4e6 m, so
    a difference carries ~0.5 m of quantisation, while speed and heading are
    small numbers and stay precise.
    """
    yaw = np.asarray(yaw, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    track = np.zeros((len(yaw), 3), dtype=np.float64)
    for j in range(1, len(yaw)):
        dt = timestamps[j] - timestamps[j - 1]
        dyaw = math.atan2(math.sin(yaw[j] - yaw[j - 1]), math.cos(yaw[j] - yaw[j - 1]))
        mid = track[j - 1, 2] + 0.5 * dyaw
        step = 0.5 * (speed[j - 1] + speed[j]) * dt
        track[j, 0] = track[j - 1, 0] - step * math.sin(mid)
        track[j, 1] = track[j - 1, 1] + step * math.cos(mid)
        track[j, 2] = track[j - 1, 2] + dyaw
    return track


def clip_track(entries: list[dict]) -> np.ndarray:
    """Ego track ``[x right, z forward, yaw]`` of one clip, first frame at the origin."""
    return relative_track(
        yaw=[entry["pose"][2] for entry in entries],
        speed=[float(np.hypot(entry["ego"][0], entry["ego"][1])) for entry in entries],
        timestamps=[entry["ts"] / 1e6 for entry in entries],
    )
