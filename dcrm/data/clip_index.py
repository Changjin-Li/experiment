"""Slice clips out of the per-log clip index and give them an ego track.

``scripts/build_clip_index.py`` writes one entry per decoded frame of every log; a
clip is ``count`` consecutive entries starting at one ``(log, token)`` anchor.
Keeping that addressing here means the data pipeline and the offline alignment
tools read an index the same way instead of re-deriving the offsets.
"""

from __future__ import annotations

import json

import numpy as np

from dcrm.rfwm.injection.geometry import relative_track


def load_index(path: str) -> tuple[dict, dict]:
    """Return ``{log: [frame, ...]}`` and ``{(log, token): position}``."""
    raw = json.load(open(path, "r", encoding="utf-8"))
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


def clip_track(entries: list[dict]) -> np.ndarray:
    """Ego track ``[x right, z forward, yaw]`` of one clip, first frame at the origin."""
    return relative_track(
        yaw=[entry["pose"][2] for entry in entries],
        speed=[float(np.hypot(entry["ego"][0], entry["ego"][1])) for entry in entries],
        timestamps=[entry["ts"] / 1e6 for entry in entries],
    )
