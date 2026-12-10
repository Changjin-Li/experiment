"""Segment per-frame place ids into visits."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .place import CanonicalFrame, PlaceId, PlaceVisit


def segment_visits(
    place_keys: Sequence[Optional[str]],
    frames: Sequence[Dict],
    min_frames: int = 2,
    level: str = "micro",
    map_id: str = "grid",
) -> List[PlaceVisit]:
    """Group consecutive frames with the same place key into visits.

    ``frames[i]`` must provide ``token``, ``log``, ``pose`` (x, y, yaw) and
    ``time``; ``context`` is optional. Groups shorter than ``min_frames`` are
    dropped. Exposure indices are assigned per place in encounter order.
    """
    visits: List[PlaceVisit] = []
    counts: Dict[str, int] = {}
    i, n = 0, len(place_keys)
    while i < n:
        key = place_keys[i]
        if key is None:
            i += 1
            continue
        j = i + 1
        while j < n and place_keys[j] == key:
            j += 1
        if j - i >= min_frames:
            start, end = frames[i], frames[j - 1]
            pose = np.asarray(start["pose"], dtype=np.float64)
            entry_t = float(start.get("time", i))
            exit_t = float(end.get("time", j - 1))
            idx = counts.get(key, 0)
            counts[key] = idx + 1
            visits.append(
                PlaceVisit(
                    place=PlaceId(key=key, level=level, map_id=map_id),
                    log=str(start.get("log", "")),
                    token=str(start.get("token", "")),
                    entry_time=entry_t,
                    decision_time=entry_t,
                    duration=max(exit_t - entry_t, 0.0),
                    frame=CanonicalFrame(origin_xy=pose[:2], heading=float(pose[2])),
                    context=dict(start.get("context", {})),
                    exposure_index=idx,
                )
            )
        i = j
    return visits
