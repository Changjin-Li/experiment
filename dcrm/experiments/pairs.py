"""Place-pair selection shared by the fast/slow rollout evaluations."""

from __future__ import annotations

import json

from dcrm.paths import clip_index_path, place_index_path


def pick_pairs(
    limit: int,
    min_exp: int = 2,
    max_exp: int = 10**9,
    index_path: str = "",
    place_path: str = "",
) -> list[dict]:
    """Pick cross-log revisit pairs from a place index and a clip index."""
    index_path = index_path or clip_index_path("mini")
    place_path = place_path or place_index_path("mini")
    place_data = json.load(open(place_path))["places"]
    index = json.load(open(index_path))
    pos = {
        (log, str(frame["token"])): position
        for log, frames in index.items()
        for position, frame in enumerate(frames)
    }
    cands = []
    for key, info in place_data.items():
        exposures = info["exposures"]
        if exposures < min_exp or exposures > max_exp:
            continue
        visits = []
        for visit in info["visits"]:
            position = pos.get((visit["log"], str(visit["token"])))
            if position is None or position + 8 >= len(index[visit["log"]]):
                continue
            visits.append((visit["log"], position))
        if len(visits) < 2:
            continue
        pairs_here = []
        for first in range(len(visits)):
            for second in range(first + 1, len(visits)):
                if visits[first][0] != visits[second][0]:
                    pairs_here.append((visits[first], visits[second]))
            if len(pairs_here) >= 2:
                break
        for (log_a, pos_a), (log_b, pos_b) in pairs_here[:2]:
            cands.append(
                {
                    "place": key,
                    "exposure": exposures,
                    "proto_log": log_a,
                    "proto_k": pos_a,
                    "proto_token": str(index[log_a][pos_a]["token"]),
                    "target_log": log_b,
                    "target_k": pos_b,
                    "target_token": str(index[log_b][pos_b]["token"]),
                }
            )
    cands.sort(key=lambda cand: (cand["exposure"], cand["place"]))
    if not cands:
        return []
    step = max(len(cands) // limit, 1)
    return cands[::step][:limit]
