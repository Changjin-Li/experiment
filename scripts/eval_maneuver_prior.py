"""P1-lite: does a place predict the maneuver taken from it?

For every place with two visits, canonicalize each visit's 4 s future ego
trajectory (2 Hz, 8 waypoints) to its own entry pose, then compare:

  same place   : visit A's future vs visit B's future
  random place : visit A vs a random visit from another place
  constant vel : visit B's future extrapolated from its own current velocity

If same-place is closer than both baselines, the place unit carries a maneuver
prior usable by the fast path. CPU only; frames come from the official
NAVSIM v1/v2 ``SceneLoader``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.data.navsim import NavsimSceneSource, load_scene_filter, split_spec
from dcrm.paths import clip_index_path, place_index_path

H = 8


def to_canonical(origin: np.ndarray, point: np.ndarray) -> np.ndarray:
    cosine, sine = np.cos(origin[2]), np.sin(origin[2])
    delta = point[:2] - origin[:2]
    return np.array([cosine * delta[0] + sine * delta[1], -sine * delta[0] + cosine * delta[1]])


def future(frames, index: int):
    if index + H >= len(frames):
        return None
    origin = frames[index].pose
    return np.stack([to_canonical(origin, frames[index + k].pose) for k in range(1, H + 1)])


def constant_velocity(frames, index: int):
    if index + H >= len(frames):
        return None
    origin = frames[index].pose
    velocity = to_canonical(origin, frames[index + 1].pose)
    return np.stack([velocity * k for k in range(1, H + 1)])


def ade(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(first - second, axis=1).mean())


def fde(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(first[-1] - second[-1]))


def heading_profile(trajectory: np.ndarray) -> np.ndarray:
    delta = np.diff(np.vstack([np.zeros((1, 2)), trajectory]), axis=0)
    return np.arctan2(delta[:, 1], delta[:, 0])


def heading_mae(first: np.ndarray, second: np.ndarray) -> float:
    delta = np.arctan2(
        np.sin(heading_profile(first) - heading_profile(second)),
        np.cos(heading_profile(first) - heading_profile(second)),
    )
    return float(np.degrees(np.abs(delta)).mean())


def token_positions(source: NavsimSceneSource) -> dict[str, tuple[list, int]]:
    positions: dict[str, tuple[list, int]] = {}
    for frames in source.frames_by_scene().values():
        for index in range(1, len(frames) - H):
            positions.setdefault(frames[index].token, (frames, index))
    return positions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mini")
    ap.add_argument("--version", choices=("v1", "v2"), default=None)
    ap.add_argument("--index", default="")
    ap.add_argument("--place", default="")
    ap.add_argument("--scene-filter", default="")
    args = ap.parse_args()

    spec = split_spec(args.split, args.version)
    index_path = args.index or clip_index_path(args.split, args.version)
    place_path = args.place or place_index_path(args.split, args.version)
    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    with open(place_path, "r", encoding="utf-8") as handle:
        place_data = json.load(handle)["places"]

    scene_filter = None
    if args.scene_filter:
        scene_filter = load_scene_filter(spec.version, args.scene_filter)
    source = NavsimSceneSource(
        spec,
        load_cameras=False,
        scene_filter=scene_filter,
        frame_interval=1,
    )
    positions = token_positions(source)

    visits = []
    for key, info in place_data.items():
        if info["exposures"] != 2:
            continue
        pair = []
        for visit in info["visits"]:
            if visit["log"] not in index:
                continue
            location = positions.get(str(visit["token"]))
            if location is None:
                continue
            frames, index_in_scene = location
            trajectory = future(frames, index_in_scene)
            velocity = constant_velocity(frames, index_in_scene)
            if trajectory is None:
                continue
            pair.append({"place": key, "log": visit["log"], "traj": trajectory, "cv": velocity})
        if len(pair) == 2:
            visits.append(pair)

    rng = np.random.default_rng(0)
    flat = [visit for pair in visits for visit in pair]
    rows = []
    for pair in visits:
        first, second = pair
        same = ade(first["traj"], second["traj"])
        same_f = fde(first["traj"], second["traj"])
        velocity = ade(second["cv"], second["traj"]) if second["cv"] is not None else np.nan
        others = [item for item in flat if item["place"] != first["place"]]
        picks = [rng.choice(others) for _ in range(5)]
        random_distance = [ade(item["traj"], second["traj"]) for item in picks]
        same_heading = heading_mae(first["traj"], second["traj"])
        random_heading = float(np.mean([heading_mae(item["traj"], second["traj"]) for item in picks]))
        velocity_heading = float(np.degrees(np.abs(heading_profile(second["traj"]))).mean())
        rows.append(
            {
                "place": first["place"],
                "cross_log": first["log"] != second["log"],
                "same_ade": same,
                "same_fde": same_f,
                "rand_ade": float(np.mean(random_distance)),
                "cv_ade": velocity,
                "same_heading_deg": same_heading,
                "rand_heading_deg": random_heading,
                "cv_heading_deg": velocity_heading,
            }
        )

    same = np.array([row["same_ade"] for row in rows])
    random_ade = np.array([row["rand_ade"] for row in rows])
    velocity_ade = np.array([row["cv_ade"] for row in rows])
    both = np.isfinite(velocity_ade)
    same_heading = np.array([row["same_heading_deg"] for row in rows])
    random_heading = np.array([row["rand_heading_deg"] for row in rows])
    velocity_heading = np.array([row["cv_heading_deg"] for row in rows])
    result = {
        "n_places": len(rows),
        "n_cross_log": int(sum(row["cross_log"] for row in rows)),
        "same_place_ade_mean": round(float(same.mean()), 3),
        "same_place_ade_median": round(float(np.median(same)), 3),
        "random_place_ade_mean": round(float(random_ade.mean()), 3),
        "constant_velocity_ade_mean": round(float(np.nanmean(velocity_ade)), 3),
        "win_vs_random": round(float((same < random_ade).mean()), 3),
        "win_vs_constant_velocity": round(float((same[both] < velocity_ade[both]).mean()), 3),
        "improvement_vs_random_pct": round(float((1 - same.mean() / random_ade.mean()) * 100), 1),
        "improvement_vs_constant_velocity_pct": round(
            float((1 - same[both].mean() / velocity_ade[both].mean()) * 100), 1
        ),
        "same_place_fde_mean": round(float(np.mean([row["same_fde"] for row in rows])), 3),
        "heading_mae_deg": {
            "same_place": round(float(same_heading.mean()), 2),
            "random_place": round(float(random_heading.mean()), 2),
            "constant_velocity": round(float(velocity_heading.mean()), 2),
            "win_vs_random": round(float((same_heading < random_heading).mean()), 3),
            "win_vs_constant_velocity": round(float((same_heading < velocity_heading).mean()), 3),
            "improvement_vs_random_pct": round(
                float((1 - same_heading.mean() / random_heading.mean()) * 100), 1
            ),
        },
        "per_place": rows[:20],
    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
