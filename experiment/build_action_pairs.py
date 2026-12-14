"""Build the action-memory pairs: a remembered future trajectory per target scene.

The action expert cannot see the video branch (the released mask is ``isolated``),
so a memory that is supposed to change the planned trajectory has to enter the
*action* sampler.  This script resolves, for every target scene, the remembered
visit of the same place in the memory split and expresses that visit's real 4 s
future in the target ego frame:

    p_target = R(-yaw_t) (R(yaw_m) p_local + t_m - t_t),  h = h_local + yaw_m - yaw_t

The memory visit is chosen by pose proximity inside the same grid place, which
needs only the place index, so the descriptor is available for every scene at test
time.

Two modes:

* ``--mode train``  target = trainval visit, memory = another trainval visit; the
  target's own future is stored as the normalised action (training labels).
* ``--mode eval``   target = the official scenes of a split (navtest by default),
  memory = trainval visit; the target frame comes from that split's clip index.

Everything the descriptor needs (ego state, command, timestamp) is read from the
scene objects, so the multi-hundred-MB trainval clip index is not loaded and the
scene loaders are kept to a small LRU.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.data import devkit
from dcrm.paths import NAVSIM_DATA_ROOT, RFWM_DATA, clip_index_path, place_index_path
from dcrm.rollout.action import normalize_poses
from dcrm.rfwm.injection.features import (
    ACTION_FEATURE_NAMES,
    action_feature_vector,
    pose_residual,
    speed_ratio,
)
from dcrm.rfwm.route.matcher import grid_place_id

HORIZON = 8


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class SceneInfo:
    """Scene access for one split: future poses, ego state, command, time."""

    def __init__(self, meta_dir: str, keep: int = 2) -> None:
        self.meta_dir = meta_dir
        self.keep = int(keep)
        self._loaders: "collections.OrderedDict[str, object]" = collections.OrderedDict()

    def _loader(self, log_name: str):
        if log_name in self._loaders:
            self._loaders.move_to_end(log_name)
            return self._loaders[log_name]
        from navsim.common.dataclasses import SceneFilter, SensorConfig
        from navsim.common.dataloader import SceneLoader

        loader = SceneLoader(
            data_path=Path(self.meta_dir),
            sensor_blobs_path=None,
            scene_filter=SceneFilter(
                num_history_frames=4,
                num_future_frames=10,
                frame_interval=1,
                has_route=True,
                log_names=[log_name],
            ),
            sensor_config=SensorConfig.build_no_sensors(),
        )
        self._loaders[log_name] = loader
        while len(self._loaders) > self.keep:
            self._loaders.popitem(last=False)
        return loader

    def get(self, log_name: str, token: str, with_poses: bool = True) -> dict | None:
        try:
            scene = self._loader(log_name).get_scene_from_token(token)
        except (KeyError, AssertionError):
            return None
        status = scene.get_agent_input().ego_statuses[-1]
        info = {
            "ego": [float(v) for v in status.ego_velocity] + [
                float(v) for v in status.ego_acceleration
            ],
            "cmd": [int(v) for v in status.driving_command],
            "ts": float(scene.frames[-1].timestamp) / 1e6,
        }
        if with_poses:
            poses = np.asarray(scene.get_future_trajectory(HORIZON).poses, dtype=np.float64)
            if poses.shape[0] != HORIZON:
                return None
            info["poses"] = poses
        return info


def wrap_angle(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def to_target_frame(poses: np.ndarray, memory_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    """Memory future expressed in the target ego frame (rigid map-frame transform)."""
    poses = np.asarray(poses, dtype=np.float64)
    yaw_m = float(memory_pose[2])
    rotation_m = np.array([[math.cos(yaw_m), -math.sin(yaw_m)], [math.sin(yaw_m), math.cos(yaw_m)]])
    global_xy = poses[:, :2] @ rotation_m.T + np.asarray(memory_pose[:2], dtype=np.float64)
    relative = global_xy - np.asarray(target_pose[:2], dtype=np.float64)
    yaw_t = float(target_pose[2])
    rotation_t = np.array([[math.cos(yaw_t), math.sin(yaw_t)], [-math.sin(yaw_t), math.cos(yaw_t)]])
    local_xy = relative @ rotation_t.T
    heading = np.array([wrap_angle(h + yaw_m - yaw_t) for h in poses[:, 2]], dtype=np.float64)
    return np.concatenate([local_xy, heading[:, None]], axis=-1)


def load_places(path: str) -> tuple[dict, float, int]:
    data = json.load(open(path, "r", encoding="utf-8"))
    return data["places"], float(data.get("cell_size", 20.0)), int(data.get("heading_bins", 8))


def nearest(visits: list[dict], pose: np.ndarray, k: int = 3) -> list[dict]:
    ranked = sorted(
        visits,
        key=lambda visit: float(
            np.linalg.norm(np.asarray(visit["pose"][:2], dtype=np.float64) - pose[:2])
        ),
    )
    return ranked[:k]


def build_record(
    *,
    target: dict,
    memory: dict,
    exposures: int,
    target_pose: np.ndarray,
    memory_pose: np.ndarray,
    place_key: str,
    with_target_action: bool,
) -> dict:
    prior = to_target_frame(memory["poses"], memory_pose, target_pose)
    dpos, dyaw = pose_residual(memory_pose, target_pose)
    gap = abs(float(memory["ts"]) - float(target["ts"]))
    target_speed = float(np.linalg.norm(target["ego"][:2]))
    memory_speed = float(np.linalg.norm(memory["ego"][:2]))
    features = action_feature_vector(
        dpos=dpos,
        dyaw=dyaw,
        log_ratio=speed_ratio(memory_speed, target_speed),
        gap_seconds=gap,
        exposures=exposures,
        target_speed=target_speed,
        command_match=list(memory["cmd"]) == list(target["cmd"]),
    )
    record = {
        "token": target["token"],
        "log": target["log"],
        "place": place_key,
        "image": str(target.get("image", "")),
        "memory": {"log": memory["log"], "token": memory["token"]},
        "exposures": int(exposures),
        "dpos": round(float(dpos), 4),
        "dyaw": round(float(dyaw), 4),
        "gap_days": round(gap / 86400.0, 4),
        "features": [float(value) for value in features],
        "proprio": [float(v) for v in target["ego"]] + [float(v) for v in target["cmd"]],
        "prior": np.round(prior, 4).tolist(),
    }
    if with_target_action:
        record["action"] = np.round(normalize_poses(target["poses"]), 4).tolist()
    return record


def train_records(args, places: dict, scenes: SceneInfo, by_token: dict) -> list[dict]:
    keys = sorted(places)
    if args.max_places:
        stride = max(len(keys) // args.max_places, 1)
        keys = keys[::stride][: args.max_places]
    log(f"places={len(keys)}")
    rng = np.random.default_rng(args.seed)
    records, skipped = [], collections.Counter()
    for number, key in enumerate(keys):
        info = places[key]
        if info["exposures"] < 2:
            continue
        visits = info["visits"][: args.max_visits_per_place]
        made = 0
        for index in rng.permutation(len(visits)):
            if made >= args.max_pairs_per_place:
                break
            target_visit = visits[int(index)]
            target_pose = np.asarray(target_visit["pose"][:3], dtype=np.float64)
            target = scenes.get(target_visit["log"], str(target_visit["token"]))
            if target is None or "poses" not in target:
                skipped["no_target_scene"] += 1
                continue
            target.update({"log": target_visit["log"], "token": str(target_visit["token"])})
            frame = by_token.get(str(target_visit["token"]))
            if frame is not None:
                target["image"] = str(frame[1].get("path", ""))
            candidates = [
                visit
                for visit in visits
                if (visit["log"], str(visit["token"]))
                != (target_visit["log"], str(target_visit["token"]))
            ]
            for candidate in nearest(candidates, target_pose):
                memory = scenes.get(candidate["log"], str(candidate["token"]))
                if memory is None or "poses" not in memory:
                    skipped["no_memory_scene"] += 1
                    continue
                memory.update({"log": candidate["log"], "token": str(candidate["token"])})
                records.append(
                    build_record(
                        target=target,
                        memory=memory,
                        exposures=info["exposures"],
                        target_pose=target_pose,
                        memory_pose=np.asarray(candidate["pose"][:3], dtype=np.float64),
                        place_key=key,
                        with_target_action=True,
                    )
                )
                made += 1
                break
        if (number + 1) % 200 == 0:
            log(f"places {number + 1}/{len(keys)} pairs={len(records)}")
    log(f"skipped={dict(skipped)}")
    return records


def eval_records(
    args, places: dict, cell: float, bins: int, scenes: SceneInfo, by_token: dict
) -> list[dict]:
    tokens = _official_tokens(args)
    log(f"target scenes={len(tokens)} index frames={len(by_token)}")
    records, skipped = [], collections.Counter()
    for number, token in enumerate(tokens):
        found = by_token.get(token)
        if found is None:
            skipped["no_frame"] += 1
            continue
        log_name, frame = found
        pose = np.asarray(frame["pose"][:3], dtype=np.float64)
        key = grid_place_id(pose[0], pose[1], pose[2], cell, bins)
        info = places.get(key)
        if info is None:
            skipped["no_place"] += 1
            continue
        for candidate in nearest(info["visits"], pose):
            memory = scenes.get(candidate["log"], str(candidate["token"]))
            if memory is None or "poses" not in memory:
                skipped["no_memory_scene"] += 1
                continue
            memory.update({"log": candidate["log"], "token": str(candidate["token"])})
            target = {
                "log": log_name,
                "token": token,
                "image": str(frame.get("path", "")),
                "ego": [float(v) for v in frame["ego"]],
                "cmd": [int(v) for v in frame["cmd"]],
                "ts": float(frame["ts"]) / 1e6,
            }
            records.append(
                build_record(
                    target=target,
                    memory=memory,
                    exposures=info["exposures"],
                    target_pose=pose,
                    memory_pose=np.asarray(candidate["pose"][:3], dtype=np.float64),
                    place_key=key,
                    with_target_action=False,
                )
            )
            break
        else:
            skipped["no_memory_scene"] += 1
        if (number + 1) % 1000 == 0:
            log(f"scenes {number + 1}/{len(tokens)} pairs={len(records)}")
        if args.limit and len(records) >= args.limit:
            break
    log(f"skipped={dict(skipped)}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--memory-split", default="trainval")
    parser.add_argument("--index", default="")
    parser.add_argument("--place-index", default="")
    parser.add_argument("--memory-place-index", default="")
    parser.add_argument("--tokens", default="", help="eval mode: official scene token json")
    parser.add_argument("--max-pairs-per-place", type=int, default=2)
    parser.add_argument("--max-visits-per-place", type=int, default=4)
    parser.add_argument("--max-places", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    devkit.load_devkit("v1")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(NAVSIM_DATA_ROOT, "maps"))

    out = args.out or os.path.join(RFWM_DATA, f"action_pairs_{args.mode}_{args.split}.json")
    memory_places, cell, bins = load_places(
        args.memory_place_index or place_index_path(_index_split(args.memory_split))
    )
    scenes = SceneInfo(os.path.join(NAVSIM_DATA_ROOT, "navsim_logs", _data_split(args.split)))
    memory_scenes = (
        scenes
        if args.memory_split == args.split
        else SceneInfo(os.path.join(NAVSIM_DATA_ROOT, "navsim_logs", _data_split(args.memory_split)))
    )

    if args.mode == "train":
        by_token = load_token_index(args.index or clip_index_path(_index_split(args.split)))
        records = train_records(
            args,
            load_places(args.place_index or place_index_path(_index_split(args.split)))[0],
            scenes,
            by_token,
        )
    else:
        by_token = load_token_index(args.index or clip_index_path(_index_split(args.split)))
        records = eval_records(args, memory_places, cell, bins, memory_scenes, by_token)

    payload = {
        "mode": args.mode,
        "split": args.split,
        "memory_split": args.memory_split,
        "horizon": HORIZON,
        "feature_names": ACTION_FEATURE_NAMES,
        "stats": {
            "n_pairs": len(records),
            "n_places": len({record["place"] for record in records}),
        },
        "records": records,
    }
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    log(f"pairs={len(records)} places={payload['stats']['n_places']} -> {out}")


def _data_split(split: str) -> str:
    return {"navtest": "test", "test": "test", "trainval": "trainval", "navtrain": "trainval"}.get(
        split, split
    )


def load_token_index(index_path: str) -> dict[str, tuple[str, dict]]:
    """``frame token -> (log, frame)``; the only reason the clip index is read."""
    raw = json.load(open(index_path, "r", encoding="utf-8"))
    by_token = {
        str(entry["token"]): (log_name, entry)
        for log_name, entries in raw.items()
        for entry in entries
    }
    del raw
    return by_token


def _index_split(split: str) -> str:
    return {"navtest": "test", "navtrain": "trainval"}.get(split, split)


def _official_tokens(args: argparse.Namespace) -> list[str]:
    if args.tokens:
        return list(json.load(open(args.tokens, encoding="utf-8"))["tokens"])
    from dcrm.paths import SIMWAM_ROOT
    from scripts.score_official_pdm import navtest_log_names, token_to_log

    cfg = os.path.join(SIMWAM_ROOT, "navsim", "navsim", "planning", "script", "config")
    scene_filter = os.path.join(
        cfg, "common", "train_test_split", "scene_filter", f"{args.split}.yaml"
    )
    split_config = os.path.join(cfg, "training", "default_train_val_test_log_split.yaml")
    logs = navtest_log_names(split_config, "test_logs", scene_filter)
    mapping = token_to_log(os.path.join(NAVSIM_DATA_ROOT, "navsim_logs", "test"), logs, scene_filter)
    return list(mapping)


if __name__ == "__main__":
    main()
