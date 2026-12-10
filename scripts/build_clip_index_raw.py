"""Build a clip index directly from NAVSIM v1 log pickles.

``SceneLoader``-based indexing builds one scene object per frame window, which is
orders of magnitude slower than reading the log pickle once. The clip index only
needs per-frame pose, ego state, command and camera path, all of which are in the
raw log, so this script bypasses the devkit for v1 splits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time

from dcrm.paths import NAVSIM_DATA_ROOT


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def yaw_from_quaternion(quaternion) -> float:
    w, x, y, z = [float(value) for value in quaternion[:4]]
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="trainval")
    ap.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    ap.add_argument("--log-list", default="", help="text file with one log name per line")
    ap.add_argument("--max-logs", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log_dir = os.path.join(args.data_root, "navsim_logs", args.split)
    sensor_root = os.path.join(args.data_root, "sensor_blobs", args.split)
    if args.log_list:
        with open(args.log_list, "r", encoding="utf-8") as handle:
            log_names = [line.strip() for line in handle if line.strip()]
    else:
        log_names = sorted(
            name[: -len(".pkl")] for name in os.listdir(log_dir) if name.endswith(".pkl")
        )
        if args.max_logs:
            log_names = log_names[: args.max_logs]

    index = {}
    started = time.time()
    for number, name in enumerate(log_names):
        with open(os.path.join(log_dir, f"{name}.pkl"), "rb") as handle:
            frames = pickle.load(handle)
        entries = []
        for position, frame in enumerate(frames):
            translation = frame["ego2global_translation"]
            entries.append(
                {
                    "i": int(position),
                    "token": str(frame["token"]),
                    "path": os.path.join(sensor_root, frame["cams"]["CAM_F0"]["data_path"]),
                    "ts": int(frame["timestamp"]),
                    "cmd": [int(value) for value in frame["driving_command"]],
                    "ego": [float(value) for value in frame["ego_dynamic_state"]],
                    "pose": [
                        float(translation[0]),
                        float(translation[1]),
                        yaw_from_quaternion(frame["ego2global_rotation"]),
                    ],
                    "scene_token": str(frame["scene_token"]),
                }
            )
        if entries:
            index[name] = entries
        if (number + 1) % 20 == 0:
            log(f"{number + 1}/{len(log_names)} logs frames={sum(len(v) for v in index.values())}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(index, handle)
    log(
        f"logs={len(index)} frames={sum(len(v) for v in index.values())} "
        f"seconds={time.time() - started:.1f} -> {args.out}"
    )


if __name__ == "__main__":
    main()
