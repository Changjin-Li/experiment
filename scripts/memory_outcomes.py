"""Per-visit outcome statistics from ego dynamics (result-aware memory).

For every indexed frame the next 4 s are summarized from the official NAVSIM
scene window: hard braking/acceleration events, longitudinal acceleration
extremes, speed and path length. These signals are stored with each visit and
consumed by the memory risk features / lambda fusion.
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

H = 8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mini")
    ap.add_argument("--version", choices=("v1", "v2"), default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene-filter", default="")
    args = ap.parse_args()

    spec = split_spec(args.split, args.version)
    scene_filter = None
    if args.scene_filter:
        scene_filter = load_scene_filter(spec.version, args.scene_filter)
    source = NavsimSceneSource(
        spec,
        load_cameras=False,
        scene_filter=scene_filter,
        frame_interval=1,
    )

    current = source.num_history_frames - 1
    out = {}
    for scene_token, frames in source.frames_by_scene().items():
        if current < 0 or current + H >= len(frames):
            continue
        anchor = frames[current]
        accelerations, speeds = [], []
        last_xy = None
        path = 0.0
        for frame in frames[current + 1 : current + H + 1]:
            accelerations.append(float(frame.ego[2]))
            speeds.append(float(np.linalg.norm(frame.ego[:2])))
            xy = np.asarray(frame.pose[:2], dtype=np.float64)
            if last_xy is not None:
                path += float(np.linalg.norm(xy - last_xy))
            last_xy = xy
        if not accelerations:
            continue
        acceleration = np.asarray(accelerations)
        out[f"{anchor.log_name}_{anchor.token}"] = {
            "hard_brakes": int((acceleration < -2.0).sum()),
            "hard_accels": int((acceleration > 2.0).sum()),
            "min_accel": round(float(acceleration.min()), 3),
            "max_accel": round(float(acceleration.max()), 3),
            "mean_speed": round(float(np.mean(speeds)), 3) if speeds else 0.0,
            "max_speed": round(float(np.max(speeds)), 3) if speeds else 0.0,
            "path_len": round(float(path), 3),
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(out, handle)
    print(f"visits={len(out)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
