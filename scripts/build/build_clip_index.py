"""Build a token -> (log, frame, image path) index for NAVSIM camera logs.

The index is produced from the official NAVSIM v1/v2 ``SceneLoader``. Only the
current frame of each scene window enables ``cam_f0`` so images are decoded once
per frame instead of once per overlapping window.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import json

from memwam.data import NavsimSceneSource, load_scene_filter, split_spec
from memwam.paths import clip_index_path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mini")
    ap.add_argument("--version", choices=("v1", "v2"), default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--scene-filter", default="")
    ap.add_argument("--max-logs", type=int, default=0)
    ap.add_argument("--log-list", default="", help="text file with one log name per line")
    args = ap.parse_args()

    spec = split_spec(args.split, args.version)
    scene_filter = None
    if args.scene_filter:
        scene_filter = load_scene_filter(spec.version, args.scene_filter)
    if not os.path.isdir(spec.log_dir):
        raise FileNotFoundError(f"NAVSIM log directory not found: {spec.log_dir}")

    log_names = None
    if args.log_list:
        with open(args.log_list, "r", encoding="utf-8") as handle:
            log_names = [line.strip() for line in handle if line.strip()]
    elif args.max_logs:
        log_names = sorted(
            name[: -len(".pkl")]
            for name in os.listdir(spec.log_dir)
            if name.endswith(".pkl")
        )[: args.max_logs]

    source = NavsimSceneSource(
        spec,
        load_cameras=True,
        scene_filter=scene_filter,
        frame_interval=1,
        log_names=log_names,
    )

    by_log = source.frames_by_log(dedupe=True)
    streams = sorted(by_log)
    if args.max_logs:
        streams = streams[: args.max_logs]

    index = {}
    for stream in streams:
        entries = []
        for frame in by_log[stream]:
            if not frame.image_path or not os.path.exists(frame.image_path):
                continue
            entries.append(
                {
                    "i": int(frame.ordinal),
                    "token": frame.token,
                    "path": frame.image_path,
                    "ts": int(frame.timestamp_us),
                    "cmd": [int(value) for value in frame.command],
                    "ego": [float(value) for value in frame.ego],
                    "pose": [float(value) for value in frame.pose],
                    "scene_token": frame.scene_token,
                }
            )
        if entries:
            index[stream] = entries
            print(f"{stream}: {len(entries)} frames", flush=True)

    out = args.out or clip_index_path(args.split, args.version)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(index, handle)
    total = sum(len(value) for value in index.values())
    print(f"saved {total} frames from {len(index)} streams -> {out}", flush=True)

if __name__ == "__main__":
    main()
