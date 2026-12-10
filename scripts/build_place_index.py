"""P0: build a place index and exposure statistics from the clip index.

The map-free grid matcher bins global ego poses into a cell plus heading bin,
which is stable across logs in the same city. Frames come from the official
NAVSIM v1/v2 ``SceneLoader`` and are matched to clip-index entries by token.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone


from dcrm.data.navsim import NavsimSceneSource, load_scene_filter, split_spec
from dcrm.experiments.provenance import save_json
from dcrm.paths import clip_index_path, place_index_path
from dcrm.rfwm.route.matcher import grid_place_id
from dcrm.rfwm.route.segmenter import segment_visits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mini")
    ap.add_argument("--version", choices=("v1", "v2"), default=None)
    ap.add_argument("--index", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--scene-filter", default="")
    ap.add_argument("--cell-size", type=float, default=20.0)
    ap.add_argument("--heading-bins", type=int, default=8)
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--level", default="micro")
    ap.add_argument("--from-index", action="store_true", help="reuse clip-index poses instead of reloading scenes")
    args = ap.parse_args()

    index_path = args.index or clip_index_path(args.split, args.version)
    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)

    all_visits = []
    if args.from_index:
        for stream in sorted(index):
            keys, items = [], []
            for entry in index[stream]:
                pose = [float(value) for value in entry["pose"][:3]]
                keys.append(
                    grid_place_id(
                        pose[0],
                        pose[1],
                        pose[2],
                        args.cell_size,
                        args.heading_bins,
                    )
                )
                seconds = float(entry["ts"]) / 1e6
                hour = datetime.fromtimestamp(seconds, tz=timezone.utc).hour if seconds > 0 else 0
                items.append(
                    {
                        "log": stream,
                        "token": str(entry["token"]),
                        "pose": (pose[0], pose[1], pose[2]),
                        "time": seconds,
                        "context": {"hour_bucket": hour // 3},
                    }
                )
            visits = segment_visits(keys, items, min_frames=args.min_frames, level=args.level)
            all_visits.extend(visits)
            print(f"{stream}: {len(items)} frames -> {len(visits)} visits", flush=True)
    else:
        spec = split_spec(args.split, args.version)
        scene_filter = None
        if args.scene_filter:
            scene_filter = load_scene_filter(spec.version, args.scene_filter)
        source = NavsimSceneSource(
            spec,
            load_cameras=False,
            scene_filter=scene_filter,
            frame_interval=1,
            log_names=sorted(index),
        )
        frames = source.frame_index(dedupe=True)

        for stream in sorted(index):
            keys, items = [], []
            for entry in index[stream]:
                frame = frames.get(str(entry["token"]))
                if frame is None or not frame.pose_is_global:
                    continue
                pose = (float(frame.pose[0]), float(frame.pose[1]), float(frame.pose[2]))
                keys.append(
                    grid_place_id(
                        pose[0],
                        pose[1],
                        pose[2],
                        args.cell_size,
                        args.heading_bins,
                    )
                )
                seconds = float(frame.timestamp_us) / 1e6
                hour = datetime.fromtimestamp(seconds, tz=timezone.utc).hour if seconds > 0 else 0
                items.append(
                    {
                        "log": stream,
                        "token": frame.token,
                        "pose": pose,
                        "time": seconds,
                        "context": {"hour_bucket": hour // 3},
                    }
                )
            visits = segment_visits(keys, items, min_frames=args.min_frames, level=args.level)
            all_visits.extend(visits)
            print(f"{stream}: {len(items)} frames -> {len(visits)} visits", flush=True)

    places = defaultdict(list)
    for visit in all_visits:
        places[visit.place.key].append(
            {
                "log": visit.log,
                "token": visit.token,
                "entry_time": round(visit.entry_time, 3),
                "duration": round(visit.duration, 3),
                "pose": [
                    round(float(visit.frame.origin_xy[0]), 3),
                    round(float(visit.frame.origin_xy[1]), 3),
                    round(visit.frame.heading, 4),
                ],
                "context": visit.context,
                "exposure_index": visit.exposure_index,
            }
        )

    exposure = {key: len(value) for key, value in places.items()}
    stats = {
        "n_places": len(places),
        "n_visits": len(all_visits),
        "places_ge2": int(sum(count >= 2 for count in exposure.values())),
        "places_ge3": int(sum(count >= 3 for count in exposure.values())),
        "places_ge5": int(sum(count >= 5 for count in exposure.values())),
        "max_exposures": int(max(exposure.values())) if exposure else 0,
    }
    result = {
        "cell_size": args.cell_size,
        "heading_bins": args.heading_bins,
        "level": args.level,
        "stats": stats,
        "places": {
            key: {
                "exposures": len(value),
                "logs": sorted({visit["log"] for visit in value}),
                "visits": value,
            }
            for key, value in sorted(places.items(), key=lambda item: -len(item[1]))
        },
    }
    out = args.out or place_index_path(args.split, args.version)
    save_json(out, result, config=vars(args), split=args.split, version=args.version)
    print(f"place index -> {out} {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
