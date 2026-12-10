"""Exposure statistics over a NAVSIM split (no sensor images required).

Frames come from the official v1/v2 ``SceneLoader``; overlapping scene windows
are deduplicated by frame token. Every frame pose is binned into grid place ids
and consecutive frames are grouped into visits, so the report answers whether a
split contains enough repeated places for route familiarity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.data.navsim import NavsimSceneSource, load_scene_filter, split_spec
from dcrm.paths import result_path
from dcrm.rfwm.route.matcher import grid_place_id
from dcrm.rfwm.route.segmenter import segment_visits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="trainval")
    ap.add_argument("--version", choices=("v1", "v2"), default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--scene-filter", default="")
    ap.add_argument("--cell-size", type=float, default=20.0)
    ap.add_argument("--heading-bins", type=int, default=8)
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--top", type=int, default=500)
    args = ap.parse_args()

    spec = split_spec(args.split, args.version)
    if not os.path.isdir(spec.log_dir):
        raise FileNotFoundError(f"NAVSIM log directory not found: {spec.log_dir}")

    scene_filter = None
    if args.scene_filter:
        scene_filter = load_scene_filter(spec.version, args.scene_filter)
    source = NavsimSceneSource(
        spec,
        load_cameras=False,
        scene_filter=scene_filter,
        frame_interval=1,
    )

    places = {}
    start = time.time()
    frames = source.frames(dedupe=True)
    grouped = {}
    for frame in frames:
        grouped.setdefault(frame.stream_id, []).append(frame)
    print(f"streams={len(grouped)} frames={len(frames)}", flush=True)

    for stream, stream_frames in sorted(grouped.items()):
        keys, items = [], []
        for frame in stream_frames:
            if not frame.pose_is_global:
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
        for visit in segment_visits(keys, items, min_frames=args.min_frames, level="micro"):
            entry = places.setdefault(visit.place.key, {"logs": set(), "visits": 0})
            entry["visits"] += 1
            entry["logs"].add(visit.log)
        print(f"{stream}: {len(stream_frames)} frames", flush=True)

    counts = [entry["visits"] for entry in places.values()]
    stats = {
        "n_logs": len(grouped),
        "n_places": len(places),
        "n_visits": int(sum(counts)),
        "places_ge2": int(sum(count >= 2 for count in counts)),
        "places_ge3": int(sum(count >= 3 for count in counts)),
        "places_ge5": int(sum(count >= 5 for count in counts)),
        "places_ge10": int(sum(count >= 10 for count in counts)),
        "max_exposures": int(max(counts)) if counts else 0,
    }
    top = sorted(places.items(), key=lambda item: -item[1]["visits"])[: args.top]
    result = {
        "cell_size": args.cell_size,
        "heading_bins": args.heading_bins,
        "min_frames": args.min_frames,
        "stats": stats,
        "top_places": [
            {"key": key, "exposures": entry["visits"], "logs": sorted(entry["logs"])}
            for key, entry in top
        ],
    }
    out = args.out or result_path(f"place_exposure_{args.split}.json", args.version)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(stats), flush=True)
    print(f"elapsed={time.time() - start:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
