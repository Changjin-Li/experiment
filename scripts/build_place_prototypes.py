"""Build consolidated place prototypes for memory-initialized rollouts.

Each visit contributes its latent clip to a ``PlaceMemory`` entry keyed by the
place id and a context bucket (driving command + speed). The resulting store is
pickled and consumed by the rollout evaluation scripts.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np

from dcrm.experiments.video_memory import build_vae, encode_clip
from dcrm.paths import RFWM_CACHE_ROOT, clip_index_path, place_index_path
from dcrm.rfwm.memory.place_memory import PlaceMemory
from dcrm.rfwm.route.place import PlaceId


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def speed_bucket(speed: float) -> int:
    return int(round(min(float(speed), 30.0) / 5.0) * 5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="mini")
    parser.add_argument("--version", choices=("v1", "v2"), default=None)
    parser.add_argument("--index", default="")
    parser.add_argument("--place-index", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--min-exposure", type=int, default=2)
    parser.add_argument("--max-visits-per-place", type=int, default=5)
    parser.add_argument("--max-places", type=int, default=0, help="cap places for a smoke run")
    args = parser.parse_args()

    index_path = args.index or clip_index_path(args.split, args.version)
    place_path = args.place_index or place_index_path(args.split, args.version)
    out_path = args.out or os.path.join(
        RFWM_CACHE_ROOT, "prototypes", f"{args.split}_{args.version or 'default'}.pkl"
    )

    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    with open(place_path, "r", encoding="utf-8") as handle:
        place_data = json.load(handle)["places"]

    positions = {
        (log_name, str(frame["token"])): position
        for log_name, frames in index.items()
        for position, frame in enumerate(frames)
    }

    log(f"places={len(place_data)} index_logs={len(index)}")
    model = build_vae("cuda")
    log("vae ready")

    store: dict[str, dict] = {}
    encoded = 0
    start = time.time()
    for key, info in sorted(place_data.items()):
        if args.max_places and len(store) >= args.max_places:
            break
        if info["exposures"] < args.min_exposure:
            continue
        visits = []
        for visit in info["visits"]:
            position = positions.get((visit["log"], str(visit["token"])))
            if position is None:
                continue
            if position + args.frames > len(index[visit["log"]]):
                continue
            visits.append((visit, position))
        if len(visits) < 2:
            continue
        if len(visits) > args.max_visits_per_place:
            step = max(len(visits) // args.max_visits_per_place, 1)
            visits = visits[::step][: args.max_visits_per_place]

        memory = PlaceMemory(place=PlaceId(key))
        kept = []
        for visit, position in visits:
            clip = index[visit["log"]][position : position + args.frames]
            latents, _ = encode_clip(model, clip, (args.height, args.width))
            command = tuple(int(value) for value in clip[0]["cmd"])
            ego = np.asarray(clip[0]["ego"], dtype=np.float64)
            speed = float(np.linalg.norm(ego[:2]))
            memory.add(
                latents,
                context={"command": str(command), "speed": str(speed_bucket(speed))},
                log=str(visit["log"]),
            )
            kept.append(
                {
                    "log": str(visit["log"]),
                    "token": str(visit["token"]),
                    "time": float(visit.get("entry_time", 0.0)),
                    "speed": speed,
                    "command": list(command),
                }
            )
            encoded += 1

        store[key] = {"memory": memory, "visits": kept}
        if len(store) % 25 == 0:
            log(f"places_built={len(store)} clips={encoded} elapsed={time.time() - start:.0f}s")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as handle:
        pickle.dump({"config": vars(args), "places": store}, handle)

    summary = {
        "config": vars(args),
        "n_places": len(store),
        "n_clips": encoded,
        "prototypes": int(sum(len(item["memory"].prototypes) for item in store.values())),
        "elapsed_seconds": round(time.time() - start, 1),
        "store": out_path,
    }
    summary_path = os.path.splitext(out_path)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(f"store -> {out_path}")
    log(json.dumps({k: summary[k] for k in ("n_places", "n_clips", "prototypes")}))


if __name__ == "__main__":
    main()
