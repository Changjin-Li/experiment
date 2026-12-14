"""P1b: let the frozen planner itself supply the geometry for memory retiming.

P1 showed that retiming the remembered clip onto the target's *real* future
almost doubles its value, while constant-velocity extrapolation makes it worse.
At inference the real future is unknown but the released planner's own 8
waypoints are available, and they are a much better estimate of the progress a
visit makes than a constant speed.  This script runs the base planner
(``strength=0``, official 20 steps, seed 0, cached prompt) once per pair and
stores its plan in the ego frame of the clip, together with the visit's real
track so the two can be compared.

Output rows: ``token``, ``poses`` ([8, 3] ego-frame x/y/heading from the
planner), ``track`` ([9, 3] x-right/z-forward/yaw, index 0 at the origin) and
``true_track`` (the same for the real future).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig, load_cached_context
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rfwm.injection.geometry import ego_to_track
from dcrm.rollout.action import denoise_action, denormalize_action
from experiment.align_memory_clip import clip_entries, clip_track, load_index


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", default="outputs/rfwm/data/plan_tracks_trainval.json")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    records = json.load(open(args.pairs, "r", encoding="utf-8"))["records"]
    if args.limit:
        records = records[: args.limit]
    log(f"pairs={len(records)} planner steps={args.steps} seed={args.seed}")

    raw, positions = load_index(args.index)
    host = SimWAMHost(SimWAMHostConfig(checkpoint=args.checkpoint)).load()
    model = host._model
    device = torch.device(host.cfg.device)
    context_2d, mask_1d = load_cached_context(DEFAULT_PROMPT, device=str(device))
    context = context_2d[None]
    context_mask = mask_1d[None]

    rows = []
    started = time.time()
    for number, record in enumerate(records):
        target = clip_entries(
            raw, positions, record["target"]["log"], record["target"]["token"], args.frames
        )
        image = host._preprocess(target[0]["path"])
        proprio = torch.tensor([record["proprio"]], dtype=torch.float32, device=device)
        action = denoise_action(
            model,
            input_image=image,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            action_horizon=args.frames - 1,
            steps=args.steps,
            seed=args.seed,
        )
        poses = denormalize_action(np.asarray(action, dtype=np.float64))
        true_track = clip_track(target)
        rows.append(
            {
                "token": record["target"]["token"],
                "log": record["target"]["log"],
                "poses": poses.round(5).tolist(),
                "track": ego_to_track(poses, args.frames).round(5).tolist(),
                "true_track": true_track.round(5).tolist(),
            }
        )
        if number < 3:
            plan_track = ego_to_track(poses, args.frames)
            log(
                f"plan endpoint {np.round(plan_track[-1], 2)} "
                f"true endpoint {np.round(true_track[-1], 2)}"
            )
        if (number + 1) % 50 == 0:
            log(f"{number + 1}/{len(records)} {time.time() - started:.0f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"records": rows}, handle)

    plan = np.asarray([row["track"] for row in rows])
    truth = np.asarray([row["true_track"] for row in rows])
    endpoint = np.linalg.norm(plan[:, -1, :2] - truth[:, -1, :2], axis=1)
    travelled = np.linalg.norm(truth[:, -1, :2], axis=1)
    yaw_error = np.abs(plan[:, -1, 2] - truth[:, -1, 2])
    log(
        f"plan vs real future: endpoint median {np.median(endpoint):.2f} m "
        f"(p90 {np.percentile(endpoint, 90):.2f}), travelled median {np.median(travelled):.2f} m, "
        f"yaw error median {np.median(yaw_error):.3f} rad"
    )
    log(f"-> {args.out}")


if __name__ == "__main__":
    main()
