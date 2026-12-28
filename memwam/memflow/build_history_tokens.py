"""Build ego trajectory-history tokens from clip index for memory prior/critic."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.memflow.data import load_packed_records
from memwam.memflow.route_planner_data import load_planner_records


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("trainval", "navtest"), required=True)
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--history", type=int, default=4)
    args = parser.parse_args()
    if args.split == "trainval":
        records = load_packed_records("/tmp/memflow_packed")
    else:
        records = load_planner_records(os.path.join(REPO_ROOT, args.records))
    tokens = [str(r["token"]) for r in records]
    started = time.time()
    with open(
        os.path.join(REPO_ROOT, args.index), "r", encoding="utf-8"
    ) as handle:
        clip_index = json.load(handle)
    log(f"loaded clip index logs={len(clip_index)} elapsed={time.time() - started:.0f}s")
    token_set = set(tokens)
    matches = {}
    for log_name, entries in clip_index.items():
        for position, entry in enumerate(entries):
            token = str(entry.get("token", ""))
            if token in token_set and token not in matches:
                matches[token] = (log_name, position)
    log(f"matched={len(matches)}/{len(tokens)}")
    n = len(tokens)
    history = args.history
    dim = history * 8 + 4
    features = np.zeros((n, dim), dtype=np.float32)
    for index, token in enumerate(tokens):
        match = matches.get(token)
        if match is None:
            continue
        log_name, position = match
        entries = clip_index[log_name]
        current = entries[position]
        current_pose = np.asarray(current["pose"], dtype=np.float32)
        cx, cy, cyaw = current_pose[:3]
        cos_yaw = float(np.cos(cyaw))
        sin_yaw = float(np.sin(cyaw))
        offset = 0
        for step in range(1, history + 1):
            position_past = position - step
            if position_past < 0:
                offset += 8
                continue
            past = entries[position_past]
            pose = np.asarray(past["pose"], dtype=np.float32)
            dx = float(pose[0] - cx)
            dy = float(pose[1] - cy)
            rel_x = (cos_yaw * dx + sin_yaw * dy) / 5.0
            rel_y = (-sin_yaw * dx + cos_yaw * dy) / 5.0
            dyaw = float(pose[2] - cyaw)
            dyaw = float((dyaw + np.pi) % (2 * np.pi) - np.pi) / 0.5
            ego = np.asarray(past.get("ego", [0.0] * 4), dtype=np.float32).reshape(-1)
            ego_scaled = np.zeros(4, dtype=np.float32)
            ego_count = min(4, ego.size)
            ego_scaled[:ego_count] = ego[:ego_count]
            if ego_count > 0:
                ego_scaled[0] /= 15.0
            if ego_count > 1:
                ego_scaled[1] /= 15.0
            if ego_count > 2:
                ego_scaled[2] /= 0.5
            if ego_count > 3:
                ego_scaled[3] /= 5.0
            features[index, offset : offset + 8] = np.concatenate(
                [
                    np.asarray([rel_x, rel_y, dyaw], dtype=np.float32),
                    ego_scaled,
                    np.asarray([1.0], dtype=np.float32),
                ]
            )
            offset += 8
        cmd = np.asarray(current.get("cmd", [0.0] * 4), dtype=np.float32).reshape(-1)
        cmd_count = min(4, cmd.size)
        features[index, history * 8 : history * 8 + cmd_count] = cmd[:cmd_count]
    out = os.path.join(REPO_ROOT, args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(
        out,
        tokens=np.asarray(tokens),
        history_features=features,
    )
    log(
        f"wrote {out} shape={features.shape} "
        f"mean_abs={np.abs(features).mean():.4f} elapsed={time.time() - started:.0f}s"
    )


if __name__ == "__main__":
    main()
