"""Score selected planner proposals with official PDM for utility supervision."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
os.environ.setdefault(
    "NUPLAN_MAPS_ROOT", "/opt/data/private/navsim_workspace/dataset/maps"
)

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.injection.action_memory import denormalize_action_poses
from memwam.memflow.data import load_packed_records
from memwam.memflow.policy_residual import (
    POLICY_RESIDUAL_BETAS,
    extrapolate_policy_pose,
    policy_residual_labels,
)
from memwam.memflow.route_planner_data import load_planner_records
from memwam.paths import NAVSIM_METRIC_CACHE

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposals", required=True)
    parser.add_argument("--split", choices=("trainval", "navtest"), required=True)
    parser.add_argument("--baseline", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--candidate-limit", type=int, default=4)
    parser.add_argument("--skip-missing-cache", type=int, default=1)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--require-baseline", type=int, default=0)
    args = parser.parse_args()
    for name in ("proposals", "baseline", "out", "resume_from"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    payload = np.load(args.proposals, allow_pickle=True)
    tokens = [str(t) for t in payload["tokens"].tolist()]
    if int(args.max_tokens) > 0:
        tokens = tokens[: int(args.max_tokens)]
    waypoints = payload["waypoints"]
    yaw = payload["yaw"]
    valid = payload["valid"]
    route_count = int(payload["route_count"])
    mean_index = int(payload["mean_index"])
    soft_mean_index = int(payload["soft_mean_index"])
    candidate_meta = payload["candidate_meta"]
    candidate_count = int(candidate_meta.shape[1])
    anchor_count = max(route_count // max(candidate_count, 1), 1)
    proposal_count = waypoints.shape[1]
    free_count = max(proposal_count - route_count - 2, 0)
    route_slots = [
        k * anchor_count + a
        for k in range(min(int(args.candidate_limit), candidate_count))
        for a in range(anchor_count)
    ]
    fixed_slots = route_slots + [mean_index, soft_mean_index]
    fixed_slots += [route_count + 2 + i for i in range(free_count)]
    fixed_slots += policy_residual_labels()
    slot_labels = fixed_slots + [-1]  # -1 denotes the frozen baseline trajectory
    slot_count = len(slot_labels)
    if args.split == "trainval":
        records = load_packed_records("/tmp/memflow_packed")
    else:
        records = load_planner_records(
            os.path.join(REPO_ROOT, "outputs/memflow/navtest_records.json")
        )
    log_map = {str(r["token"]): str(r["log"]) for r in records}
    baseline_physical = {}
    if args.split == "trainval":
        with np.load(args.baseline, allow_pickle=True) as base_data:
            base_tokens = [str(t) for t in base_data["tokens"].tolist()]
            base_norm = np.asarray(base_data["baseline_norm"], dtype=np.float32)
            for token, norm in zip(base_tokens, base_norm):
                baseline_physical[token] = denormalize_action_poses(norm)
    else:
        for token in tokens:
            path = os.path.join(args.baseline, f"{token}.npy")
            if os.path.isfile(path):
                baseline_physical[token] = np.load(path).astype(np.float32)
    n = len(tokens)
    metrics = {
        key: np.full((n, slot_count), np.nan, dtype=np.float32) for key in KEYS
    }
    done = np.zeros(n, dtype=bool)
    if args.resume_from and os.path.isfile(args.resume_from):
        with np.load(args.resume_from, allow_pickle=True) as old:
            old_tokens = [str(t) for t in old["tokens"].tolist()]
            if old_tokens != tokens:
                raise ValueError("resume labels do not match proposal tokens")
            if not np.array_equal(old["slot_labels"], slot_labels):
                raise ValueError("resume slot labels do not match")
            for key in KEYS:
                metrics[key][:] = np.asarray(old[key], dtype=np.float32)
        done = np.isfinite(metrics["pdms"]).any(axis=1)
        log(f"resume scored={int(done.sum())}/{n}")
    items = []
    slot_records = []
    pdm_split = "trainval" if args.split == "trainval" else "test"
    cache_root = NAVSIM_METRIC_CACHE
    started = time.time()
    with PdmPool(pdm_split, workers=args.workers) as pool:
        for index, token in enumerate(tokens):
            if done[index]:
                continue
            log_name = log_map.get(token, "")
            if int(args.require_baseline) and token not in baseline_physical:
                continue
            if int(args.skip_missing_cache) and not os.path.isfile(
                os.path.join(cache_root, log_name, "unknown", token, "metric_cache.pkl")
            ):
                continue
            candidate_poses = []
            candidate_slots = []
            for slot, proposal in enumerate(fixed_slots):
                if proposal <= -2:
                    if token not in baseline_physical:
                        continue
                    beta = POLICY_RESIDUAL_BETAS[-proposal - 2]
                    poses = extrapolate_policy_pose(
                        baseline_physical[token], beta
                    )
                    candidate_poses.append(poses)
                    candidate_slots.append(slot)
                    continue
                if not bool(valid[index, proposal]):
                    continue
                xy = waypoints[index, proposal].astype(np.float32)
                heading = yaw[index, proposal].astype(np.float32)
                poses = np.concatenate([xy, heading[:, None]], axis=-1)
                candidate_poses.append(poses)
                candidate_slots.append(slot)
            if token in baseline_physical:
                candidate_poses.append(baseline_physical[token])
                candidate_slots.append(slot_count - 1)
            if not candidate_poses:
                continue
            items.append((log_map.get(token, ""), token, candidate_poses))
            slot_records.append((index, candidate_slots))
            if len(items) >= 512:
                _flush_metrics(
                    pool, metrics, items, slot_records, started, processed=index
                )
                items, slot_records = [], []
        if items:
            _flush_metrics(
                pool, metrics, items, slot_records, started, processed=n
            )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        slot_labels=np.asarray(slot_labels, dtype=np.int64),
        **metrics,
    )
    log(f"wrote {args.out} slots={slot_labels}")


def _flush_metrics(pool, metrics, items, slot_records, started, processed):
    log(f"scoring up to token {processed} batch={len(items)} elapsed={time.time()-started:.0f}s")
    results = pool.score_many(items)
    for (index, candidate_slots), scored_list in zip(slot_records, results):
        for slot, scored in zip(candidate_slots, scored_list):
            for key in KEYS:
                value = float(scored[key])
                metrics[key][index, slot] = value if np.isfinite(value) else np.nan


if __name__ == "__main__":
    main()
