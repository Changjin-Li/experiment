"""Familiarity gate: collect memory records, fit gates, evaluate PDMS.

Each sample is a visit with at least one compatible earlier visit at the same
place. Two gates are fitted on the training split:

* ``LogisticGate`` predicts whether injecting memory beats the plain sampler.
* ``AlphaGate`` outputs a continuous injection strength ``alpha``
  (``x_start = alpha * prior + (1 - alpha) * noise``); its parameters are
  trained by ``scripts/train_gate_alpha.py`` (trajectory surrogate) or
  ``scripts/train_gate_reinforce.py`` (direct PDMS policy gradient).

Modes
-----
build : collect per-visit records (poses, ego, memory candidates) into JSON
train : label records with PDM, fit the logistic gate
eval  : apply the gates on the test split and report PDMS / ADE
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dcrm.eval.metrics import ade as trajectory_ade
from dcrm.paths import (
    NAVSIM_DATA_ROOT,
    NAVSIM_METRIC_CACHE,
    NAVSIM_V1_ROOT,
    SIMWAM_SRC,
)
from dcrm.rfwm.familiarity.gate import AlphaGate, LogisticGate

sys.path.insert(0, NAVSIM_V1_ROOT)
sys.path.insert(0, SIMWAM_SRC)

H = 8
# Fixed injection strength used for the "memory only" reference row in eval.
ALPHA_REF = 0.6
ALPHA_STEPS = 10
BASE_STEPS = 10
N_SAMPLES = 4

FIXED_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Based on the past 2 seconds videos, predict and generate the next 4 seconds of "
    "realistic driving continuation, Maintain temporal consistency, stable camera "
    "perspective, natural motion flow without jitter or artifacts, clear details, and "
    "realistic physics. "
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def to_local(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return (np.asarray(pts, dtype=np.float64) - pose[:2]) @ rot(pose[2])


def to_global(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return np.asarray(pts, dtype=np.float64) @ rot(pose[2]).T + pose[:2]


def ang_diff(a: float, b: float) -> float:
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def traj_to_action(traj: np.ndarray) -> np.ndarray:
    traj = np.asarray(traj, dtype=np.float32)
    prev = np.vstack([np.zeros((1, 2), dtype=np.float32), traj[:-1]])
    delta = traj - prev
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    a0 = 2.0 * (traj[:, 0] + 1.57) / 66.74 - 1.0
    a1 = 2.0 * (traj[:, 1] + 19.68) / 42.00 - 1.0
    a2 = 2.0 * (heading + 1.67) / 3.53 - 1.0
    return np.clip(np.stack([a0, a1, a2], axis=-1), -1.2, 1.2).astype(np.float32)


def action_to_traj(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    x = (action[:, 0] + 1.0) / 2.0 * 66.74 - 1.57
    y = (action[:, 1] + 1.0) / 2.0 * 42.0 - 19.68
    return np.stack([x, y], axis=-1)


def waypoints_to_poses(waypoints: np.ndarray) -> np.ndarray:
    w = np.asarray(waypoints, dtype=np.float64)
    prev = np.vstack([np.zeros((1, 2)), w[:-1]])
    delta = w - prev
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    return np.concatenate([w, heading[:, None]], axis=1).astype(np.float32)


def build_visits(place_info: dict, index: dict, frames_by_token: dict) -> list[dict]:
    visits = []
    for visit in place_info["visits"]:
        found = frames_by_token.get((visit["log"], str(visit["token"])))
        if found is None:
            continue
        k, frame = found
        frames = index[visit["log"]]
        if k + 10 >= len(frames):
            continue
        pose = np.asarray(frame["pose"][:3], dtype=np.float64)
        future = np.stack(
            [to_local(np.asarray(frames[k + j]["pose"][:2]), pose) for j in range(1, H + 1)]
        )
        ego = np.asarray(frame["ego"], dtype=np.float64)
        visits.append(
            {
                "log": visit["log"],
                "token": str(frame["token"]),
                "k": k,
                "pose": pose,
                "future": future.tolist(),
                "speed": float(np.linalg.norm(ego[:2])),
                "accel": float(np.linalg.norm(ego[2:4])) if ego.size >= 4 else 0.0,
                "command": [int(v) for v in frame["cmd"]],
                "time": float(frame["ts"]) / 1e6,
                "path": frame["path"],
                "exposure": int(place_info["exposures"]),
            }
        )
    visits.sort(key=lambda item: item["time"])
    return visits


def collect_records(
    index: dict,
    place_index: dict,
    limit: int,
    min_exposure: int,
    memory_index: dict | None = None,
    memory_place_index: dict | None = None,
    max_dpos: float = 2.0,
    max_dyaw_deg: float = 10.0,
) -> list[dict]:
    frames_by_token = {}
    for log_name, frames in index.items():
        for k, frame in enumerate(frames):
            frames_by_token[(log_name, str(frame["token"]))] = (k, frame)

    memory_frames = frames_by_token
    if memory_index is not None and memory_index is not index:
        memory_frames = {}
        for log_name, frames in memory_index.items():
            for k, frame in enumerate(frames):
                memory_frames[(log_name, str(frame["token"]))] = (k, frame)

    records = []
    for place_key, info in place_index.items():
        if info["exposures"] < max(min_exposure, 2):
            continue
        targets = build_visits(info, index, frames_by_token)
        if len(targets) < 1:
            continue
        if memory_place_index is None:
            pool = targets
            same_split = True
        else:
            memory_info = memory_place_index.get(place_key)
            if memory_info is None:
                continue
            pool = build_visits(memory_info, memory_index, memory_frames)
            same_split = False
        if not pool:
            continue

        for target in targets:
            past = []
            for memory in pool:
                if memory["log"] == target["log"]:
                    continue
                dt = target["time"] - memory["time"]
                if same_split and dt < 60.0:
                    continue
                if not same_split and abs(dt) < 60.0:
                    continue
                dpos = float(np.linalg.norm(to_local(memory["pose"][:2][None, :], target["pose"])[0]))
                dyaw = ang_diff(memory["pose"][2], target["pose"][2])
                ratio = memory["speed"] / max(target["speed"], 0.1)
                same_cmd = memory["command"] == target["command"]
                if dpos > max_dpos or dyaw > math.radians(max_dyaw_deg) or not same_cmd:
                    continue
                if not (0.5 <= ratio <= 2.0):
                    continue
                traj = to_local(
                    to_global(np.asarray(memory["future"], dtype=np.float64), memory["pose"]),
                    target["pose"],
                )
                past.append(
                    {
                        "traj": traj.tolist(),
                        "dpos": dpos,
                        "dyaw": dyaw,
                        "dt": dt,
                        "speed_ratio": ratio,
                        "ade": float(np.linalg.norm(traj - np.asarray(target["future"]), axis=1).mean()),
                        "log": memory["log"],
                        "token": memory["token"],
                        "k": memory["k"],
                    }
                )
            if not past:
                continue
            past.sort(key=lambda item: (item["dpos"], item["dt"]))
            best = past[0]
            records.append(
                {
                    "place": place_key,
                    "log": target["log"],
                    "token": target["token"],
                    "time": target["time"],
                    "exposure": target["exposure"],
                    "path": target["path"],
                    "speed": target["speed"],
                    "accel": target["accel"],
                    "command": target["command"],
                    "n_mem": len(past),
                    "dpos": best["dpos"],
                    "dyaw": best["dyaw"],
                    "dt": best["dt"],
                    "speed_ratio": best["speed_ratio"],
                    "mem_traj": best["traj"],
                    "mem_ade": best["ade"],
                    "mem_log": best["log"],
                    "mem_token": best["token"],
                    "mem_k": best["k"],
                    "future": target["future"],
                    "ego": [float(v) for v in np.asarray(index[target["log"]][target["k"]]["ego"])],
                }
            )
        if limit and len(records) >= limit:
            break
    return records


def features_of(record: dict) -> np.ndarray:
    # Exposure enters in log space: memory reliability saturates after a few
    # revisits, and raw counts are extremely skewed (2 to thousands). The time
    # gap is signed when the memory visit comes from another split, so only its
    # magnitude is a reliability cue.
    gap_hours = abs(float(record["dt"])) / 3600.0
    return np.array(
        [
            float(np.log10(1.0 + record["exposure"])),
            float(record["n_mem"]),
            float(record["dpos"]),
            float(record["dyaw"]),
            float(np.log10(1.0 + gap_hours)),
            float(record["speed_ratio"]),
            float(record["speed"]),
            float(record["accel"]),
        ],
        dtype=np.float64,
    )


def rows_from_cache(directory: str, records: list[dict]):
    """Reload scored rows so the gate can be refit without rerunning the model."""
    by_token = {record["token"]: record for record in records}
    rows, kept = [], []
    for path in sorted(Path(directory).glob("*.json")):
        if path.name in ("summary.json", "gate_meta.json"):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            row = json.load(handle)
        record = by_token.get(row.get("token", ""))
        if record is None:
            continue
        rows.append(row)
        kept.append(record)
    return rows, kept


EXPOSURE_BUCKETS = ((2, 2), (3, 4), (5, 8), (9, 20), (21, 10**9))


def stratified_sample(records: list[dict], limit: int) -> list[dict]:
    """Spread ``limit`` records evenly over place exposure buckets.

    The injection strength has to depend on how often a place was visited
    before, which is only observable when the training sample covers rarely
    visited places as well. A plain prefix cut would keep the most familiar
    visits only.
    """
    if len(records) <= limit:
        return list(records)
    buckets = [[] for _ in EXPOSURE_BUCKETS]
    for record in records:
        for index, (lo, hi) in enumerate(EXPOSURE_BUCKETS):
            if lo <= record["exposure"] <= hi:
                buckets[index].append(record)
                break
    per_bucket = max(limit // len(EXPOSURE_BUCKETS), 1)
    picked = []
    for bucket in buckets:
        take = min(per_bucket, len(bucket))
        if take < 1:
            continue
        index = np.linspace(0, len(bucket) - 1, take).round().astype(int)
        picked.extend(bucket[i] for i in index)
    picked_ids = {id(record) for record in picked}
    if len(picked) < limit:
        # Buckets can be short (for example when no test place is visited more
        # than 20 times); top up from the remaining records.
        leftover = [record for record in records if id(record) not in picked_ids]
        take = min(limit - len(picked), len(leftover))
        if take:
            index = np.linspace(0, len(leftover) - 1, take).round().astype(int)
            picked.extend(leftover[i] for i in index)
    picked.sort(key=lambda record: (record["exposure"], record["time"]))
    if len(picked) > limit:
        index = np.linspace(0, len(picked) - 1, limit).round().astype(int)
        picked = [picked[i] for i in index]
    log(
        "stratified records: n={} exposure={}".format(
            len(picked),
            {f"{lo}-{hi if hi < 10**9 else 'inf'}": sum(lo <= r["exposure"] <= hi for r in picked)
             for lo, hi in EXPOSURE_BUCKETS},
        )
    )
    return picked


def build_metric_cache_helpers(split: str):
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(NAVSIM_DATA_ROOT, "maps"))
    from navsim.common.dataclasses import SceneFilter, SensorConfig, Trajectory
    from navsim.common.dataloader import SceneLoader
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    meta = os.path.join(NAVSIM_DATA_ROOT, "navsim_logs", split)
    maps = os.path.join(NAVSIM_DATA_ROOT, "maps")
    sampling = TrajectorySampling(num_poses=H, interval_length=0.5)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling)
    processor = MetricCacheProcessor(cache_path=NAVSIM_METRIC_CACHE, force_feature_computation=False)

    class Scorer:
        def __init__(self):
            self._loader = None
            self._tokens = set()

        def _ensure(self, log_name: str, token: str):
            if self._loader is None or log_name not in self._loader_logs:
                scene_filter = SceneFilter(
                    num_history_frames=4,
                    num_future_frames=10,
                    frame_interval=1,
                    has_route=True,
                    log_names=[log_name],
                )
                self._loader = SceneLoader(
                    data_path=Path(meta),
                    sensor_blobs_path=None,
                    scene_filter=scene_filter,
                    sensor_config=SensorConfig.build_no_sensors(),
                )
                self._loader_logs = {log_name}
                self._tokens = set(self._loader.tokens)

        def score(self, log_name: str, token: str, waypoints: np.ndarray) -> float:
            self._ensure(log_name, token)
            if token not in self._tokens:
                raise KeyError(token)
            scene = self._loader.get_scene_from_token(token)
            scenario = NavSimScenario(scene, map_root=maps, map_version="nuplan-maps-v1.0")
            processor.compute_metric_cache(scenario)
            hits = list(Path(NAVSIM_METRIC_CACHE).rglob(f"{token}/metric_cache.pkl"))
            if not hits:
                raise RuntimeError(f"metric cache missing for {token}")
            import lzma

            with open(hits[0], "rb") as handle:
                metric_cache = pickle.loads(lzma.decompress(handle.read()))
            poses = waypoints_to_poses(np.asarray(waypoints, dtype=np.float32))
            result = pdm_score(
                metric_cache,
                Trajectory(poses=poses, trajectory_sampling=sampling),
                sampling,
                simulator,
                scorer,
            )
            return float(result.score)

    return Scorer()


def load_model(size=(384, 672), prompt: str = FIXED_PROMPT, checkpoint: str = ""):
    from dcrm.host import SimWAMHost, SimWAMHostConfig

    cfg = SimWAMHostConfig(
        n_samples=1,
        video_size=size,
        load_text_encoder=bool(prompt),
        prompt=prompt or None,
    )
    if checkpoint:
        cfg.checkpoint = checkpoint
    host = SimWAMHost(cfg).load()
    return host


def open_host_scorer(args):
    host = load_model(
        prompt="" if args.no_text_encoder else args.prompt,
        checkpoint=args.checkpoint,
    )
    scorer = build_metric_cache_helpers(args.split)
    log(f"model+scorer ready records={args.limit or 'all'}")
    return host, scorer


def evaluate_records(host, scorer, records, output_dir, gate=None, threshold=0.5, alpha_gate=None):
    rows, kept = [], []
    for number, record in enumerate(records):
        try:
            row = score_record(
                host, scorer, record, gate, threshold, alpha_gate=alpha_gate
            )
        except KeyError:
            log(f"skip {record['token']}: not a valid PDM token")
            continue
        rows.append(row)
        kept.append(record)
        log(
            f"{number + 1}/{len(records)} {record['place']} base={row['base_mean']:.3f} "
            f"mem={row['mem']:.3f}"
            + (f" p={row.get('gate_prob', 0):.2f}" if gate else "")
            + (f" alpha={row.get('alpha', 0):.2f}" if alpha_gate is not None else "")
        )
        with open(os.path.join(output_dir, f"{record['token']}.json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle)
    return rows, kept


def _memory_policy(host, scorer, record: dict, image, proprio, alpha: float, steps: int):
    """Score the memory-initialized action flow at one injection strength."""
    from dcrm.rollout import infer_action_with_prior

    model = host._model
    context = host._context[None]
    context_mask = host._context_mask[None]
    prior_action = torch.from_numpy(traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32)))
    action = np.asarray(
        infer_action_with_prior(
            model,
            image,
            context,
            context_mask,
            priors=[prior_action],
            start_sigmas=[1.0 - float(alpha)],
            steps=steps,
            proprio=proprio,
        )[0].float().cpu(),
        dtype=np.float32,
    )
    traj = action_to_traj(action)
    score = scorer.score(record["log"], record["token"], traj)
    future = np.asarray(record["future"], dtype=np.float64)
    return float(score), float(trajectory_ade(traj, future))


def score_record(
    host,
    scorer,
    record: dict,
    gate=None,
    threshold: float = 0.5,
    alpha_gate=None,
) -> dict:
    model = host._model
    device = host.cfg.device
    context = host._context[None]
    context_mask = host._context_mask[None]

    image = host._preprocess(record["path"])
    ego8 = np.concatenate(
        [np.asarray(record["ego"], dtype=np.float32), np.asarray(record["command"], dtype=np.float32)]
    )
    proprio = torch.from_numpy(ego8).to(device=device)

    base = np.asarray(
        model.infer_action(
            prompt=None,
            input_image=image,
            action_horizon=H,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=BASE_STEPS,
            seed=0,
            num_samples=N_SAMPLES,
        )["action"],
        dtype=np.float32,
    )
    base_trajs = [action_to_traj(item) for item in base]
    base_scores = [scorer.score(record["log"], record["token"], traj) for traj in base_trajs]

    future = np.asarray(record["future"], dtype=np.float64)
    steps = alpha_gate.steps if alpha_gate is not None else ALPHA_STEPS
    mem_score, mem_ade = _memory_policy(host, scorer, record, image, proprio, ALPHA_REF, steps)
    row = {
        "place": record["place"],
        "log": record["log"],
        "token": record["token"],
        "exposure": record["exposure"],
        "base_mean": float(np.mean(base_scores)),
        "base_max": float(np.max(base_scores)),
        "mem": float(mem_score),
        "base_ade": float(np.mean([trajectory_ade(t, future) for t in base_trajs])),
        "mem_ade": float(mem_ade),
        "mem_prior_ade": float(record["mem_ade"]),
    }
    if gate is not None:
        prob = float(gate.predict_proba(features_of(record)[None, :])[0])
        row["gate_prob"] = prob
        row["gated"] = float(mem_score if prob >= threshold else np.mean(base_scores))
        row["gated_max"] = float(mem_score if prob >= threshold else np.max(base_scores))
    if alpha_gate is not None:
        alpha = float(alpha_gate.predict_alpha(features_of(record)[None, :])[0])
        row["alpha"] = alpha
        score, ade = _memory_policy(host, scorer, record, image, proprio, alpha, steps)
        row["mem_alpha"] = score
        row["alpha_ade"] = ade
    return row


def summarize(rows: list[dict]) -> dict:
    def mean(key):
        return round(float(np.mean([row[key] for row in rows])), 4) if rows else 0.0

    out = {
        "n": len(rows),
        "base_mean": mean("base_mean"),
        "base_max": mean("base_max"),
        "mem": mean("mem"),
        "base_ade": mean("base_ade"),
        "mem_ade": mean("mem_ade"),
        "mem_prior_ade": mean("mem_prior_ade"),
        "mem_wins": int(sum(row["mem"] > row["base_mean"] for row in rows)),
    }
    if rows and "gated" in rows[0]:
        out["gated"] = mean("gated")
        out["gated_max"] = mean("gated_max")
        out["gate_on"] = int(sum(row["gate_prob"] >= 0.5 for row in rows))
    if rows and "mem_alpha" in rows[0]:
        out["mem_alpha"] = mean("mem_alpha")
        out["alpha_mean"] = mean("alpha")
        out["alpha_min"] = round(min(row["alpha"] for row in rows), 3)
        out["alpha_max"] = round(max(row["alpha"] for row in rows), 3)
        out["alpha_ade"] = mean("alpha_ade")
        out["alpha_wins"] = int(sum(row["mem_alpha"] > row["base_mean"] for row in rows))
        for lo, hi in EXPOSURE_BUCKETS:
            subset = [row for row in rows if lo <= row["exposure"] <= hi]
            if subset:
                out[f"exp{lo}-{hi if hi < 10**9 else 'inf'}"] = {
                    "n": len(subset),
                    "base": round(float(np.mean([r["base_mean"] for r in subset])), 4),
                    "mem": round(float(np.mean([r["mem"] for r in subset])), 4),
                    "gated": round(float(np.mean([r["mem_alpha"] for r in subset])), 4),
                    "alpha": round(float(np.mean([r["alpha"] for r in subset])), 3),
                }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("build", "train", "eval"), required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--place-index", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--records", default="")
    parser.add_argument("--gate", default="")
    parser.add_argument("--memory-index", default="", help="index that supplies memory visits (e.g. trainval for test)")
    parser.add_argument("--memory-place-index", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-exposure", type=int, default=2)
    parser.add_argument("--max-dpos", type=float, default=2.0)
    parser.add_argument("--max-dyaw-deg", type=float, default=10.0)
    parser.add_argument("--checkpoint", default="", help="override SimWAM checkpoint path")
    parser.add_argument("--threshold", type=float, default=None, help="gate decision threshold (default: from gate_meta.json)")
    parser.add_argument("--strength-model", default="", help="AlphaGate npz trained by scripts/train_gate_alpha.py")
    parser.add_argument("--stratify", action="store_true", help="sample records evenly over exposure buckets")
    parser.add_argument("--rows", default="", help="refit from cached per-visit rows instead of scoring again")
    parser.add_argument("--prompt", default=FIXED_PROMPT)
    parser.add_argument("--no-text-encoder", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.mode == "build":
        index = json.load(open(args.index, encoding="utf-8"))
        places = json.load(open(args.place_index, encoding="utf-8"))["places"]
        memory_index = json.load(open(args.memory_index, encoding="utf-8")) if args.memory_index else None
        memory_places = (
            json.load(open(args.memory_place_index, encoding="utf-8"))["places"]
            if args.memory_place_index
            else None
        )
        records = collect_records(
            index,
            places,
            args.limit,
            args.min_exposure,
            memory_index,
            memory_places,
            max_dpos=args.max_dpos,
            max_dyaw_deg=args.max_dyaw_deg,
        )
        path = args.records or os.path.join(args.out, f"records_{args.split}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(records, handle)
        log(f"records={len(records)} -> {path}")
        return

    records = json.load(open(args.records, encoding="utf-8"))
    if args.limit and len(records) > args.limit:
        if args.stratify:
            records = stratified_sample(records, args.limit)
        else:
            step = max(len(records) // args.limit, 1)
            records = records[::step][: args.limit]

    if args.mode == "train":
        if args.rows:
            rows, kept = rows_from_cache(args.rows, records)
            log(f"cached rows={len(rows)} from {args.rows}")
        else:
            host, scorer = open_host_scorer(args)
            rows, kept = evaluate_records(host, scorer, records, args.out)
        labels = np.asarray([1.0 if row["mem"] > row["base_mean"] else 0.0 for row in rows])
        feats = np.stack([features_of(record) for record in kept])
        gate = LogisticGate(l2=1e-2, lr=0.2, epochs=2000)

        # Hold out every fifth place to pick the decision threshold; refit on all.
        places = sorted({record["place"] for record in kept})
        val_places = set(places[::5])
        val_mask = np.asarray([record["place"] in val_places for record in kept])
        fit_mask = ~val_mask
        threshold, val_score = 0.5, None
        if fit_mask.sum() >= 10 and val_mask.sum() >= 5:
            gate.fit(feats[fit_mask], labels[fit_mask])
            probs = gate.predict_proba(feats[val_mask])
            val_rows = [row for row, use in zip(rows, val_mask) if use]
            best = None
            for candidate in np.arange(0.1, 0.91, 0.05):
                score = float(
                    np.mean(
                        [
                            row["mem"] if prob >= candidate else row["base_mean"]
                            for row, prob in zip(val_rows, probs)
                        ]
                    )
                )
                if best is None or score > best[0]:
                    best = (score, float(candidate))
            val_score, threshold = best
        gate = gate.fit(feats, labels)
        gate_path = args.gate or os.path.join(args.out, "gate.npz")
        gate.save(gate_path)
        with open(os.path.join(args.out, "gate_meta.json"), "w", encoding="utf-8") as handle:
            json.dump({"threshold": threshold, "val_gated_pdms": val_score}, handle, indent=1)
        probs = gate.predict_proba(feats)
        acc = float(np.mean((probs >= threshold) == (labels > 0.5)))

        summary = {
            "split": args.split,
            "n": len(rows),
            "positive_rate": round(float(labels.mean()), 3),
            "train_accuracy": round(acc, 3),
            "threshold": round(float(threshold), 3),
            "val_gated_pdms": None if val_score is None else round(float(val_score), 4),
            "gate": gate_path,
            **summarize(rows),
        }
        with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=1)
        log(json.dumps(summary, indent=1))
        return

    gate = LogisticGate.load(args.gate) if args.gate else None
    threshold = args.threshold
    if threshold is None and args.gate:
        meta_path = os.path.join(os.path.dirname(args.gate), "gate_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as handle:
                threshold = float(json.load(handle)["threshold"])
    threshold = 0.5 if threshold is None else float(threshold)
    alpha_gate = AlphaGate.load(args.strength_model) if args.strength_model else None
    host, scorer = open_host_scorer(args)
    rows, _ = evaluate_records(
        host,
        scorer,
        records,
        args.out,
        gate=gate,
        threshold=threshold,
        alpha_gate=alpha_gate,
    )
    summary = {"split": args.split, "threshold": round(threshold, 3), **summarize(rows)}
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
