"""PDM evaluation: does memory re-ranking improve SimWAM's action candidates?

For places with >=3 visits, hold out whole places, fit ``MemoryPolicy`` on the
remaining places, generate SimWAM action candidates for a held-out visit, and
compare, under the real NAVSIM PDM scorer:

  simwam_first    candidate 0 (no selection)
  simwam_mean     expected score of a uniformly random candidate
  memory_rerank   candidate most compatible with the memory prior
  memory_prior    MemoryPolicy trajectory alone
  memory_mode     most CV-compatible consolidated memory mode
  cv              constant velocity
  oracle_cand     best candidate by PDM (headroom reference)
"""

from __future__ import annotations

import argparse
import glob
import json
import lzma
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.paths import (
    NAVSIM_DATA_ROOT,
    NAVSIM_EXP_ROOT,
    NAVSIM_METRIC_CACHE,
    NAVSIM_V1_ROOT,
    OUTPUTS_ROOT,
    SIMWAM_SRC,
    clip_index_path,
    result_path,
)

sys.path.insert(0, NAVSIM_V1_ROOT)
sys.path.insert(0, SIMWAM_SRC)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts"))
sys.path.insert(0, os.path.join(OUTPUTS_ROOT, "rfwm"))

DATA_ROOT = NAVSIM_DATA_ROOT
META = os.path.join(DATA_ROOT, "navsim_logs", "trainval")
MAPS = os.path.join(DATA_ROOT, "maps")
MCACHE = NAVSIM_METRIC_CACHE
INDEX = clip_index_path("trainval")
OUT_DIR = result_path("memory_policy_pdm")

os.environ.setdefault("NUPLAN_MAPS_ROOT", MAPS)
os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
os.environ.setdefault("OPENSCENE_DATA_ROOT", DATA_ROOT)
os.environ.setdefault("NAVSIM_EXP_ROOT", NAVSIM_EXP_ROOT)

from navsim.common.dataclasses import SceneFilter, SensorConfig, Trajectory
from navsim.common.dataloader import SceneLoader
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from dcrm.adapters.openscene import ObservedFrame
from dcrm.eval.metrics import ade as trajectory_ade
from dcrm.host_simwam import SimWAMHost, SimWAMHostConfig
from dcrm.rfwm.decision.memory_policy import MemoryPolicy
from dcrm.experiments.memory import build_samples, load_visits

COMPONENTS = ("NC", "DAC", "TTC", "EP", "DDC", "COMFORT")
FIXED_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Based on the past 2 seconds videos, predict and generate the next 4 seconds of "
    "realistic driving continuation, Maintain temporal consistency, stable camera "
    "perspective, natural motion flow without jitter or artifacts, clear details, and "
    "realistic physics. "
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def waypoints_to_poses(waypoints: np.ndarray) -> np.ndarray:
    w = np.asarray(waypoints, dtype=np.float64)
    prev = np.vstack([np.zeros((1, 2)), w[:-1]])
    delta = w - prev
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    return np.concatenate([w, heading[:, None]], axis=1).astype(np.float32)


def load_metric_cache(token: str):
    hits = glob.glob(os.path.join(MCACHE, "**", token, "metric_cache.pkl"), recursive=True)
    if not hits:
        return None
    with open(hits[0], "rb") as f:
        return pickle.loads(lzma.decompress(f.read()))


def pose_of(rec) -> np.ndarray:
    t = rec.get("ego2global_translation", [0.0, 0.0, 0.0])
    q = rec.get("ego2global_rotation", [1.0, 0.0, 0.0, 0.0])
    w, x, y, z = [float(v) for v in q[:4]]
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return np.array([float(t[0]), float(t[1]), np.sin(yaw), np.cos(yaw)], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--places", type=int, default=16)
    ap.add_argument("--max-queries", type=int, default=16)
    ap.add_argument("--targets-per-place", type=int, default=2)
    ap.add_argument("--min-exposure", type=int, default=3)
    ap.add_argument("--text", action="store_true", help="load the T5 encoder and use the training prompt")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = json.load(open(INDEX))
    frames_by_token = {}
    for lg, frames in index.items():
        for fr in frames:
            frames_by_token[(lg, str(fr["token"]))] = fr

    places = load_visits(META, INDEX, 20.0, 8, 2)
    samples = build_samples(places, max_mem=10)
    samples = [s for s in samples if "log" in s and "token" in s]
    log(f"places={len(places)} samples={len(samples)}")

    eval_places = sorted(
        [k for k, v in places.items() if len(v) >= args.min_exposure],
        key=lambda k: (-len(places[k]), k),
    )[: args.places]
    eval_set = set(eval_places)
    train_samples = [s for s in samples if s["place"] not in eval_set]
    log(f"eval_places={len(eval_places)} train_samples={len(train_samples)}")
    policy = MemoryPolicy(alpha=10.0).fit(train_samples)

    by_place = {}
    for s in samples:
        if s["place"] in eval_set:
            by_place.setdefault(s["place"], []).append(s)
    targets = []
    for p in eval_places:
        ss = sorted(by_place.get(p, []), key=lambda s: -s["time"])
        targets.extend(ss[: args.targets_per_place])
    tokens = [s["token"] for s in targets]
    logs = sorted({s["log"] for s in targets})
    log(f"candidate targets={len(tokens)} logs={len(logs)}")

    sf = SceneFilter(
        num_history_frames=4,
        num_future_frames=10,
        frame_interval=1,
        has_route=True,
        log_names=logs,
        tokens=tokens,
    )
    loader = SceneLoader(
        data_path=Path(META),
        sensor_blobs_path=None,
        scene_filter=sf,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    valid = set(loader.tokens)
    picked = [s for s in targets if s["token"] in valid]
    if len(picked) > args.max_queries:
        step = max(len(picked) // args.max_queries, 1)
        picked = picked[::step][: args.max_queries]
    log(f"pdm-valid queries={len(picked)}")

    sampling = TrajectorySampling(num_poses=8, interval_length=0.5)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling)
    processor = MetricCacheProcessor(cache_path=MCACHE, force_feature_computation=False)

    host = SimWAMHost(
        SimWAMHostConfig(
            n_samples=8,
            num_inference_steps=20,
            video_size=(384, 672),
            load_text_encoder=args.text,
            prompt=FIXED_PROMPT if args.text else None,
        )
    ).load()
    log(f"model ready (text={args.text})")

    records_cache = {}

    def records(log_name):
        if log_name not in records_cache:
            with open(os.path.join(META, f"{log_name}.pkl"), "rb") as f:
                records_cache[log_name] = pickle.load(f)
        return records_cache[log_name]

    def score_wp(mc, wp):
        poses = waypoints_to_poses(np.asarray(wp, dtype=np.float32))
        res = pdm_score(mc, Trajectory(poses=poses, trajectory_sampling=sampling), sampling, simulator, scorer)
        comp = [
            float(res.no_at_fault_collisions),
            float(res.drivable_area_compliance),
            float(res.time_to_collision_within_bound),
            float(res.ego_progress),
            float(res.driving_direction_compliance),
            float(res.comfort),
        ]
        return float(res.score), comp

    agg = {}
    rows = []
    for qi, s in enumerate(picked):
        out_path = os.path.join(args.out, f"{s['token']}.json")
        if os.path.exists(out_path):
            rows.append(json.load(open(out_path)))
            continue
        try:
            scene = loader.get_scene_from_token(s["token"])
            scenario = NavSimScenario(scene, map_root=MAPS, map_version="nuplan-maps-v1.0")
            processor.compute_metric_cache(scenario)
            mc = load_metric_cache(s["token"])
            if mc is None:
                raise RuntimeError("metric cache missing")

            fr = frames_by_token[(s["log"], s["token"])]
            recs = records(s["log"])
            i = int(fr["i"])
            frame = ObservedFrame(
                log_name=s["log"],
                frame_id=s["token"],
                image_path=fr["path"],
                ego=np.concatenate([np.asarray(fr["ego"], dtype=np.float32), np.asarray(fr["cmd"], dtype=np.float32)]),
                pose=pose_of(recs[i]),
                timestamp=int(fr.get("ts", 0)),
            )
            out = host.run(frame)
            cands = [np.asarray(c.waypoints, dtype=np.float32) for c in out.candidates]

            prior = policy.predict([s])[0].reshape(8, 2).astype(np.float32)
            mode = np.asarray(s["mode"], dtype=np.float32).reshape(8, 2)
            cv = np.asarray(s["cv"], dtype=np.float32).reshape(8, 2)

            cand_pdm = [score_wp(mc, c) for c in cands]
            cand_scores = np.array([c[0] for c in cand_pdm])
            compat = np.array([-float(np.linalg.norm(c - prior, axis=1).mean()) for c in cands])
            sel = int(np.argmax(compat))
            oracle = int(np.argmax(cand_scores))

            gt = np.asarray(s["target"], dtype=np.float32).reshape(8, 2)

            def ade(wp):
                return trajectory_ade(np.asarray(wp, dtype=np.float32), gt)

            prior_pdm = score_wp(mc, prior)
            mode_pdm = score_wp(mc, mode)
            cv_pdm = score_wp(mc, cv)

            methods = {
                "simwam_first": {"pdm": cand_scores[0], "comp": cand_pdm[0][1], "ade": ade(cands[0])},
                "simwam_mean": {"pdm": float(cand_scores.mean()), "comp": None, "ade": float(np.mean([ade(c) for c in cands]))},
                "memory_rerank": {"pdm": cand_scores[sel], "comp": cand_pdm[sel][1], "ade": ade(cands[sel])},
                "memory_prior": {"pdm": prior_pdm[0], "comp": prior_pdm[1], "ade": ade(prior)},
                "memory_mode": {"pdm": mode_pdm[0], "comp": mode_pdm[1], "ade": ade(mode)},
                "cv": {"pdm": cv_pdm[0], "comp": cv_pdm[1], "ade": ade(cv)},
                "oracle_cand": {"pdm": cand_scores[oracle], "comp": cand_pdm[oracle][1], "ade": ade(cands[oracle])},
            }
            row = {
                "token": s["token"],
                "log": s["log"],
                "place": s["place"],
                "exposure": s["exposure"],
                "selected_rank": int((cand_scores > cand_scores[sel]).sum()),
                "methods": methods,
            }
            with open(out_path, "w") as f:
                json.dump(row, f)
            rows.append(row)
            log(
                f"{qi + 1}/{len(picked)} {s['log'][-8:]}/{s['token'][:6]} exp={s['exposure']} "
                f"first={methods['simwam_first']['pdm']:.3f} rerank={methods['memory_rerank']['pdm']:.3f} "
                f"prior={methods['memory_prior']['pdm']:.3f} oracle={methods['oracle_cand']['pdm']:.3f}"
            )
        except Exception as exc:
            log(f"FAILED {s['token'][:8]}: {exc}")

    if not rows:
        log("no successful queries")
        return
    for name in rows[0]["methods"]:
        vals = [r["methods"][name] for r in rows]
        agg[name] = {
            "pdm": round(float(np.mean([v["pdm"] for v in vals])), 4),
            "ade": round(float(np.mean([v["ade"] for v in vals])), 3),
        }
    agg["n_queries"] = len(rows)
    agg["selected_rank_mean"] = round(float(np.mean([r["selected_rank"] for r in rows])), 2)
    result = {"aggregate": agg, "per_token": rows}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(result, f, indent=1)
    log("AGG " + json.dumps(agg))


if __name__ == "__main__":
    main()
