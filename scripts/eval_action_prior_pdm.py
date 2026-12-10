"""PDM evaluation of memory priors injected into action generation.

Same 16 held-out high-exposure places as the re-ranking experiment.  Compares:

  base_K20        SimWAM action sampling from noise, 20 steps (8 samples)
  base_K4         same, 4 steps
  mem_init_K2     flow ODE initialized from the MemoryPolicy prior (t0=0.4)
  mem_init_K4     same with 4 steps
  mem_modes_*     initialization from consolidated memory modes
  mixed_pool      memory-initialized + random candidates in one pool

Metrics: NAVSIM PDMS + ADE to the human future, per token and aggregated.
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
OUT_DIR = result_path("action_prior_pdm")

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
from dcrm.rollout_joint import infer_action_with_prior
from dcrm.rfwm.decision.memory_policy import MemoryPolicy
from dcrm.experiments.memory import build_samples, load_visits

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


def traj_to_action(traj: np.ndarray) -> np.ndarray:
    traj = np.asarray(traj, dtype=np.float32)
    prev = np.vstack([np.zeros((1, 2), dtype=np.float32), traj[:-1]])
    d = traj - prev
    h = np.arctan2(d[:, 1], d[:, 0])
    a0 = 2.0 * (traj[:, 0] + 1.57) / 66.74 - 1.0
    a1 = 2.0 * (traj[:, 1] + 19.68) / 42.00 - 1.0
    a2 = 2.0 * (h + 1.67) / 3.53 - 1.0
    return np.clip(np.stack([a0, a1, a2], axis=-1), -1.2, 1.2).astype(np.float32)


def action_to_traj(action: np.ndarray) -> np.ndarray:
    a = np.asarray(action, dtype=np.float32)
    x = (a[:, 0] + 1.0) / 2.0 * 66.74 - 1.57
    y = (a[:, 1] + 1.0) / 2.0 * 42.00 - 19.68
    return np.stack([x, y], axis=-1).astype(np.float32)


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
    ap.add_argument("--t0a", type=float, default=0.4)
    ap.add_argument("--outcomes", default=result_path("memory_outcomes_trainval.json"))
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    index = json.load(open(INDEX))
    frames_by_token = {(lg, str(fr["token"])): fr for lg, frames in index.items() for fr in frames}
    outcomes = json.load(open(args.outcomes)) if os.path.exists(args.outcomes) else None
    places = load_visits(META, INDEX, 20.0, 8, 2, outcomes=outcomes)
    samples = [s for s in build_samples(places, max_mem=10) if "log" in s]
    log(f"places={len(places)} samples={len(samples)}")

    eval_places = sorted(
        [k for k, v in places.items() if len(v) >= args.min_exposure],
        key=lambda k: (-len(places[k]), k),
    )[: args.places]
    eval_set = set(eval_places)
    policy = MemoryPolicy(alpha=10.0).fit([s for s in samples if s["place"] not in eval_set])

    by_place = {}
    for s in samples:
        if s["place"] in eval_places:
            by_place.setdefault(s["place"], []).append(s)
    targets = []
    for p in eval_places:
        ss = sorted(by_place.get(p, []), key=lambda s: -s["time"])
        targets.extend(ss[: args.targets_per_place])
    sf = SceneFilter(
        num_history_frames=4, num_future_frames=10, frame_interval=1,
        has_route=True, log_names=sorted({s["log"] for s in targets}), tokens=[s["token"] for s in targets],
    )
    loader = SceneLoader(
        data_path=Path(META), sensor_blobs_path=None, scene_filter=sf,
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
            n_samples=1, num_inference_steps=20, video_size=(384, 672),
            load_text_encoder=True, prompt=FIXED_PROMPT,
        )
    ).load()
    model = host._model
    device = host.cfg.device
    ctx = host._context
    ctx_mask = host._context_mask
    log("model ready (text)")

    records_cache = {}

    def records(log_name):
        if log_name not in records_cache:
            with open(os.path.join(META, f"{log_name}.pkl"), "rb") as f:
                records_cache[log_name] = pickle.load(f)
        return records_cache[log_name]

    def score_wp(mc, wp):
        poses = waypoints_to_poses(np.asarray(wp, dtype=np.float32))
        res = pdm_score(mc, Trajectory(poses=poses, trajectory_sampling=sampling), sampling, simulator, scorer)
        return float(res.score)

    def modes_of(sample, limit=3):
        from sklearn.cluster import KMeans

        trajs = [c["traj"] for c in sample["cands"]]
        if len(trajs) < 2:
            return []
        arr = np.stack(trajs)
        k = min(limit, len(trajs))
        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(arr.reshape(len(arr), -1))
        return list(km.cluster_centers_.reshape(k, 8, 2))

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
            image = host._preprocess(fr["path"])
            ego8 = np.concatenate([np.asarray(fr["ego"], dtype=np.float32), np.asarray(fr["cmd"], dtype=np.float32)])
            proprio = torch.from_numpy(ego8).to(device=device)

            base20 = np.asarray(model.infer_action(
                prompt=None, input_image=image, action_horizon=8, proprio=proprio,
                context=ctx, context_mask=ctx_mask, num_inference_steps=20, seed=0, num_samples=8,
            )["action"], dtype=np.float32)
            base4 = np.asarray(model.infer_action(
                prompt=None, input_image=image, action_horizon=8, proprio=proprio,
                context=ctx, context_mask=ctx_mask, num_inference_steps=4, seed=0, num_samples=8,
            )["action"], dtype=np.float32)

            prior_traj = policy.predict([s])[0].reshape(8, 2)
            prior_action = torch.from_numpy(traj_to_action(prior_traj))
            modes = modes_of(s)
            mode_actions = [traj_to_action(m) for m in modes]

            mem_variants = {}
            for t0 in (0.1, 0.2, float(args.t0a)):
                key = f"mem_K2_t0{t0:g}"
                if key in mem_variants:
                    continue
                mem_variants[key] = np.asarray(infer_action_with_prior(
                    model, image, ctx, ctx_mask, priors=[prior_action], start_sigmas=[t0],
                    steps=2, proprio=proprio,
                ).float().cpu(), dtype=np.float32)
            mem_k2 = np.asarray(infer_action_with_prior(
                model, image, ctx, ctx_mask, priors=[prior_action], start_sigmas=[args.t0a],
                steps=2, proprio=proprio,
            ).float().cpu(), dtype=np.float32)
            mem_k4 = np.asarray(infer_action_with_prior(
                model, image, ctx, ctx_mask, priors=[prior_action], start_sigmas=[args.t0a],
                steps=4, proprio=proprio,
            ).float().cpu(), dtype=np.float32)

            priors_mixed = [prior_action] + [torch.from_numpy(a) for a in mode_actions]
            starts_mixed = [args.t0a] * len(priors_mixed)
            mem_rows = np.asarray(infer_action_with_prior(
                model, image, ctx, ctx_mask, priors=priors_mixed, start_sigmas=starts_mixed,
                steps=2, proprio=proprio,
            ).float().cpu(), dtype=np.float32)
            rand_rows = np.asarray(infer_action_with_prior(
                model, image, ctx, ctx_mask, priors=[None, None, None, None],
                start_sigmas=[1.0] * 4, steps=4, proprio=proprio,
            ).float().cpu(), dtype=np.float32)
            pool = np.concatenate([mem_rows, rand_rows], axis=0)

            gt = np.asarray(s["target"], dtype=np.float32).reshape(8, 2)

            def ade_of(a):
                return trajectory_ade(action_to_traj(a), gt)

            base_pdm = [score_wp(mc, action_to_traj(a)) for a in base20]
            base4_pdm = [score_wp(mc, action_to_traj(a)) for a in base4]
            mem_k2_pdm = score_wp(mc, action_to_traj(mem_k2[0]))
            mem_k4_pdm = score_wp(mc, action_to_traj(mem_k4[0]))
            variant_pdm = {k: score_wp(mc, action_to_traj(v[0])) for k, v in mem_variants.items()}
            mode_pdm = [score_wp(mc, action_to_traj(a)) for a in mem_rows[1:]]
            mode_ades = [ade_of(a) for a in mem_rows[1:]]
            pool_pdm = [score_wp(mc, action_to_traj(a)) for a in pool]

            prior_arr = prior_action.numpy()
            prior_pdm = score_wp(mc, prior_traj)
            blend_arr = 0.5 * (mem_k2[0] + prior_arr)

            def mean_or_zero(xs):
                return float(np.mean(xs)) if xs else 0.0

            best_mode = int(np.argmax(mode_pdm)) if mode_pdm else 0
            methods = {
                "base_K20_first": {"pdm": base_pdm[0], "ade": ade_of(base20[0])},
                "base_K20_mean": {"pdm": float(np.mean(base_pdm)), "ade": float(np.mean([ade_of(a) for a in base20]))},
                "base_K20_oracle": {"pdm": float(np.max(base_pdm)), "ade": ade_of(base20[int(np.argmax(base_pdm))])},
                "base_K4_mean": {"pdm": float(np.mean(base4_pdm)), "ade": float(np.mean([ade_of(a) for a in base4]))},
                "prior_direct": {"pdm": prior_pdm, "ade": ade_of(prior_arr)},
                "mem_init_K2": {"pdm": mem_k2_pdm, "ade": ade_of(mem_k2[0])},
                "mem_init_K4": {"pdm": mem_k4_pdm, "ade": ade_of(mem_k4[0])},
                "mem_blend_50": {"pdm": score_wp(mc, action_to_traj(blend_arr)), "ade": ade_of(blend_arr)},
                **{k: {"pdm": variant_pdm[k], "ade": ade_of(v[0])} for k, v in mem_variants.items()},
                "mem_modes_mean": {"pdm": mean_or_zero(mode_pdm), "ade": mean_or_zero(mode_ades)},
                "mem_modes_oracle": {
                    "pdm": float(np.max(mode_pdm)) if mode_pdm else 0.0,
                    "ade": mode_ades[best_mode] if mode_ades else 0.0,
                },
                "mixed_pool_mean": {"pdm": float(np.mean(pool_pdm)), "ade": float(np.mean([ade_of(a) for a in pool]))},
                "mixed_pool_oracle": {"pdm": float(np.max(pool_pdm)), "ade": ade_of(pool[int(np.argmax(pool_pdm))])},
            }
            lam_grid = {}
            for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
                a_lam = (1.0 - lam) * base20[0] + lam * prior_arr
                lam_grid[f"{lam:g}"] = {
                    "pdm": score_wp(mc, action_to_traj(a_lam)),
                    "ade": ade_of(a_lam),
                }
            features = {
                k: float(s.get(k, 0.0))
                for k in (
                    "exposure", "n_mem", "log_dt", "pose_dpos", "pose_dyaw",
                    "speed", "accel", "mode_prob", "mode_spread",
                    "mem_hard_brakes", "mem_min_accel", "mem_mean_speed",
                )
            }
            row = {
                "token": s["token"], "log": s["log"], "place": s["place"], "exposure": s["exposure"],
                "n_modes": len(modes), "methods": methods,
                "lambda_grid": lam_grid,
                "oracle_lambda": max(lam_grid, key=lambda k: lam_grid[k]["pdm"]),
                "features": features,
            }
            with open(out_path, "w") as f:
                json.dump(row, f)
            rows.append(row)
            log(
                f"{qi + 1}/{len(picked)} exp={s['exposure']} base20={methods['base_K20_first']['pdm']:.3f} "
                f"base20_or={methods['base_K20_oracle']['pdm']:.3f} memK2={mem_k2_pdm:.3f} "
                f"memK4={mem_k4_pdm:.3f} pool_or={methods['mixed_pool_oracle']['pdm']:.3f}"
            )
        except Exception as exc:
            log(f"FAILED {s['token'][:8]}: {exc}")

    if not rows:
        log("no successful queries")
        return
    agg = {}
    for name in rows[0]["methods"]:
        vals = [r["methods"][name] for r in rows]
        agg[name] = {
            "pdm": round(float(np.mean([v["pdm"] for v in vals])), 4),
            "ade": round(float(np.mean([v["ade"] for v in vals])), 3),
        }
    agg["n_queries"] = len(rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"aggregate": agg, "per_token": rows}, f, indent=1)
    log("AGG " + json.dumps(agg))


if __name__ == "__main__":
    main()
