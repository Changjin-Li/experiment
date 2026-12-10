"""Memory-augmented planning on small data (P1).

Design fixes:
  * non-leaky constant velocity: current velocity comes from the previous frame,
    not from the next (future) pose;
  * strict temporal ordering: a target only sees visits recorded before it, and
    optionally visits from other logs only;
  * candidate gating: memories must agree on start position, heading, speed and
    driving command before they become candidates;
  * residual memory: candidates are stored as corrections to the constant
    velocity prediction, aggregated with a weighted median, so a single wrong
    memory cannot move the whole trajectory;
  * ablations: state-only, raw memory, residual memory, mode statistics.

Evaluation is place-grouped K-fold; ADE/FDE in the target visit's frame.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


from dcrm.data.navsim import NavsimSceneSource, load_scene_filter, split_spec
from dcrm.eval.metrics import ade_fde
from dcrm.experiments.config import apply_defaults
from dcrm.experiments.memory import (
    DEFAULT_MAX_DPOS,
    DEFAULT_MIN_GAP_S,
    aggregate_features,
    build_samples,
    by_exposure,
    candidate_rows,
    load_visits,
)
from dcrm.experiments.provenance import save_json
from dcrm.paths import clip_index_path, result_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="", help="YAML preset applied as defaults")
    ap.add_argument("--split", default="mini")
    ap.add_argument("--version", choices=("v1", "v2"), default=None)
    ap.add_argument("--index", default="", help="clip index JSON; defaults to the split index")
    ap.add_argument("--out", default="")
    ap.add_argument("--scene-filter", default="")
    ap.add_argument("--cell-size", type=float, default=20.0)
    ap.add_argument("--heading-bins", type=int, default=8)
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--max-mem", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-gap", type=float, default=DEFAULT_MIN_GAP_S,
                    help="minimum seconds between a memory and the target")
    ap.add_argument("--max-gap-days", type=float, default=30.0,
                    help="maximum memory age in days")
    ap.add_argument("--max-dpos", type=float, default=DEFAULT_MAX_DPOS,
                    help="maximum start-position offset in meters")
    ap.add_argument("--max-dyaw-deg", type=float, default=10.0,
                    help="maximum heading difference in degrees")
    ap.add_argument("--speed-ratio", default="0.5,2.0",
                    help="accepted memory/target speed ratio range")
    ap.add_argument("--alphas", default="0.25,0.5,1.0",
                    help="residual shrinkage factors used for the candidate pool")
    ap.add_argument("--exclude-same-log", action="store_true",
                    help="drop memories recorded in the same log as the target")
    pre, _ = ap.parse_known_args()
    if pre.config:
        apply_defaults(ap, pre.config)
    args = ap.parse_args()

    index_path = args.index or clip_index_path(args.split, args.version)

    alphas = tuple(float(value) for value in args.alphas.split(",") if value.strip())
    speed_ratio = tuple(float(value) for value in args.speed_ratio.split(",") if value.strip())

    spec = split_spec(args.split, args.version)
    scene_filter = None
    if args.scene_filter:
        scene_filter = load_scene_filter(spec.version, args.scene_filter)
    with open(index_path, "r", encoding="utf-8") as handle:
        index_logs = sorted(json.load(handle))
    source = NavsimSceneSource(
        spec,
        load_cameras=False,
        scene_filter=scene_filter,
        frame_interval=1,
        log_names=index_logs,
    )
    places = load_visits(
        source,
        index_path,
        args.cell_size,
        args.heading_bins,
        args.min_frames,
    )
    samples = build_samples(
        places,
        args.max_mem,
        min_gap_s=args.min_gap,
        max_gap_s=args.max_gap_days * 86400.0,
        max_dpos=args.max_dpos,
        max_dyaw=np.deg2rad(args.max_dyaw_deg),
        speed_ratio_range=speed_ratio,
        exclude_same_log=args.exclude_same_log,
        alphas=alphas,
    )
    print(f"places={len(places)} samples={len(samples)}", flush=True)
    if not samples:
        return

    target = np.stack([s["target"] for s in samples])
    groups = np.array([s["place"] for s in samples])
    exposure = np.array([s["exposure"] for s in samples])
    cv = np.stack([s["cv"] for s in samples])

    cv_ade, cv_fde = ade_fde(cv, target)
    mean_res = np.stack([s["mean_res"] for s in samples])
    median_res = np.stack([s["median_res"] for s in samples])
    transplanted = np.stack([s["mean_t"] for s in samples])
    residual = cv + mean_res
    residual_half = cv + 0.5 * mean_res
    median_pred = cv + median_res
    residual_ade, residual_fde = ade_fde(residual, target)
    residual_half_ade, residual_half_fde = ade_fde(residual_half, target)
    median_ade, median_fde = ade_fde(median_pred, target)
    transplanted_ade, transplanted_fde = ade_fde(transplanted, target)
    oracle_pool = np.array([s["oracle_pool_ade"] for s in samples])
    oracle_cand = np.array([s["oracle_cand_ade"] for s in samples])
    coverage = float(np.mean([s["has_memory"] for s in samples]))

    out = {
        "config": {
            "config_path": args.config,
            "split": args.split,
            "version": args.version or "default",
            "cell_size": args.cell_size,
            "heading_bins": args.heading_bins,
            "min_frames": args.min_frames,
            "max_mem": args.max_mem,
            "min_gap_s": args.min_gap,
            "max_gap_days": args.max_gap_days,
            "max_dpos": args.max_dpos,
            "max_dyaw_deg": args.max_dyaw_deg,
            "speed_ratio": list(speed_ratio),
            "exclude_same_log": bool(args.exclude_same_log),
            "alphas": list(alphas),
            "folds": args.folds,
        },
        "coverage": {
            "with_memory": int(sum(1 for s in samples if s["has_memory"])),
            "total": len(samples),
            "rate": round(coverage, 4),
        },
        "n_places": len(places),
        "n_samples": len(samples),
        "direct": {
            "cv": {"ade": round(float(cv_ade.mean()), 3), "fde": round(float(cv_fde.mean()), 3)},
            "memory_transplanted": {
                "ade": round(float(transplanted_ade.mean()), 3),
                "fde": round(float(transplanted_fde.mean()), 3),
            },
            "memory_residual": {
                "ade": round(float(residual_ade.mean()), 3),
                "fde": round(float(residual_fde.mean()), 3),
            },
            "memory_residual_half": {
                "ade": round(float(residual_half_ade.mean()), 3),
                "fde": round(float(residual_half_fde.mean()), 3),
            },
            "memory_median": {
                "ade": round(float(median_ade.mean()), 3),
                "fde": round(float(median_fde.mean()), 3),
            },
            "oracle_best_candidate": {"ade": round(float(oracle_cand.mean()), 3)},
            "oracle_pool": {"ade": round(float(oracle_pool.mean()), 3)},
        },
        "models": {},
    }
    print(json.dumps(out["direct"], indent=1), flush=True)

    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    gkf = GroupKFold(n_splits=args.folds)
    for variant in ("state_ridge", "mem_trans_ridge", "mem_res_ridge", "mem_modes_mlp"):
        X = aggregate_features(samples, variant)
        pred = np.zeros_like(target)
        for tr, te in gkf.split(X, target, groups=groups):
            if variant.endswith("mlp"):
                model = make_pipeline(StandardScaler(),
                                      MLPRegressor(hidden_layer_sizes=(32,), alpha=1e-3,
                                                   max_iter=3000, random_state=0))
            else:
                model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            model.fit(X[tr], target[tr] - cv[tr])
            pred[te] = cv[te] + model.predict(X[te])
        ade, fde = ade_fde(pred, target)
        out["models"][variant] = {
            "ade": round(float(ade.mean()), 3),
            "fde": round(float(fde.mean()), 3),
            "improvement_vs_cv_pct": round(float((1 - ade.mean() / cv_ade.mean()) * 100), 1),
            "by_exposure": by_exposure(ade, exposure),
        }
        print(variant, json.dumps(out["models"][variant]), flush=True)

    # memory-use module from the framework
    from dcrm.rfwm.decision.memory_policy import MemoryPolicy

    pred = np.zeros_like(target)
    for tr, te in gkf.split(samples, target, groups=groups):
        policy = MemoryPolicy(alpha=10.0).fit([samples[i] for i in tr])
        pred[te] = policy.predict([samples[i] for i in te])
    ade, fde = ade_fde(pred, target)
    out["models"]["memory_policy"] = {
        "ade": round(float(ade.mean()), 3),
        "fde": round(float(fde.mean()), 3),
        "improvement_vs_cv_pct": round(float((1 - ade.mean() / cv_ade.mean()) * 100), 1),
        "by_exposure": by_exposure(ade, exposure),
    }
    print("memory_policy", json.dumps(out["models"]["memory_policy"]), flush=True)

    # candidate ranking over the gated pool (the CV fallback is always present)
    max_pool = max(len(s["pool"]) for s in samples)
    if max_pool < 2:
        print("skip candidate ranking: only the CV candidate is available", flush=True)
    Xc, yc, sidx, cgroups = candidate_rows(samples) if max_pool >= 2 else (None, None, None, None)
    for kind in (("ridge", "mlp") if max_pool >= 2 else ()):
        chosen = np.zeros(len(samples), dtype=int)
        for tr, te in gkf.split(samples, target, groups=groups):
            tr_mask = np.isin(sidx, tr)
            te_mask = np.isin(sidx, te)
            if kind == "ridge":
                model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            else:
                model = make_pipeline(StandardScaler(),
                                      MLPRegressor(hidden_layer_sizes=(32,), alpha=1e-3,
                                                   max_iter=3000, random_state=0))
            model.fit(Xc[tr_mask], yc[tr_mask])
            scores = model.predict(Xc[te_mask])
            te_idx = sidx[te_mask]
            for i in np.unique(te_idx):
                m = te_idx == i
                chosen[i] = int(np.argmin(scores[m]))
        pred = np.stack(
            [samples[i]["pool"][chosen[i]]["traj"].ravel() for i in range(len(samples))]
        )
        ade, fde = ade_fde(pred, target)
        acc = float(
            np.mean(
                [
                    abs(samples[i]["pool"][chosen[i]]["ade"] - samples[i]["oracle_pool_ade"])
                    < 1e-6
                    for i in range(len(samples))
                ]
            )
        )
        selected = {}
        for i in range(len(samples)):
            key = samples[i]["pool"][chosen[i]]["kind"]
            selected[key] = selected.get(key, 0) + 1
        out["models"][f"cand_rank_{kind}"] = {
            "ade": round(float(ade.mean()), 3),
            "fde": round(float(fde.mean()), 3),
            "improvement_vs_cv_pct": round(float((1 - ade.mean() / cv_ade.mean()) * 100), 1),
            "oracle_selection_rate": round(acc, 3),
            "selected_kind": selected,
            "by_exposure": by_exposure(ade, exposure),
        }
        print(f"cand_rank_{kind}", json.dumps(out["models"][f"cand_rank_{kind}"]), flush=True)

    out_path = args.out or result_path("memory_policy.json", args.version)
    save_json(out_path, out, config=out["config"], split=args.split, version=args.version)
    print(f"-> {out_path}", flush=True)


if __name__ == "__main__":
    main()

