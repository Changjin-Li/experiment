"""Calibrate and evaluate posterior action-memory fusion on navtest PDMS."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.latent_init.action_posterior import (
    apply_action_fusion,
    baseline_physical_to_norm,
    fit_action_fusion_alpha,
    fused_norm_to_physical,
    physical_pose_errors,
    select_fusion_hyperparameters,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_floats(value: str) -> list[float]:
    return [float(item) for item in str(value).split(",") if item.strip()]


def link_baseline(base_dir: str, pred_dir: str, skip_tokens: set[str]) -> int:
    os.makedirs(pred_dir, exist_ok=True)
    items = []
    for name in sorted(os.listdir(base_dir)):
        if not name.endswith(".npy"):
            continue
        token = name[:-4]
        if token in skip_tokens:
            continue
        target = os.path.join(pred_dir, name)
        if os.path.exists(target):
            continue
        items.append((os.path.join(base_dir, name), target))

    def link_one(item):
        source, target = item
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        return 1

    if not items:
        return 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        return int(sum(pool.map(link_one, items)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--trainval-features",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument(
        "--trainval-baseline-norm",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--navtest-features",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--base-actions",
        default="outputs/official_eval/navtest/pred_actions",
    )
    parser.add_argument(
        "--base-rows",
        default="outputs/baseline/navtest_action/rows.jsonl",
    )
    parser.add_argument(
        "--out", default="outputs/evaluation/navtest_action_posterior"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--weight-powers", default="0.0,0.5,1.0")
    parser.add_argument("--quality-powers", default="0.0,0.5,1.0")
    parser.add_argument("--alpha-max", type=float, default=1.0)
    parser.add_argument("--link-baseline", type=int, default=1)
    parser.add_argument("--score", type=int, default=1)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--score-batch", type=int, default=32)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "trainval_features",
        "trainval_baseline_norm",
        "navtest_features",
        "base_actions",
        "base_rows",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    out_dir = os.path.abspath(args.out)
    pred_dir = os.path.join(out_dir, "pred_actions")
    filters_dir = os.path.join(out_dir, "filters")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(filters_dir, exist_ok=True)

    with np.load(args.trainval_features, allow_pickle=True) as data:
        tokens = [str(item) for item in data["tokens"].tolist()]
        logs = [str(item) for item in data["logs"].tolist()]
        prior_train = np.asarray(data["prior_norm"], dtype=np.float32)
        weights_train = np.asarray(data["prior_weights"], dtype=np.float32)
        target_train = np.asarray(data["target_norm"], dtype=np.float32)
        quality_train = np.asarray(data["quality"], dtype=np.float32)
    with np.load(args.trainval_baseline_norm, allow_pickle=True) as data:
        base_tokens = [str(item) for item in data["tokens"].tolist()]
        base_norm_all = np.asarray(data["baseline_norm"], dtype=np.float32)
    token_index = {token: index for index, token in enumerate(tokens)}
    matched = [
        (index, token_index[token])
        for index, token in enumerate(base_tokens)
        if token in token_index
    ]
    if not matched:
        raise RuntimeError("no overlap between trainval features and baseline actions")
    base_idx = np.asarray([item[0] for item in matched], dtype=np.int64)
    feat_idx = np.asarray([item[1] for item in matched], dtype=np.int64)
    base_train = base_norm_all[base_idx]
    prior_train = prior_train[feat_idx]
    weights_train = weights_train[feat_idx]
    target_train = target_train[feat_idx]
    quality_train = quality_train[feat_idx]
    selected_logs = [logs[index] for index in feat_idx]
    calibration = select_fusion_hyperparameters(
        prior_train,
        base_train,
        target_train,
        weights_train,
        quality_train,
        selected_logs,
        seed=int(args.seed),
        val_fraction=float(args.val_fraction),
        weight_powers=parse_floats(args.weight_powers),
        quality_powers=parse_floats(args.quality_powers),
        alpha_max=float(args.alpha_max),
    )
    log(
        f"calibrated samples={len(base_idx)} weight_power={calibration['weight_power']} "
        f"quality_power={calibration['quality_power']} "
        f"val_ade={calibration['selected_val']['val_ade']:.4f} "
        f"base_val_ade={calibration['selected_val']['val_base_ade']:.4f}"
    )
    alpha = calibration["alpha"]
    calibration_payload = {
        "trainval_samples": len(base_idx),
        "alpha": alpha.tolist(),
        "weight_power": calibration["weight_power"],
        "quality_power": calibration["quality_power"],
        "selected_val": calibration["selected_val"],
        "candidates": calibration["candidates"],
        "train_samples": calibration["train_samples"],
        "val_samples": calibration["val_samples"],
    }
    save_json(
        os.path.join(out_dir, "action_calibration.json"),
        calibration_payload,
        config=vars(args),
    )

    with np.load(args.navtest_features, allow_pickle=True) as data:
        nav_tokens = [str(item) for item in data["tokens"].tolist()]
        nav_base_phys = np.asarray(data["base_phys"], dtype=np.float32)
        nav_prior = np.asarray(data["prior_norm"], dtype=np.float32)
        nav_weights = np.asarray(data["prior_weights"], dtype=np.float32)
        nav_quality = np.asarray(data["quality"], dtype=np.float32)
    nav_base_norm = baseline_physical_to_norm(nav_base_phys)
    fused_norm = apply_action_fusion(
        nav_base_norm,
        nav_prior,
        nav_weights,
        nav_quality,
        alpha,
        weight_power=float(calibration["weight_power"]),
        quality_power=float(calibration["quality_power"]),
    )
    fused_phys = fused_norm_to_physical(fused_norm)
    # Report the trainval-normalized blending geometry for diagnostics.
    delta = fused_phys - nav_base_phys
    log(
        f"navtest active={len(nav_tokens)} mean_abs_delta_xy="
        f"{float(np.abs(delta[..., :2]).mean()):.4f}"
    )
    predictions = [
        (os.path.join(pred_dir, f"{token}.npy"), array.astype(np.float32))
        for token, array in zip(nav_tokens, fused_phys)
    ]

    def save_one(item):
        path, array = item
        np.save(path, array)
        return 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        saved = int(sum(pool.map(save_one, predictions)))
    log(f"saved active predictions={saved}")
    active_yaml = os.path.join(filters_dir, "active_tokens.yaml")
    with open(active_yaml, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"tokens": sorted(nav_tokens)}, handle, sort_keys=False)
    linked = (
        link_baseline(args.base_actions, pred_dir, set(nav_tokens))
        if bool(args.link_baseline)
        else 0
    )
    log(f"wrote active predictions={len(nav_tokens)} linked_baseline={linked}")

    summary = {
        "active_tokens": len(nav_tokens),
        "linked_baseline": linked,
        "calibration": {
            "weight_power": calibration["weight_power"],
            "quality_power": calibration["quality_power"],
            "val_ade": calibration["selected_val"]["val_ade"],
            "val_base_ade": calibration["selected_val"]["val_base_ade"],
            "val_fde": calibration["selected_val"]["val_fde"],
            "val_base_fde": calibration["selected_val"]["val_base_fde"],
            "alpha_mean": float(np.mean(alpha)),
        },
    }
    if bool(args.score):
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        score_cmd = [
            sys.executable,
            os.path.join(REPO_ROOT, "scripts", "score_official_pdm.py"),
            "--eval-dir",
            out_dir,
            "--out",
            out_dir,
            "--fallback-rows",
            args.base_rows,
            "--active-tokens",
            active_yaml,
            "--workers",
            str(int(args.workers)),
            "--batch",
            str(int(args.score_batch)),
        ]
        log("running official PDMS scorer")
        subprocess.run(score_cmd, check=True, cwd=REPO_ROOT, env=env)
        score_path = os.path.join(out_dir, "summary_pdm.json")
        if os.path.isfile(score_path):
            with open(score_path, "r", encoding="utf-8") as handle:
                pdm = json.load(handle)
            summary["pdm"] = {
                key: pdm.get(key)
                for key in (
                    "official_tokens",
                    "predictions",
                    "scored",
                    "failed",
                    "pdms",
                    "nc",
                    "dac",
                    "ep",
                    "ttc",
                    "comfort",
                )
            }
    save_json(
        os.path.join(out_dir, "summary.json"), summary, config=vars(args)
    )
    log(f"summary={json.dumps(summary, indent=2)[:1200]}")


if __name__ == "__main__":
    main()
