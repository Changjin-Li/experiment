"""Official trainval-validation evaluation for the safety action policy."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.action.safe_action_policy import (
    KinematicLimits,
    SafeActionPolicy,
    apply_safe_action,
    kinematic_feasibility,
    load_bev_risk_features,
    select_beta_indices,
)
from scripts.train.train_safe_action_policy import load_policy_dataset

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def predict_policy(
    model: SafeActionPolicy,
    features: np.ndarray,
    bev_risk: np.ndarray,
    base_phys: np.ndarray,
    betas: np.ndarray,
    args,
    device: torch.device,
) -> dict[str, np.ndarray]:
    outputs_list = []
    with torch.no_grad():
        for offset in range(0, len(features), int(args.batch_size)):
            batch = torch.from_numpy(
                features[offset : offset + int(args.batch_size)]
            ).to(device)
            risk_batch = torch.from_numpy(
                bev_risk[offset : offset + int(args.batch_size)]
            ).to(device)
            outputs = model(batch, bev_risk=risk_batch)
            outputs_list.append(
                {
                    "utility": outputs["utility"].cpu().numpy(),
                    "risk_logits": outputs["risk_logits"].cpu().numpy(),
                    "lateral": outputs["lateral"].cpu().numpy(),
                }
            )
    utility = np.concatenate([item["utility"] for item in outputs_list], axis=0)
    risk_logits = np.concatenate(
        [item["risk_logits"] for item in outputs_list], axis=0
    )
    lateral = np.concatenate([item["lateral"] for item in outputs_list], axis=0)
    chosen = select_beta_indices(
        utility,
        risk_logits,
        betas,
        risk_weight=float(args.risk_select_weight),
        margin=float(args.select_margin),
        max_risk=float(args.select_max_risk),
        max_beta=float(args.max_beta),
    )
    lat = np.zeros(len(chosen), dtype=np.float32)
    yaw = np.zeros(len(chosen), dtype=np.float32)
    if int(args.use_lateral):
        lat = lateral[:, 0].astype(np.float32)
        yaw = lateral[:, 1].astype(np.float32)
    refined = apply_safe_action(
        base_phys,
        betas[chosen],
        lateral=lat,
        yaw_bias=yaw,
    )
    limits = KinematicLimits(
        max_curvature=float(args.max_curvature),
        max_lateral_accel=float(args.max_lateral_accel),
        max_jerk=float(args.max_jerk),
        max_yaw_rate=float(args.max_yaw_rate),
        max_curvature_delta=float(args.max_curvature_delta),
        max_lateral_accel_delta=float(args.max_lateral_accel_delta),
        max_jerk_delta=float(args.max_jerk_delta),
        max_yaw_rate_delta=float(args.max_yaw_rate_delta),
    )
    feasible, diagnostics = kinematic_feasibility(base_phys, refined, limits)
    refined = np.where(feasible[:, None, None], refined, base_phys).astype(
        np.float32
    )
    chosen = np.where(feasible, chosen, 0).astype(np.int64)
    applied = (chosen != 0) | (np.abs(lat) > 1e-6) | (np.abs(yaw) > 1e-6)
    applied = applied & feasible
    return {
        "chosen": chosen,
        "refined": refined,
        "lateral": np.stack([lat, yaw], axis=-1),
        "applied": applied.astype(bool),
        "feasible": feasible,
        "utility": utility,
        "risk_logits": risk_logits,
        "diagnostics": diagnostics,
    }


def paired_summary(
    base_metrics: dict[str, np.ndarray],
    new_metrics: dict[str, np.ndarray],
    applied: np.ndarray,
    diagnostics: dict[str, np.ndarray],
) -> dict:
    result = {
        "cases": int(len(applied)),
        "applied": int(applied.sum()),
        "paired": {},
        "safety_degrade": {},
    }
    for key in ACTION_KEYS:
        if key not in base_metrics or key not in new_metrics:
            continue
        base = np.asarray(base_metrics[key], dtype=np.float64)
        new = np.asarray(new_metrics[key], dtype=np.float64)
        delta = new - base
        result["paired"][key] = {
            "base": round(float(np.nanmean(base)), 5),
            "new": round(float(np.nanmean(new)), 5),
            "delta": round(float(np.nanmean(delta)), 6),
            "se": round(
                float(np.nanstd(delta, ddof=1) / np.sqrt(np.isfinite(delta).sum())),
                6,
            ),
            "wins": int(np.nansum(delta > 1e-9)),
            "losses": int(np.nansum(delta < -1e-9)),
            "ties": int(np.nansum(np.abs(delta) <= 1e-9)),
        }
        result["safety_degrade"][key] = int(np.nansum(delta < -1e-9))
    for key in ("curvature", "lateral_accel", "jerk", "yaw_rate"):
        if key in diagnostics:
            result[f"max_{key}"] = round(float(np.max(diagnostics[key])), 5)
    return result


def evaluate_cached(
    data: dict[str, object],
    val_rows: np.ndarray,
    prediction: dict[str, np.ndarray],
) -> dict:
    columns = [int(data["base_column"])] + list(data["candidate_columns"])
    chosen = prediction["chosen"]
    selected_columns = np.asarray(
        [columns[int(index)] for index in chosen], dtype=np.int64
    )
    result = {}
    for key in ACTION_KEYS:
        base = np.asarray(data[key][val_rows, int(data["base_column"])], dtype=np.float64)
        new = np.asarray(data[key][val_rows, selected_columns], dtype=np.float64)
        delta = new - base
        result[key] = {
            "base": round(float(np.mean(base)), 5),
            "new": round(float(np.mean(new)), 5),
            "delta": round(float(np.mean(delta)), 6),
            "se": round(
                float(np.std(delta, ddof=1) / np.sqrt(len(delta))), 6
            ),
            "wins": int((delta > 1e-9).sum()),
            "losses": int((delta < -1e-9).sum()),
            "ties": int((np.abs(delta) <= 1e-9).sum()),
        }
    result["cases"] = int(len(val_rows))
    result["applied"] = int(
        (prediction["applied"]).sum()
    )
    result["safety_degrade"] = {
        key: int(
            (
                np.asarray(data[key][val_rows, selected_columns], dtype=np.float64)
                - np.asarray(data[key][val_rows, int(data["base_column"])], dtype=np.float64)
                < -1e-9
            ).sum()
        )
        for key in ("nc", "dac", "ttc")
    }
    return result


def official_validation(
    data: dict[str, object],
    val_rows: np.ndarray,
    prediction: dict[str, np.ndarray],
    args,
) -> dict:
    base_metrics = {
        key: np.asarray(data[key][val_rows, int(data["base_column"])], dtype=np.float64)
        for key in ACTION_KEYS
    }
    new_metrics = {key: base_metrics[key].copy() for key in ACTION_KEYS}
    applied = prediction["applied"]
    pending = []
    pending_positions = []
    rows_path = os.path.join(args.out, "rows.jsonl")
    resume = {}
    if os.path.isfile(rows_path):
        for line in open(rows_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                resume[str(row["token"])] = row
        log(f"resume official validation rows={len(resume)}")
    pending_items = []
    for position, row_index in enumerate(val_rows):
        token = str(data["tokens"][row_index])
        log_name = str(data["logs"][row_index])
        if token in resume:
            for key in ACTION_KEYS:
                new_metrics[key][position] = float(resume[token][key])
            continue
        if not bool(applied[position]):
            continue
        poses = np.asarray(prediction["refined"][position], dtype=np.float32)
        pending_items.append((log_name, token, None, poses, position))
    if pending_items:
        with PdmPool(args.split, workers=int(args.workers)) as pool:
            for chunk_start in range(0, len(pending_items), int(args.batch_size)):
                chunk = pending_items[
                    chunk_start : chunk_start + int(args.batch_size)
                ]
                results = pool.score([item[:4] for item in chunk])
                with open(rows_path, "a", encoding="utf-8") as handle:
                    for item, result in zip(chunk, results):
                        item_position = item[4]
                        token_out = str(data["tokens"][val_rows[item_position]])
                        handle.write(
                            json.dumps({"token": token_out, **result}) + "\n"
                        )
                        for key in ACTION_KEYS:
                            new_metrics[key][item_position] = float(result[key])
                log(
                    f"scored official validation "
                    f"{min(chunk_start + len(chunk), len(pending_items))}"
                    f"/{len(pending_items)}"
                )
    return paired_summary(
        base_metrics,
        new_metrics,
        applied,
        prediction.get("diagnostics", {}),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint",
        default="outputs/memflow/safe_action_policy/checkpoint_best.pt",
    )
    parser.add_argument("--packed_cache", default="outputs/memflow/packed_cache")
    parser.add_argument(
        "--pdm_labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument(
        "--baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--out", default="outputs/evaluation/val_safe_action_policy"
    )
    parser.add_argument(
        "--bev_risk",
        default="outputs/memflow/safe_action_policy/bev_risk_trainval.npz",
    )
    parser.add_argument("--candidate_betas", default="0.0,0.15,0.30,0.50")
    parser.add_argument("--risk_select_weight", type=float, default=1.0)
    parser.add_argument("--select_margin", type=float, default=0.0)
    parser.add_argument("--select_max_risk", type=float, default=1.0)
    parser.add_argument("--max_beta", type=float, default=0.30)
    parser.add_argument("--use_lateral", type=int, default=0)
    parser.add_argument("--min_apply_delta", type=float, default=0.0)
    parser.add_argument("--source", choices=("cached", "official"), default="cached")
    parser.add_argument("--grid_search", type=int, default=0)
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_curvature", type=float, default=0.20)
    parser.add_argument("--max_lateral_accel", type=float, default=4.0)
    parser.add_argument("--max_jerk", type=float, default=5.0)
    parser.add_argument("--max_yaw_rate", type=float, default=0.50)
    parser.add_argument("--max_curvature_delta", type=float, default=0.05)
    parser.add_argument("--max_lateral_accel_delta", type=float, default=0.80)
    parser.add_argument("--max_jerk_delta", type=float, default=2.0)
    parser.add_argument("--max_yaw_rate_delta", type=float, default=0.08)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "packed_cache",
        "pdm_labels",
        "baseline",
        "candidates",
        "val_mask",
        "out",
        "bev_risk",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    betas = np.asarray(
        [float(item) for item in str(args.candidate_betas).split(",") if item.strip()],
        dtype=np.float32,
    )
    data = load_policy_dataset(args)
    val_rows = np.flatnonzero(np.asarray(data["val_flags"], dtype=bool))
    features = np.asarray(data["features"], dtype=np.float32)[val_rows]
    bev_risk_all = load_bev_risk_features(args.bev_risk, data["tokens"])
    bev_risk = bev_risk_all[val_rows]
    base_phys = np.asarray(data["base_phys"], dtype=np.float32)[val_rows]
    model = SafeActionPolicy.load(args.checkpoint, device)
    log(
        f"val rows={len(val_rows)} source={args.source} "
        f"use_lateral={args.use_lateral} grid={args.grid_search}"
    )
    if int(args.grid_search):
        if args.source != "cached" or int(args.use_lateral):
            raise ValueError("grid_search only supports cached longitudinal mode")
        model.eval()
        with torch.no_grad():
            outputs_list = []
            for offset in range(0, len(features), int(args.batch_size)):
                batch = torch.from_numpy(
                    features[offset : offset + int(args.batch_size)]
                ).to(device)
                risk_batch = torch.from_numpy(
                    bev_risk[offset : offset + int(args.batch_size)]
                ).to(device)
                output = model(batch, bev_risk=risk_batch)
                outputs_list.append(
                    {
                        "utility": output["utility"].cpu().numpy(),
                        "risk_logits": output["risk_logits"].cpu().numpy(),
                    }
                )
        utility = np.concatenate([item["utility"] for item in outputs_list])
        risk_logits = np.concatenate([item["risk_logits"] for item in outputs_list])
        grid_results = []
        for risk_weight in (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
            for margin in (-0.002, 0.0, 0.002, 0.005):
                for max_risk in (1.0, 0.5, 0.2, 0.1, 0.05):
                    chosen = select_beta_indices(
                        utility,
                        risk_logits,
                        betas,
                        risk_weight=risk_weight,
                        margin=margin,
                        max_risk=max_risk,
                        max_beta=float(args.max_beta),
                    )
                    prediction = {
                        "chosen": chosen,
                        "applied": chosen != 0,
                    }
                    metrics = evaluate_cached(data, val_rows, prediction)
                    grid_results.append(
                        {
                            "risk_weight": risk_weight,
                            "margin": margin,
                            "max_risk": max_risk,
                            "pdms_delta": metrics["pdms"]["delta"],
                            "pdms_se": metrics["pdms"]["se"],
                            "wins": metrics["pdms"]["wins"],
                            "losses": metrics["pdms"]["losses"],
                            "ttc_losses": metrics["safety_degrade"]["ttc"],
                            "dac_losses": metrics["safety_degrade"]["dac"],
                            "nc_losses": metrics["safety_degrade"]["nc"],
                            "applied": metrics["applied"],
                        }
                    )
        grid_results.sort(key=lambda item: item["pdms_delta"], reverse=True)
        summary = {
            "source": "cached_grid",
            "cases": int(len(val_rows)),
            "top": grid_results[:20],
        }
        save_json(
            os.path.join(args.out, "grid_summary.json"),
            summary,
            config=vars(args),
        )
        for item in grid_results[:10]:
            log(json.dumps(item))
        return
    prediction = predict_policy(
        model, features, bev_risk, base_phys, betas, args, device
    )
    if args.source == "cached":
        if int(args.use_lateral):
            raise ValueError("cached source requires use_lateral=0")
        summary = evaluate_cached(data, val_rows, prediction)
        summary.update(
            {
                "source": "cached",
                "risk_select_weight": float(args.risk_select_weight),
                "select_margin": float(args.select_margin),
                "select_max_risk": float(args.select_max_risk),
                "max_beta": float(args.max_beta),
            }
        )
    else:
        summary = official_validation(data, val_rows, prediction, args)
        summary.update(
            {
                "source": "official",
                "use_lateral": int(args.use_lateral),
                "risk_select_weight": float(args.risk_select_weight),
                "select_margin": float(args.select_margin),
                "select_max_risk": float(args.select_max_risk),
                "max_beta": float(args.max_beta),
            }
        )
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
