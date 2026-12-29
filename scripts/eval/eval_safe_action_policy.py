"""Evaluate the safety-constrained action policy on full navtest."""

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
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.action_utils import normalize_action_poses
from memwam.memflow.action.safe_action_policy import (
    KinematicLimits,
    SafeActionPolicy,
    apply_safe_action,
    build_policy_features,
    kinematic_feasibility,
    load_bev_risk_features,
    select_beta_indices,
)

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def pad_vector(values, size: int) -> np.ndarray:
    array = np.asarray(
        [0.0 if value is None else float(value) for value in (values or [])],
        dtype=np.float32,
    ).reshape(-1)
    output = np.zeros(int(size), dtype=np.float32)
    count = min(int(size), array.size)
    output[:count] = np.nan_to_num(
        array[:count], nan=0.0, posinf=0.0, neginf=0.0
    )
    return output


def load_records(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        return list(payload.get("records", payload))
    return list(payload)


def load_rows_map(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["token"])] = row
    return rows


def paired_metrics(
    new_rows: list[dict], base_rows: list[dict]
) -> dict[str, dict[str, float | int]]:
    output = {}
    for key in ACTION_KEYS:
        deltas = np.asarray(
            [
                float(row[key]) - float(base[key])
                for row, base in zip(new_rows, base_rows)
            ],
            dtype=np.float64,
        )
        output[key] = {
            "new": round(float(np.mean([float(row[key]) for row in new_rows])), 5),
            "base": round(float(np.mean([float(row[key]) for row in base_rows])), 5),
            "delta": round(float(deltas.mean()), 6),
            "se": round(
                float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6
            )
            if len(deltas) > 1
            else 0.0,
            "wins": int((deltas > 1e-9).sum()),
            "losses": int((deltas < -1e-9).sum()),
        }
    return output


def link_baseline_actions(
    base_dir: str, pred_dir: str, active_tokens: set[str]
) -> tuple[int, int, int]:
    os.makedirs(pred_dir, exist_ok=True)
    linked = 0
    total = 0
    missing = 0
    for name in sorted(os.listdir(base_dir)):
        if not name.endswith(".npy"):
            continue
        total += 1
        token = name[:-4]
        if token in active_tokens:
            continue
        target = os.path.join(pred_dir, name)
        if os.path.exists(target):
            continue
        source = os.path.join(base_dir, name)
        if not os.path.isfile(source):
            missing += 1
            continue
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        linked += 1
    return linked, total, missing


def reorder_rows(tokens: list[str], wanted: list[str]) -> np.ndarray:
    index = {str(token): row for row, token in enumerate(tokens)}
    missing = [token for token in wanted if token not in index]
    if missing:
        raise KeyError(f"missing {len(missing)} tokens, first={missing[0]}")
    return np.asarray([index[token] for token in wanted], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint",
        default="outputs/memflow/safe_action_policy/checkpoint_best.pt",
    )
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/navtest_candidates.npz",
    )
    parser.add_argument(
        "--static_features",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--baseline_actions",
        default="outputs/official_eval/navtest/pred_actions",
    )
    parser.add_argument(
        "--baseline_rows",
        default="outputs/baseline/navtest_action/rows.jsonl",
    )
    parser.add_argument(
        "--out", default="outputs/evaluation/navtest_safe_action_policy"
    )
    parser.add_argument(
        "--bev_risk",
        default="outputs/memflow/safe_action_policy/bev_risk_navtest.npz",
    )
    parser.add_argument("--candidate_betas", default="0.0,0.15,0.30,0.50")
    parser.add_argument("--risk_select_weight", type=float, default=0.005)
    parser.add_argument("--select_margin", type=float, default=0.005)
    parser.add_argument("--select_max_risk", type=float, default=0.2)
    parser.add_argument("--max_beta", type=float, default=0.30)
    parser.add_argument("--use_lateral", type=int, default=0)
    parser.add_argument("--min_lateral_apply", type=float, default=0.001)
    parser.add_argument("--min_yaw_apply", type=float, default=0.0005)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--link_baseline", type=int, default=1)
    parser.add_argument("--score_action", type=int, default=1)
    parser.add_argument("--score_workers", type=int, default=10)
    parser.add_argument("--score_batch", type=int, default=32)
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
        "records",
        "candidates",
        "static_features",
        "baseline_actions",
        "baseline_rows",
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
    records = load_records(args.records)
    tokens = [str(record["token"]) for record in records]
    candidate_payload = np.load(args.candidates, allow_pickle=True)
    candidate_tokens = [
        str(token) for token in candidate_payload["tokens"].tolist()
    ]
    candidate_rows = reorder_rows(candidate_tokens, tokens)
    static_payload = np.load(args.static_features, allow_pickle=True)
    static_tokens = [
        str(token) for token in static_payload["tokens"].tolist()
    ]
    static_rows = reorder_rows(static_tokens, tokens)
    base_phys = np.asarray(
        static_payload["base_phys"][static_rows], dtype=np.float32
    ).reshape(len(tokens), 8, 3)
    proprio = np.stack(
        [pad_vector(record.get("proprio"), 8) for record in records], axis=0
    )
    context = np.stack(
        [pad_vector(record.get("context"), 9) for record in records], axis=0
    )
    quality = np.asarray(
        [float(record.get("action_quality", 1.0)) for record in records],
        dtype=np.float32,
    )
    base_norm = normalize_action_poses(base_phys).astype(np.float32)
    query_history = np.asarray(
        candidate_payload["query_history"][candidate_rows], dtype=np.float32
    )
    features = build_policy_features(
        proprio, context, quality, base_norm, query_history
    )
    bev_risk = load_bev_risk_features(args.bev_risk, tokens)
    model = SafeActionPolicy.load(args.checkpoint, device)
    if int(model.input_dim) != int(features.shape[1]):
        raise ValueError(
            f"input dim mismatch checkpoint={model.input_dim} "
            f"actual={features.shape[1]}"
        )
    if int(model.bev_dim) not in (0, int(bev_risk.shape[-1])):
        raise ValueError(
            f"bev dim mismatch checkpoint={model.bev_dim} "
            f"actual={bev_risk.shape[-1]}"
        )
    betas = np.asarray(
        [float(item) for item in str(args.candidate_betas).split(",") if item.strip()],
        dtype=np.float32,
    )
    outputs_list = []
    with torch.no_grad():
        for offset in range(0, len(records), int(args.batch_size)):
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
                    "lateral": output["lateral"].cpu().numpy(),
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
        lat = np.where(np.abs(lat) >= float(args.min_lateral_apply), lat, 0.0)
        yaw = np.where(np.abs(yaw) >= float(args.min_yaw_apply), yaw, 0.0)
    refined = apply_safe_action(
        base_phys, betas[chosen], lateral=lat, yaw_bias=yaw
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
    applied = (chosen != 0) | (np.abs(lat) > 0.0) | (np.abs(yaw) > 0.0)
    applied = applied & feasible
    applied_tokens = [token for token, flag in zip(tokens, applied) if bool(flag)]
    log(
        f"active={len(tokens)} applied={len(applied_tokens)} "
        f"feasible={int(feasible.sum())} "
        f"chosen_counts={np.bincount(chosen, minlength=len(betas)).tolist()}"
    )
    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)

    def save_prediction(item) -> None:
        token, array = item
        target = os.path.join(pred_dir, f"{token}.npy")
        temp = target + f".tmp{os.getpid()}.npy"
        np.save(temp, array)
        os.replace(temp, target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        list(
            executor.map(
                save_prediction,
                [(token, refined[index]) for index, token in enumerate(tokens)],
            )
        )
    active_set = set(tokens)
    linked = 0
    total = 0
    missing_base = 0
    if bool(args.link_baseline):
        linked, total, missing_base = link_baseline_actions(
            args.baseline_actions, pred_dir, active_set
        )
    filters_dir = os.path.join(args.out, "filters")
    os.makedirs(filters_dir, exist_ok=True)
    active_yaml = os.path.join(filters_dir, "active_tokens.yaml")
    import yaml

    score_order = sorted(
        [
            index
            for index in range(len(tokens))
            if bool(applied[index])
        ],
        key=lambda index: (str(records[index].get("log", "")), tokens[index]),
    )
    with open(active_yaml, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"tokens": [tokens[index] for index in score_order]},
            handle,
            sort_keys=False,
        )
    log(
        f"saved active={len(tokens)} linked_baseline={linked} "
        f"base_files={total} missing_base={missing_base}"
    )
    if bool(args.score_action):
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        command = [
            sys.executable,
            os.path.join(REPO_ROOT, "scripts", "eval", "score_official_pdm.py"),
            "--eval-dir",
            args.out,
            "--out",
            args.out,
            "--workers",
            str(int(args.score_workers)),
            "--batch",
            str(int(args.score_batch)),
            "--active-tokens",
            active_yaml,
            "--fallback-rows",
            args.baseline_rows,
        ]
        log("running official PDM scorer")
        subprocess.run(command, check=True, cwd=REPO_ROOT, env=env)
    rows_path = os.path.join(args.out, "rows.jsonl")
    summary_pdm_path = os.path.join(args.out, "summary_pdm.json")
    summary = {
        "config": vars(args),
        "active_tokens": len(tokens),
        "applied_tokens": len(applied_tokens),
        "feasible": int(feasible.sum()),
        "chosen_counts": np.bincount(chosen, minlength=len(betas)).tolist(),
        "linked_baseline": linked,
    }
    if os.path.isfile(rows_path) and os.path.isfile(summary_pdm_path):
        scored_rows = load_rows_map(rows_path)
        base_rows = load_rows_map(args.baseline_rows)
        common = [
            token for token in tokens if token in scored_rows and token in base_rows
        ]
        full_tokens = [token for token in scored_rows if token in base_rows]
        applied_common = [token for token in common if token in set(applied_tokens)]
        with open(summary_pdm_path, "r", encoding="utf-8") as handle:
            pdm = json.load(handle)
        summary["action"] = {
            "status": "complete",
            "official_tokens": int(pdm.get("official_tokens", len(full_tokens))),
            "predictions": int(pdm.get("predictions", len(full_tokens))),
            "scored": int(pdm.get("scored", len(full_tokens))),
            "failed": int(pdm.get("failed", 0)),
            "full": {
                "n": len(full_tokens),
                "metrics": {
                    key: round(float(pdm.get(key, 0.0)), 5)
                    for key in ACTION_KEYS
                },
                "paired": paired_metrics(
                    [scored_rows[token] for token in full_tokens],
                    [base_rows[token] for token in full_tokens],
                ),
            },
            "active_subset": {
                "n": len(common),
                "paired": paired_metrics(
                    [scored_rows[token] for token in common],
                    [base_rows[token] for token in common],
                ),
            },
            "applied_subset": {
                "n": len(applied_common),
                "paired": paired_metrics(
                    [scored_rows[token] for token in applied_common],
                    [base_rows[token] for token in applied_common],
                ),
            },
        }
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    if "action" in summary:
        full_pdms = summary["action"]["full"]["paired"]["pdms"]
        active_pdms = summary["action"]["active_subset"]["paired"]["pdms"]
        log(
            f"full pdms={full_pdms['new']:.5f} base={full_pdms['base']:.5f} "
            f"delta={full_pdms['delta']:+.6f} se={full_pdms['se']:.6f}"
        )
        log(
            f"active pdms={active_pdms['new']:.5f} "
            f"base={active_pdms['base']:.5f} "
            f"delta={active_pdms['delta']:+.6f} se={active_pdms['se']:.6f}"
        )


if __name__ == "__main__":
    main()
