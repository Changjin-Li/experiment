"""Evaluate the familiarity-calibrated dynamic memory policy on full navtest."""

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
from memwam.memflow.action.familiar_dynamic_memory import (
    FamiliarDynamicMemoryPolicy,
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
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[str(row["token"])] = row
    return rows


def paired_metrics(
    new_rows: list[dict],
    base_rows: list[dict],
    keys: tuple[str, ...] = ACTION_KEYS,
) -> dict:
    output = {}
    for key in keys:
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
            "se": round(float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6)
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


def build_scene_features(records: list[dict]) -> np.ndarray:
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
    prior_mean = np.asarray(
        [
            float(pad_vector(record.get("action_prior_weights"), 8).mean())
            for record in records
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [proprio, context, quality[:, None], prior_mean[:, None]], axis=-1
    ).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint",
        default="outputs/memflow/familiar_dynamic_memory/checkpoint_best.pt",
    )
    parser.add_argument(
        "--records", default="outputs/memflow/navtest_records.json"
    )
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
        "--out",
        default="outputs/evaluation/navtest_familiar_dynamic_memory",
    )
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--max_records", type=int, default=0)
    parser.add_argument("--min_gate", type=float, default=0.0)
    parser.add_argument("--max_lateral_delta", type=float, default=0.03)
    parser.add_argument("--min_path_delta", type=float, default=-0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--link_baseline", type=int, default=1)
    parser.add_argument("--score_action", type=int, default=1)
    parser.add_argument("--score_workers", type=int, default=32)
    parser.add_argument("--score_batch", type=int, default=32)
    parser.add_argument("--log_every", type=int, default=5)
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
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    records = load_records(args.records)
    if int(args.max_records) > 0:
        records = records[: int(args.max_records)]
    tokens = [str(record["token"]) for record in records]
    log(f"navtest active records={len(records)}")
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
    static_features = np.asarray(
        static_payload["features"][static_rows], dtype=np.float16
    )
    scene_features = build_scene_features(records)
    if "base_phys" in static_payload.files:
        base_physical_array = np.asarray(
            static_payload["base_phys"][static_rows], dtype=np.float32
        ).reshape(len(tokens), 8, 3)
    else:
        base_physical = []
        for token in tokens:
            path = os.path.join(args.baseline_actions, f"{token}.npy")
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            base_physical.append(
                np.load(path).astype(np.float32).reshape(8, 3)
            )
        base_physical_array = np.stack(base_physical, axis=0).astype(np.float32)
    base_norm = normalize_action_poses(base_physical_array).astype(np.float32)
    model = FamiliarDynamicMemoryPolicy.load(args.checkpoint, device)
    if int(model.scene_dim) != int(scene_features.shape[1]):
        raise ValueError(
            f"scene dim mismatch checkpoint={model.scene_dim} "
            f"actual={scene_features.shape[1]}"
        )
    if int(model.candidate_count) != int(
        candidate_payload["cand_history"].shape[1]
    ):
        raise ValueError("candidate count mismatch")
    if int(model.static_dim) != int(static_features.shape[1]):
        raise ValueError(
            f"static dim mismatch checkpoint={model.static_dim} "
            f"actual={static_features.shape[1]}"
        )
    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    predictions = []
    gates = []
    keeps = []
    hypothesis_counts = np.zeros(int(model.hypotheses), dtype=np.int64)
    deltas_abs = []
    started = time.time()
    with torch.no_grad():
        for offset in range(0, len(records), int(args.batch_size)):
            end = min(offset + int(args.batch_size), len(records))
            rows = candidate_rows[offset:end]
            batch = {
                "base_norm": torch.from_numpy(base_norm[offset:end]).to(device),
                "query_history": torch.from_numpy(
                    candidate_payload["query_history"][rows].astype(np.float32)
                ).to(device),
                "query_anchor": torch.from_numpy(
                    candidate_payload["query_anchor"][rows].astype(np.float32)
                ).to(device),
                "cand_history": torch.from_numpy(
                    candidate_payload["cand_history"][rows].astype(np.float32)
                ).to(device),
                "cand_residual": torch.from_numpy(
                    candidate_payload["cand_residual"][rows].astype(np.float32)
                ).to(device),
                "cand_valid": torch.from_numpy(
                    candidate_payload["cand_valid"][rows].astype(bool)
                ).to(device),
                "scene_features": torch.from_numpy(
                    scene_features[offset:end]
                ).to(device),
                "static_features": torch.from_numpy(
                    static_features[offset:end]
                ).to(device),
            }
            outputs = model(**batch)
            routes = outputs["route_logits"].argmax(dim=1)
            batch_idx = torch.arange(end - offset, device=device)
            delta = outputs["delta_phys"][batch_idx, routes].cpu().numpy()
            gate = outputs["gate"].cpu().numpy()
            gate = np.where(
                gate >= float(args.min_gate), gate, 0.0
            ).astype(np.float32)
            base_block = base_physical_array[offset:end]
            delta = delta.astype(np.float32) * gate[:, None, None]
            max_lateral = np.abs(delta[..., 1]).max(axis=1)
            base_xy = base_block[..., :2]
            new_xy = base_xy + delta[..., :2]
            path_base = np.linalg.norm(
                np.diff(base_xy, axis=1), axis=-1
            ).sum(axis=1)
            path_new = np.linalg.norm(
                np.diff(new_xy, axis=1), axis=-1
            ).sum(axis=1)
            keep = (
                (max_lateral <= float(args.max_lateral_delta))
                & ((path_new - path_base) >= float(args.min_path_delta))
                & (np.abs(delta).max(axis=(1, 2)) > 1e-4)
            )
            keep = keep & (gate > 0.0)
            scaled_delta = np.where(keep[:, None, None], delta, 0.0)
            refined = (base_block + scaled_delta).astype(np.float32)
            predictions.append(refined)
            gates.append(gate)
            keeps.append(keep)
            deltas_abs.append(
                np.abs(scaled_delta).mean(axis=(1, 2))
            )
            for route in routes.cpu().tolist():
                hypothesis_counts[int(route)] += 1
            if (offset // int(args.batch_size) + 1) % int(args.log_every) == 0:
                log(
                    f"predicted={end}/{len(records)} "
                    f"elapsed={time.time() - started:.0f}s "
                    f"gate_mean={float(np.mean(np.concatenate(gates))):.3f}"
                )
    refined_all = np.concatenate(predictions, axis=0)
    gate_all = np.concatenate(gates, axis=0)
    keep_all = np.concatenate(keeps, axis=0)
    delta_abs_all = np.concatenate(deltas_abs, axis=0)
    applied_tokens = [
        token for index, token in enumerate(tokens) if bool(keep_all[index])
    ]
    log(
        f"guard kept={len(applied_tokens)}/{len(tokens)} "
        f"max_lateral={float(args.max_lateral_delta)} "
        f"min_path_delta={float(args.min_path_delta)}"
    )

    def save_prediction(item) -> None:
        token, array = item
        target = os.path.join(pred_dir, f"{token}.npy")
        temp = target + f".tmp{os.getpid()}.npy"
        np.save(temp, array)
        os.replace(temp, target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(
            pool.map(
                save_prediction,
                [
                    (token, refined_all[index])
                    for index, token in enumerate(tokens)
                ],
            )
        )
    active_tokens = set(tokens)
    linked = 0
    total = 0
    missing_base = 0
    if bool(args.link_baseline):
        linked, total, missing_base = link_baseline_actions(
            args.baseline_actions, pred_dir, active_tokens
        )
    filters_dir = os.path.join(args.out, "filters")
    os.makedirs(filters_dir, exist_ok=True)
    active_yaml = os.path.join(filters_dir, "active_tokens.yaml")
    import yaml

    applied_set = set(applied_tokens)
    score_order = sorted(
        [
            index
            for index in range(len(tokens))
            if tokens[index] in applied_set
        ],
        key=lambda index: (
            str(records[index].get("log", "")),
            tokens[index],
        ),
    )
    with open(active_yaml, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"tokens": [tokens[index] for index in score_order]},
            handle,
            sort_keys=False,
        )
    missing_predictions = [
        token
        for token in active_tokens
        if not os.path.isfile(os.path.join(pred_dir, f"{token}.npy"))
    ]
    if missing_predictions:
        raise RuntimeError(f"missing predictions: {len(missing_predictions)}")
    log(
        f"saved active={len(tokens)} linked_baseline={linked} "
        f"base_files={total} missing_base={missing_base}"
    )
    rows_path = os.path.join(args.out, "rows.jsonl")
    summary_pdm_path = os.path.join(args.out, "summary_pdm.json")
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
        log("running official PDMS scorer")
        subprocess.run(command, check=True, cwd=REPO_ROOT, env=env)
    summary = {
        "config": vars(args),
        "active_tokens": len(tokens),
        "guard_kept": len(applied_tokens),
        "gate_mean": round(float(gate_all.mean()), 5),
        "gate_p10": round(float(np.quantile(gate_all, 0.1)), 5),
        "gate_p50": round(float(np.quantile(gate_all, 0.5)), 5),
        "gate_p90": round(float(np.quantile(gate_all, 0.9)), 5),
        "delta_abs_mean": round(float(delta_abs_all.mean()), 5),
        "hypothesis_counts": hypothesis_counts.tolist(),
        "linked_baseline": linked,
    }
    if os.path.isfile(rows_path) and os.path.isfile(summary_pdm_path):
        scored_rows = load_rows_map(rows_path)
        base_rows = load_rows_map(args.baseline_rows)
        common = [
            token
            for token in tokens
            if token in scored_rows and token in base_rows
        ]
        full_tokens = [
            token for token in scored_rows if token in base_rows
        ]
        new_active = [scored_rows[token] for token in common]
        base_active = [base_rows[token] for token in common]
        new_full = [scored_rows[token] for token in full_tokens]
        base_full = [base_rows[token] for token in full_tokens]
        with open(summary_pdm_path, "r", encoding="utf-8") as handle:
            pdm = json.load(handle)
        applied_common = [
            token
            for token in common
            if token in applied_set
        ]
        new_applied = [scored_rows[token] for token in applied_common]
        base_applied = [base_rows[token] for token in applied_common]
        activity = {
            "status": "complete",
            "official_tokens": int(pdm.get("official_tokens", len(new_full))),
            "predictions": int(pdm.get("predictions", len(new_full))),
            "scored": int(pdm.get("scored", len(new_full))),
            "failed": int(pdm.get("failed", 0)),
            "full": {
                "n": len(new_full),
                "metrics": {
                    key: round(float(pdm.get(key, 0.0)), 5)
                    for key in ACTION_KEYS
                },
                "paired": paired_metrics(new_full, base_full),
            },
            "active_subset": {
                "n": len(common),
                "paired": paired_metrics(new_active, base_active),
            },
            "applied_subset": {
                "n": len(applied_common),
                "paired": paired_metrics(new_applied, base_applied),
            },
        }
        summary["action"] = activity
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
            f"delta={active_pdms['delta']:+.6f} "
            f"se={active_pdms['se']:.6f}"
        )
    log("done")


if __name__ == "__main__":
    main()
