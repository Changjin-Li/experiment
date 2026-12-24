"""Evaluate the memory trajectory transformer on navtest memory-active tokens."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.memory_trajectory_transformer.data import (
    DEFAULT_A2_ACTIONS,
    DEFAULT_NAVTEST_FEATURES,
    denormalize_poses_torch,
    load_navtest_tokens,
)
from memwam.injection.memory_trajectory_transformer.model import (
    MemoryTrajectoryTransformer,
)

DEFAULT_CHECKPOINT = (
    "outputs/memwam/memory_trajectory_transformer/stage_a_refined/checkpoint_best.pt"
)
DEFAULT_A2_ROWS = "outputs/memwam/rl_eval/safety_risk_gate_full/rows.jsonl"
DEFAULT_BASELINE_ROWS = "outputs/baseline/navtest_action/rows.jsonl"
METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_rows(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return {
            str(row["token"]): row
            for row in (json.loads(line) for line in handle if line.strip())
        }


def paired_summary(tokens, rows_new: dict, rows_ref: dict):
    summary = {"tokens": len(tokens)}
    new_values = [rows_new[token] for token in tokens if token in rows_new]
    ref_values = [rows_ref[token] for token in tokens if token in rows_new]
    for key in METRIC_KEYS:
        a = np.asarray([row[key] for row in new_values], dtype=np.float64)
        b = np.asarray([row[key] for row in ref_values], dtype=np.float64)
        diff = a - b
        summary[key] = round(float(a.mean()), 5) if a.size else 0.0
        summary[f"ref_{key}"] = round(float(b.mean()), 5) if b.size else 0.0
        summary[f"delta_{key}"] = round(float(diff.mean()), 6) if diff.size else 0.0
        summary[f"se_{key}"] = (
            round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 6)
            if len(diff) > 1
            else 0.0
        )
        summary[f"wins_{key}"] = int((diff > 1e-9).sum())
        summary[f"losses_{key}"] = int((diff < -1e-9).sum())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--features", default=DEFAULT_NAVTEST_FEATURES)
    parser.add_argument("--actions", default=DEFAULT_A2_ACTIONS)
    parser.add_argument("--rows", default=DEFAULT_A2_ROWS)
    parser.add_argument("--baseline-rows", default=DEFAULT_BASELINE_ROWS)
    parser.add_argument(
        "--out", default="outputs/memwam/memory_trajectory_transformer/navtest_eval"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--skip-score", type=int, default=0)
    parser.add_argument("--save-all-modes", type=int, default=0)
    parser.add_argument("--selection", default="mode_logits")
    parser.add_argument("--guard-dy", type=float, default=-1.0)
    parser.add_argument("--guard-dx", type=float, default=-1.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "features",
        "actions",
        "rows",
        "baseline_rows",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(os.path.join(args.out, "pred_actions"), exist_ok=True)
    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location=device)
    config = payload["config"]
    model = MemoryTrajectoryTransformer(**config).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    log(
        f"loaded checkpoint={args.checkpoint} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
    )
    tensors = load_navtest_tokens(features_path=args.features, actions_dir=args.actions)
    tokens = tensors["tokens"]
    if int(args.limit) > 0:
        limit = int(args.limit)
        tokens = tokens[:limit]
        tensors = {key: value[:limit] for key, value in tensors.items()}
    count = len(tokens)
    all_base = []
    all_candidates = []
    all_logits = []
    all_gate = []
    batch_size = max(int(args.batch_size), 1)
    started = time.time()
    with torch.no_grad():
        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            video = tensors["video_tokens"][start:end].to(device)
            meta = tensors["meta_features"][start:end].to(device)
            prior = tensors["prior_tokens"][start:end].to(device)
            reliability = tensors["reliability_stats"][start:end].to(device)
            base_norm = tensors["base_norm"][start:end].to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                outputs = model(video, meta, prior, reliability, base_norm)
            base_phys = denormalize_poses_torch(base_norm).float()
            candidates = base_phys.unsqueeze(1) + outputs["delta_phys"].float()
            all_base.append(base_phys.cpu().numpy())
            all_candidates.append(candidates.cpu().numpy())
            all_logits.append(outputs["mode_logits"].float().cpu().numpy())
            all_gate.append(outputs["reliability_gate"].float().cpu().numpy())
            if (start // batch_size) % 5 == 0:
                log(f"inference {end}/{count} elapsed={time.time() - started:.0f}s")
    base_phys = np.concatenate(all_base, axis=0)
    candidates = np.concatenate(all_candidates, axis=0)
    mode_logits = np.concatenate(all_logits, axis=0)
    reliability_gate = np.concatenate(all_gate, axis=0)
    np.savez_compressed(
        os.path.join(args.out, "predictions.npz"),
        tokens=np.asarray(tokens),
        base_phys=base_phys.astype(np.float32),
        candidates=candidates.astype(np.float32),
        mode_logits=mode_logits.astype(np.float32),
        reliability_gate=reliability_gate.astype(np.float32),
    )
    if args.selection == "reliability":
        scores = mode_logits + np.log(np.clip(reliability_gate, 1e-4, 1.0))
    else:
        scores = mode_logits
    best_mode = scores.argmax(axis=-1)
    selected = candidates[np.arange(count), best_mode]
    if float(args.guard_dy) >= 0.0 or float(args.guard_dx) >= 0.0:
        diff = selected - base_phys
        accept = np.ones((count,), dtype=bool)
        if float(args.guard_dy) >= 0.0:
            accept &= np.mean(np.abs(diff[..., 1]), axis=1) <= float(args.guard_dy)
        if float(args.guard_dx) >= 0.0:
            accept &= np.max(np.abs(diff[..., 0]), axis=1) <= float(args.guard_dx)
        selected = np.where(accept[:, None, None], selected, base_phys)
    pred_dir = os.path.join(args.out, "pred_actions")

    def save_prediction(item):
        index, token = item
        np.save(
            os.path.join(pred_dir, f"{token}.npy"),
            selected[index].astype(np.float32),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(save_prediction, enumerate(tokens)))
    if int(args.save_all_modes):
        modes_dir = os.path.join(args.out, "pred_actions_modes")
        os.makedirs(modes_dir, exist_ok=True)
        for index, token in enumerate(tokens):
            for mode in range(candidates.shape[1]):
                path = os.path.join(modes_dir, f"{token}_m{mode}.npy")
                np.save(path, candidates[index, mode].astype(np.float32))
    log(f"wrote predictions tokens={count} elapsed={time.time() - started:.0f}s")
    if bool(args.skip_score):
        return
    with open(args.rows, "r", encoding="utf-8") as handle:
        rows = {
            str(row["token"]): row
            for row in (json.loads(line) for line in handle if line.strip())
        }
    token_log = {token: str(rows[token]["log"]) for token in tokens if token in rows}
    pending = [
        (token_log[token], token, None, selected[index].astype(np.float32))
        for index, token in enumerate(tokens)
        if token in token_log
    ]
    log(f"scoring predictions={len(pending)}")
    scored = {}
    with PdmPool("test", workers=int(args.workers)) as pool:
        for offset in range(0, len(pending), 32):
            batch = pending[offset : offset + 32]
            for (_, token, _, _), result in zip(batch, pool.score(batch)):
                scored[token] = result
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as handle:
        for token in tokens:
            if token in scored:
                row = {"token": token, "log": token_log[token], **scored[token]}
                handle.write(json.dumps(row) + "\n")
    selected_tokens = [token for token in tokens if token in scored]
    a2_rows = load_rows(args.rows)
    baseline_rows = load_rows(args.baseline_rows)
    selected_rows = {token: scored[token] for token in selected_tokens}
    summary = {
        "active_tokens": count,
        "scored": len(selected_tokens),
        "checkpoint": args.checkpoint,
        "selection": args.selection,
        "guard_dy": float(args.guard_dy),
        "guard_dx": float(args.guard_dx),
        "vs_a2": paired_summary(selected_tokens, selected_rows, a2_rows),
        "vs_baseline": paired_summary(selected_tokens, selected_rows, baseline_rows),
    }
    active_set = set(selected_tokens)
    full_tokens = sorted(a2_rows)
    full_rows = dict(selected_rows)
    for token in full_tokens:
        if token not in full_rows and token in a2_rows:
            full_rows[token] = a2_rows[token]
    summary["full_navtest"] = paired_summary(full_tokens, full_rows, a2_rows)
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
