"""Build counterfactual PDM supervision data for the trajectory verifier."""

from __future__ import annotations

import argparse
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

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.memory_trajectory_transformer.batch_pdm import TokenBatchPdmPool
from memwam.paths import NAVSIM_METRIC_CACHE
from memwam.injection.memory_trajectory_transformer.data import (
    DEFAULT_TRAINVAL_BASE,
    DEFAULT_TRAINVAL_FEATURES,
    denormalize_poses_torch,
    load_trainval_tokens,
)
from memwam.injection.memory_trajectory_transformer.model import (
    MemoryTrajectoryTransformer,
)

DEFAULT_CHECKPOINT = (
    "outputs/memwam/memory_trajectory_transformer/stage_a_refined/checkpoint_best.pt"
)
DEFAULT_BASE_ROWS = ""
METRIC_CACHE_ROOT = str(NAVSIM_METRIC_CACHE)
METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_base_rows(path: str) -> dict:
    if not path or not os.path.isfile(path):
        return {}
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            scores = [float(row.get(f"base_{key}", float("nan"))) for key in METRIC_KEYS]
            if all(np.isfinite(scores)):
                rows[str(row["token"])] = scores
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--features", default=DEFAULT_TRAINVAL_FEATURES)
    parser.add_argument("--base", default=DEFAULT_TRAINVAL_BASE)
    parser.add_argument("--base-rows", default=DEFAULT_BASE_ROWS)
    parser.add_argument(
        "--out",
        default="outputs/memwam/memory_trajectory_transformer/verifier_data_refined",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--score-chunk", type=int, default=128)
    parser.add_argument("--metric-cache-root", default=METRIC_CACHE_ROOT)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("checkpoint", "features", "base", "base_rows", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location=device)
    model = MemoryTrajectoryTransformer(**payload["config"]).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    log(f"loaded model params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    tensors = load_trainval_tokens(features_path=args.features, base_path=args.base)
    tokens_all = tensors["tokens"]
    logs_all = tensors["logs"]
    base_rows = load_base_rows(args.base_rows)
    have_base_labels = bool(base_rows)
    log(f"reusable base labels={len(base_rows)}")
    keep = []
    for index, (token, log_name) in enumerate(zip(tokens_all, logs_all)):
        if have_base_labels and token not in base_rows:
            continue
        path = os.path.join(
            args.metric_cache_root, log_name, "unknown", token, "metric_cache.pkl"
        )
        if os.path.isfile(path):
            keep.append(index)
    if int(args.limit) > 0:
        keep = keep[: int(args.limit)]
    keep = np.asarray(keep, dtype=np.int64)
    log(
        f"cached trainval samples={'with base labels' if have_base_labels else 'all'}"
        f"={len(keep)} / {len(tokens_all)}"
    )
    indices = keep
    tokens = [tokens_all[int(index)] for index in indices]
    logs = [logs_all[int(index)] for index in indices]
    count = len(tokens)
    batch_size = max(int(args.batch_size), 1)
    base_list = []
    cand_list = []
    logit_list = []
    gate_list = []
    logvar_list = []
    memory_list = []
    relstat_list = []
    started = time.time()
    with torch.no_grad():
        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            batch_indices = torch.from_numpy(indices[start:end])
            video = tensors["video_tokens"][batch_indices].to(device)
            meta = tensors["meta_features"][batch_indices].to(device)
            prior = tensors["prior_tokens"][batch_indices].to(device)
            reliability = tensors["reliability_stats"][batch_indices].to(device)
            base_norm = tensors["base_norm"][batch_indices].to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                outputs = model(video, meta, prior, reliability, base_norm)
            base_phys = denormalize_poses_torch(base_norm).float()
            candidates = base_phys.unsqueeze(1) + outputs["delta_phys"].float()
            base_list.append(base_phys.cpu().numpy())
            cand_list.append(candidates.cpu().numpy())
            logit_list.append(outputs["mode_logits"].float().cpu().numpy())
            gate_list.append(outputs["reliability_gate"].float().cpu().numpy())
            logvar_list.append(outputs["logvar"].float().cpu().numpy())
            memory_list.append(outputs["memory_summary"].float().cpu().numpy())
            relstat_list.append(reliability.float().cpu().numpy())
            if (start // batch_size) % 10 == 0:
                log(f"inference {end}/{count} elapsed={time.time() - started:.0f}s")
    base_phys = np.concatenate(base_list, axis=0)
    candidates = np.concatenate(cand_list, axis=0)
    mode_logits = np.concatenate(logit_list, axis=0)
    reliability_gate = np.concatenate(gate_list, axis=0)
    logvar = np.concatenate(logvar_list, axis=0)
    memory_summary = np.concatenate(memory_list, axis=0)
    rel_stats = np.concatenate(relstat_list, axis=0)
    num_modes = int(candidates.shape[1])
    if have_base_labels:
        groups = [
            (
                logs[index],
                tokens[index],
                [
                    candidates[index, mode].astype(np.float32)
                    for mode in range(num_modes)
                ],
            )
            for index in range(count)
        ]
    else:
        groups = [
            (
                logs[index],
                tokens[index],
                [base_phys[index].astype(np.float32)]
                + [
                    candidates[index, mode].astype(np.float32)
                    for mode in range(num_modes)
                ],
            )
            for index in range(count)
        ]
    trajectories = count * (num_modes if have_base_labels else num_modes + 1)
    log(
        f"scoring trajectories={trajectories} "
        f"tokens={count} workers={int(args.workers)}"
    )
    scored = np.full((count, num_modes + 1, len(METRIC_KEYS)), np.nan, dtype=np.float32)
    for index, token in enumerate(tokens):
        if have_base_labels:
            scored[index, 0] = base_rows[token]
    score_chunk = max(int(args.score_chunk), 1)
    offset = 0
    option_offset = 1 if have_base_labels else 0
    with TokenBatchPdmPool(workers=int(args.workers)) as pool:
        while offset < len(groups):
            chunk = groups[offset : offset + score_chunk]
            results = pool.score_groups(chunk)
            for local_index, option_scores in enumerate(results):
                row = offset + local_index
                for local_option, scores in enumerate(option_scores):
                    scored[row, local_option + option_offset] = [
                        float(scores.get(key, np.nan)) for key in METRIC_KEYS
                    ]
            offset += len(chunk)
            log(
                f"scored {offset}/{len(groups)} tokens "
                f"elapsed={time.time() - started:.0f}s"
            )
    np.savez_compressed(
        os.path.join(args.out, "verifier_data.npz"),
        tokens=np.asarray(tokens),
        logs=np.asarray(logs),
        base_phys=base_phys.astype(np.float32),
        candidates=candidates.astype(np.float32),
        mode_logits=mode_logits.astype(np.float32),
        reliability_gate=reliability_gate.astype(np.float32),
        logvar=logvar.astype(np.float32),
        memory_summary=memory_summary.astype(np.float32),
        reliability_stats=rel_stats.astype(np.float32),
        option_scores=scored,
        metric_keys=np.asarray(METRIC_KEYS),
    )
    base_pdms = scored[:, 0, 0]
    best_option = scored[:, :, 0].argmax(axis=1)
    best_pdms = scored[np.arange(count), best_option, 0]
    log(
        f"base_pdms={np.nanmean(base_pdms):.5f} "
        f"oracle_best_pdms={np.nanmean(best_pdms):.5f} "
        f"improved_fraction={float(np.mean(best_pdms > base_pdms + 1e-9)):.4f}"
    )
    save_json(
        os.path.join(args.out, "summary.json"),
        {
            "samples": count,
            "base_pdms": float(np.nanmean(base_pdms)),
            "oracle_best_pdms": float(np.nanmean(best_pdms)),
            "improved_fraction": float(np.mean(best_pdms > base_pdms + 1e-9)),
            "option_means": {
                str(option): float(np.nanmean(scored[:, option, 0]))
                for option in range(num_modes + 1)
            },
            "base_label_source": args.base_rows,
            "elapsed": time.time() - started,
        },
        config=vars(args),
    )
    log(f"done elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
