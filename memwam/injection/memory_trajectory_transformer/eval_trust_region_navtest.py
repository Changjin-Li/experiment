"""Full-navtest evaluation of memory trajectory trust-region refinement.

The Stage-A memory trajectory transformer proposes K trajectory modes on top of
the current action policy. Evaluation keeps the memory-conditioned conservative
mode (``mode_index``) and applies it inside a bounded residual trust region
(``alpha``). An optional scene-risk gate (``heading_span_threshold``) applies the
correction only on high-curvature scenes, where the safety correction dominates
without paying progress costs on straight scenes. The selected proposals replace
the active memory scenes while the inactive scenes keep the reference action
policy, so the reported PDMS covers the complete NAVSIM navtest split (12,146
scenes).
"""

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

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.memory_trajectory_transformer.batch_pdm import TokenBatchPdmPool
from memwam.injection.memory_trajectory_transformer.data import (
    DEFAULT_A2_ACTIONS,
    DEFAULT_NAVTEST_FEATURES,
    denormalize_poses_torch,
    load_navtest_tokens,
)
from memwam.injection.memory_trajectory_transformer.eval_navtest import (
    DEFAULT_A2_ROWS,
    DEFAULT_BASELINE_ROWS,
    METRIC_KEYS,
    load_rows,
    paired_summary,
)
from memwam.injection.memory_trajectory_transformer.model import (
    MemoryTrajectoryTransformer,
)

DEFAULT_STAGE_A = (
    "outputs/memwam/memory_trajectory_transformer/stage_a_refined/checkpoint_best.pt"
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def mean_metrics(rows: dict, tokens) -> dict:
    return {
        key: round(float(np.mean([float(rows[token][key]) for token in tokens])), 5)
        for key in METRIC_KEYS
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--stage-a", default=DEFAULT_STAGE_A)
    parser.add_argument("--features", default=DEFAULT_NAVTEST_FEATURES)
    parser.add_argument("--actions", default=DEFAULT_A2_ACTIONS)
    parser.add_argument("--rows", default=DEFAULT_A2_ROWS)
    parser.add_argument("--baseline-rows", default=DEFAULT_BASELINE_ROWS)
    parser.add_argument(
        "--out",
        default="outputs/memwam/memory_trajectory_transformer/navtest_eval_trust_region_full",
    )
    parser.add_argument("--mode-index", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument(
        "--heading-span-threshold",
        type=float,
        default=-1.0,
        help="Apply the correction only when base mean heading change exceeds this value (rad).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-actions", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("stage_a", "features", "actions", "rows", "baseline_rows", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    started = time.time()
    payload = torch.load(args.stage_a, map_location=device)
    model = MemoryTrajectoryTransformer(**payload["config"]).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    log(
        f"loaded generator params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
        f"mode_index={args.mode_index} alpha={args.alpha}"
    )
    tensors = load_navtest_tokens(features_path=args.features, actions_dir=args.actions)
    tokens = tensors["tokens"]
    if int(args.limit) > 0:
        tokens = tokens[: int(args.limit)]
        tensors = {
            key: value[: int(args.limit)]
            for key, value in tensors.items()
        }
    count = len(tokens)
    all_base = []
    all_selected = []
    mode_index = int(args.mode_index)
    alpha = float(args.alpha)
    with torch.no_grad():
        for start in range(0, count, int(args.batch_size)):
            end = min(start + int(args.batch_size), count)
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
            delta = outputs["delta_phys"].float()[:, mode_index]
            all_base.append(base_phys.cpu().numpy())
            all_selected.append((base_phys + alpha * delta).cpu().numpy())
    base_phys = np.concatenate(all_base, axis=0)
    selected = np.concatenate(all_selected, axis=0)
    log(f"inference tokens={count} elapsed={time.time() - started:.0f}s")
    a2_rows = load_rows(args.rows)
    baseline_rows = load_rows(args.baseline_rows)
    token_log = {
        token: str(a2_rows[token]["log"]) for token in tokens if token in a2_rows
    }
    missing = [token for token in tokens if token not in token_log]
    if missing:
        raise KeyError(f"{len(missing)} active tokens missing from reference rows")
    corrected_mask = np.ones((count,), dtype=bool)
    if float(args.heading_span_threshold) >= 0.0:
        heading_span = np.abs(base_phys[:, :, 2] - base_phys[:, :1, 2]).mean(-1)
        corrected_mask = heading_span >= float(args.heading_span_threshold)
    corrected_indices = np.where(corrected_mask)[0]
    log(
        f"corrected tokens={len(corrected_indices)}/{count} "
        f"heading_span_threshold={args.heading_span_threshold}"
    )
    groups = [
        (token_log[tokens[index]], tokens[index], [selected[index].astype(np.float32)])
        for index in corrected_indices
    ]
    log(f"scoring selected trajectories={len(groups)} workers={args.workers}")
    scored = {}
    with TokenBatchPdmPool(workers=int(args.workers)) as pool:
        for offset in range(0, len(groups), 128):
            chunk = groups[offset : offset + 128]
            results = pool.score_groups(chunk)
            for (_, token, _), option_scores in zip(chunk, results):
                scored[token] = option_scores[0]
            log(
                f"scored {min(offset + 128, len(groups))}/{len(groups)} tokens "
                f"elapsed={time.time() - started:.0f}s"
            )
    active_rows = {}
    for index, token in enumerate(tokens):
        if token in scored:
            active_rows[token] = {
                "token": token,
                "log": token_log[token],
                **{key: float(scored[token].get(key, np.nan)) for key in METRIC_KEYS},
            }
        else:
            active_rows[token] = a2_rows[token]
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as handle:
        for token in tokens:
            handle.write(json.dumps(active_rows[token]) + "\n")
    if bool(args.save_actions):
        pred_dir = os.path.join(args.out, "pred_actions")
        os.makedirs(pred_dir, exist_ok=True)
        applied = np.where(corrected_mask[:, None, None], selected, base_phys)

        def save_prediction(item):
            index, token = item
            np.save(
                os.path.join(pred_dir, f"{token}.npy"),
                applied[index].astype(np.float32),
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            list(pool.map(save_prediction, enumerate(tokens)))
    full_tokens = sorted(a2_rows)
    full_rows = {
        token: (active_rows.get(token, a2_rows[token])) for token in full_tokens
    }
    corrected_tokens = [
        tokens[index] for index in corrected_indices if tokens[index] in scored
    ]
    summary = {
        "active_tokens": count,
        "corrected_tokens": len(corrected_tokens),
        "mode_index": mode_index,
        "alpha": alpha,
        "heading_span_threshold": float(args.heading_span_threshold),
        "stage_a": args.stage_a,
        "features": args.features,
        "actions": args.actions,
        "subset": int(args.limit) > 0,
        "active_vs_a2": paired_summary(tokens, active_rows, a2_rows),
        "corrected_vs_a2": paired_summary(corrected_tokens, active_rows, a2_rows),
        "full_navtest_vs_a2": paired_summary(full_tokens, full_rows, a2_rows),
        "full_navtest_vs_baseline": paired_summary(
            full_tokens, full_rows, baseline_rows
        ),
        "full_navtest_metrics": mean_metrics(full_rows, full_tokens),
        "a2_full_navtest_metrics": mean_metrics(a2_rows, full_tokens),
    }
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    log(
        f"full_navtest pdms={summary['full_navtest_vs_a2']['pdms']:.5f} "
        f"vs_a2 delta={summary['full_navtest_vs_a2']['delta_pdms']:+.6f} "
        f"se={summary['full_navtest_vs_a2']['se_pdms']:.6f} "
        f"active delta={summary['active_vs_a2']['delta_pdms']:+.6f}"
    )
    log(f"done elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
