"""Evaluate the memory-route grounded planner on full NAVSIM navtest."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.evaluate import (
    ACTION_KEYS,
    link_baseline_actions,
    load_rows_map,
    paired_metrics,
    resolve_path,
)
from memwam.memflow.route_planner import RouteGroundedPlanner
from memwam.memflow.route_planner_data import (
    RoutePlannerDataset,
    load_planner_records,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def model_inputs(batch: dict) -> dict:
    keys = (
        "visual",
        "points",
        "speeds",
        "sigmas",
        "cand_features",
        "cand_valid",
        "route_bev",
        "action_modes",
        "action_mode_weights",
        "retrieval_candidates",
        "static_features",
        "behavior_features",
        "prior",
        "prior_weights",
        "quality",
        "context",
        "proprio",
    )
    return {key: batch[key] for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--checkpoint", default="outputs/memflow/route_planner/checkpoint_best.pt")
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument("--visual_tokens", default="outputs/memflow/visual_tokens_navtest.npy")
    parser.add_argument("--route_candidates", default="outputs/memflow/route_candidates_navtest.npz")
    parser.add_argument("--route_bev_sidecar", default="outputs/memflow/route_bev_navtest.npz")
    parser.add_argument("--retrieval_sidecar", default="outputs/memflow/retrieval_posterior_navtest.npz")
    parser.add_argument("--out", default="outputs/evaluation/navtest_route_planner")
    parser.add_argument("--baseline_actions", default="outputs/official_eval/navtest/pred_actions")
    parser.add_argument("--baseline_action_rows", default="outputs/baseline/navtest_action/rows.jsonl")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--link_baseline", type=int, default=1)
    parser.add_argument("--score_action", type=int, default=1)
    parser.add_argument("--score_workers", type=int, default=16)
    parser.add_argument("--score_batch", type=int, default=64)
    parser.add_argument(
        "--selection",
        choices=("mixture", "mean", "soft_mean", "utility"),
        default="mixture",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=20)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "records",
        "visual_tokens",
        "route_candidates",
        "route_bev_sidecar",
        "retrieval_sidecar",
        "out",
        "baseline_actions",
        "baseline_action_rows",
    ):
        value = getattr(args, name)
        if value:
            setattr(args, name, resolve_path(value))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    records = load_planner_records(args.records)
    for index, record in enumerate(records):
        record.setdefault("visual_index", index)
    if int(args.limit) > 0:
        records = records[: int(args.limit)]
    dataset = RoutePlannerDataset(
        records,
        split="navtest",
        visual_tokens=args.visual_tokens,
        route_candidates=args.route_candidates,
        route_bev_sidecar=args.route_bev_sidecar,
        retrieval_sidecar=args.retrieval_sidecar,
    )
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = RouteGroundedPlanner(**payload["config"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    loader_kwargs = {
        "num_workers": max(int(args.num_workers), 0),
        "pin_memory": True,
    }
    if int(args.num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(
        dataset,
        batch_size=max(int(args.batch_size), 1),
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    pending = [
        record
        for record in records
        if not os.path.isfile(os.path.join(pred_dir, f"{record['token']}.npy"))
    ]
    log(f"navtest records={len(records)} pending={len(pending)}")
    if pending:
        pending_tokens = {str(r["token"]) for r in pending}
        subset = [r for r in records if str(r["token"]) in pending_tokens]
        dataset = RoutePlannerDataset(
            subset,
            split="navtest",
            visual_tokens=args.visual_tokens,
            route_candidates=args.route_candidates,
            route_bev_sidecar=args.route_bev_sidecar,
            retrieval_sidecar=args.retrieval_sidecar,
        )
        loader = DataLoader(
            dataset,
            batch_size=max(int(args.batch_size), 1),
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )
        started = time.time()
        written = 0
        for batch_index, batch in enumerate(loader):
            tokens = batch["token"]
            batch = move_batch(batch, device)
            with torch.no_grad():
                with torch.autocast(
                    device_type="cuda" if str(device).startswith("cuda") else "cpu",
                    dtype=torch.bfloat16,
                    enabled=str(device).startswith("cuda"),
                ):
                    outputs = model(**model_inputs(batch))
            if args.selection == "mixture" and "mixture_waypoints" in outputs:
                best_xy = (
                    outputs["mixture_waypoints"].float().cpu().numpy()
                )
                best_yaw = outputs["mixture_yaw"].float().cpu().numpy()
                for i, token in enumerate(tokens):
                    physical = np.concatenate(
                        [best_xy[i], best_yaw[i][:, None]], axis=-1
                    ).astype(np.float32)
                    target = os.path.join(pred_dir, f"{token}.npy")
                    temp = target + f".tmp{os.getpid()}.npy"
                    np.save(temp, physical)
                    os.replace(temp, target)
                    written += 1
                if (batch_index + 1) % int(args.log_every) == 0:
                    elapsed = time.time() - started
                    log(
                        f"written={written}/{len(subset)} elapsed={elapsed:.0f}s "
                        f"rate={written / max(elapsed, 1e-9):.1f}/s"
                    )
                continue
            waypoints = outputs["all_waypoints"].float()
            yaw = outputs["all_yaw"].float()
            fixed_index = None
            if args.selection == "mean":
                fixed_index = outputs.get("mean_index")
            elif args.selection == "soft_mean":
                fixed_index = outputs.get("soft_mean_index")
            if fixed_index is not None:
                selected = torch.full(
                    (waypoints.shape[0],),
                    int(fixed_index),
                    dtype=torch.long,
                    device=waypoints.device,
                )
            else:
                utility = outputs["all_utility"].float().masked_fill(
                    ~outputs["proposal_valid"], -1e9
                )
                selected = utility.argmax(dim=-1)
            index = selected[:, None, None, None].expand(
                -1, 1, waypoints.shape[2], 2
            )
            best_xy = waypoints.gather(1, index).squeeze(1).cpu().numpy()
            yaw_idx = selected[:, None, None].expand(-1, 1, yaw.shape[2])
            best_yaw = yaw.gather(1, yaw_idx).squeeze(1).cpu().numpy()
            for i, token in enumerate(tokens):
                physical = np.concatenate(
                    [best_xy[i], best_yaw[i][:, None]], axis=-1
                ).astype(np.float32)
                target = os.path.join(pred_dir, f"{token}.npy")
                temp = target + f".tmp{os.getpid()}.npy"
                np.save(temp, physical)
                os.replace(temp, target)
                written += 1
            if (batch_index + 1) % int(args.log_every) == 0:
                elapsed = time.time() - started
                log(
                    f"written={written}/{len(subset)} elapsed={elapsed:.0f}s "
                    f"rate={written / max(elapsed, 1e-9):.1f}/s"
                )
        log(f"inference done written={written} elapsed={time.time() - started:.0f}s")
    active_tokens = {str(record["token"]) for record in records}
    linked = 0
    if bool(args.link_baseline):
        linked = link_baseline_actions(
            args.baseline_actions, pred_dir, active_tokens
        )
    log(f"active={len(active_tokens)} linked_baseline={linked}")
    scored_path = os.path.join(args.out, "rows.jsonl")
    summary_path = os.path.join(args.out, "summary_pdm.json")
    base_rows = load_rows_map(args.baseline_action_rows)
    need_score = True
    if os.path.isfile(summary_path) and os.path.isfile(scored_path):
        with open(scored_path, "r", encoding="utf-8") as handle:
            scored_count = sum(1 for line in handle if line.strip())
        if scored_count >= len(base_rows):
            need_score = False
    if bool(args.score_action) and need_score:
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        command = [
            sys.executable,
            os.path.join(REPO_ROOT, "scripts", "score_official_pdm.py"),
            "--eval-dir",
            args.out,
            "--out",
            args.out,
            "--workers",
            str(int(args.score_workers)),
            "--batch",
            str(int(args.score_batch)),
        ]
        log("running official PDMS scorer")
        subprocess.run(command, check=True, cwd=REPO_ROOT, env=env)
    if not os.path.isfile(scored_path):
        log("unscored; done")
        return
    scored_rows = load_rows_map(scored_path)
    common = [
        token
        for token in active_tokens
        if token in scored_rows and token in base_rows
    ]
    new_active = [scored_rows[token] for token in common]
    base_active = [base_rows[token] for token in common]
    full_new = list(scored_rows.values())
    full_base = [
        base_rows[token] for token in scored_rows if token in base_rows
    ]
    with open(summary_path, "r", encoding="utf-8") as handle:
        pdm = json.load(handle)
    summary = {
        "config": vars(args),
        "official_tokens": int(pdm.get("official_tokens", len(full_new))),
        "predictions": int(pdm.get("predictions", len(full_new))),
        "scored": int(pdm.get("scored", len(full_new))),
        "failed": int(pdm.get("failed", 0)),
        "full": {
            "n": len(full_new),
            "metrics": {
                key: round(float(pdm.get(key, 0.0)), 5) for key in ACTION_KEYS
            },
            "paired": paired_metrics(full_new, full_base, ACTION_KEYS),
        },
        "active_subset": {
            "n": len(common),
            "paired": paired_metrics(new_active, base_active, ACTION_KEYS),
        },
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(
        "finalize complete pdms="
        f"{summary['full']['metrics']['pdms']} "
        f"full_delta={summary['full']['paired']['pdms']['delta']} "
        f"active_delta={summary['active_subset']['paired']['pdms']['delta']}"
    )


if __name__ == "__main__":
    main()
