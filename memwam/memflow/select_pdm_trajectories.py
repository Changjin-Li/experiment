"""Select planner or baseline trajectories with the PDM verifier and score full navtest."""

from __future__ import annotations

import argparse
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
from memwam.memflow.evaluate import (
    ACTION_KEYS,
    link_baseline_actions,
    load_rows_map,
    paired_metrics,
    resolve_path,
)
from memwam.memflow.pdm_verifier import PDMVerifier
from memwam.memflow.policy_residual import policy_residual_pose
from memwam.memflow.route_planner_data import load_planner_records


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _link_or_copy(source: str, target: str) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint", default="outputs/memflow/pdm_verifier/checkpoint_best.pt"
    )
    parser.add_argument(
        "--features", default="outputs/memflow/verifier_features_navtest.npz"
    )
    parser.add_argument(
        "--proposals", default="outputs/memflow/route_proposals_navtest.npz"
    )
    parser.add_argument(
        "--visual_tokens", default="outputs/memflow/visual_tokens_6x7_navtest.npy"
    )
    parser.add_argument(
        "--route_bev", default="outputs/memflow/route_bev_navtest.npz"
    )
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument(
        "--baseline-actions", default="outputs/official_eval/navtest/pred_actions"
    )
    parser.add_argument(
        "--baseline-action-rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--out", default="outputs/evaluation/navtest_route_pdm_selector"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--link-baseline", type=int, default=1)
    parser.add_argument("--score-action", type=int, default=1)
    parser.add_argument("--score-workers", type=int, default=16)
    parser.add_argument("--score-batch", type=int, default=64)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "features",
        "proposals",
        "visual_tokens",
        "route_bev",
        "records",
        "out",
        "baseline_actions",
        "baseline_action_rows",
    ):
        value = getattr(args, name)
        if value:
            setattr(args, name, resolve_path(value))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    features = np.load(args.features, allow_pickle=True)
    proposals = np.load(args.proposals, allow_pickle=True)
    tokens = [str(t) for t in features["tokens"].tolist()]
    proposal_tokens = [str(t) for t in proposals["tokens"].tolist()]
    proposal_index = {token: i for i, token in enumerate(proposal_tokens)}
    slot_labels = features["slot_labels"]
    slot_features = features["slot_features"]
    context = features["context"]
    slot_valid = features["slot_valid"]
    waypoints = proposals["waypoints"]
    yaw = proposals["yaw"]
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = payload["config"]
    model = PDMVerifier(**config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    context_width = int(config.get("context_dim", context.shape[1]))
    if context.shape[1] != context_width:
        context = context[:, :context_width]
    use_visual = bool(config.get("use_visual", False))
    use_route_bev = bool(config.get("use_route_bev", False))
    records = load_planner_records(args.records)
    visual_array = None
    bev_array = None
    if use_visual:
        record_tokens = [str(r["token"]) for r in records]
        visual_map = {token: i for i, token in enumerate(record_tokens)}
        visual_mem = np.load(args.visual_tokens, mmap_mode="r")
        source = np.asarray([visual_map[token] for token in tokens])
        visual_array = np.empty(
            (len(tokens), int(visual_mem.shape[1]), int(visual_mem.shape[2])),
            dtype=np.float16,
        )
        for offset in range(0, len(tokens), 256):
            chunk = source[offset : offset + 256]
            visual_array[offset : offset + len(chunk)] = np.asarray(
                visual_mem[chunk], dtype=np.float16
            )
        log(f"loaded visual tokens {visual_array.shape}")
    if use_route_bev:
        with np.load(args.route_bev, allow_pickle=True) as bev_data:
            bev_tokens = [str(t) for t in bev_data["tokens"].tolist()]
            bev_map = {token: i for i, token in enumerate(bev_tokens)}
            bev_mem = np.asarray(bev_data["route_bev"], dtype=np.float16)
        source = np.asarray([bev_map[token] for token in tokens])
        bev_array = bev_mem[source]
        log(f"loaded route bev {bev_array.shape}")
    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    active_tokens = {str(r["token"]) for r in records}
    started = time.time()
    selected_baseline = 0
    selected_proposal = 0
    selected_residual = 0
    written = 0
    batch_size = max(int(args.batch_size), 1)
    with torch.no_grad():
        for offset in range(0, len(tokens), batch_size):
            batch_tokens = tokens[offset : offset + batch_size]
            slot_tensor = torch.from_numpy(
                np.array(slot_features[offset : offset + len(batch_tokens)], dtype=np.float32)
            ).to(device)
            context_tensor = torch.from_numpy(
                np.array(context[offset : offset + len(batch_tokens)], dtype=np.float32)
            ).to(device)
            valid_tensor = torch.from_numpy(
                np.array(slot_valid[offset : offset + len(batch_tokens)], dtype=bool)
            ).to(device)
            visual_tensor = None
            if visual_array is not None:
                visual_tensor = torch.from_numpy(
                    np.array(
                        visual_array[offset : offset + len(batch_tokens)],
                        dtype=np.float16,
                    )
                ).to(device)
            bev_tensor = None
            if bev_array is not None:
                bev_tensor = torch.from_numpy(
                    np.array(
                        bev_array[offset : offset + len(batch_tokens)],
                        dtype=np.float16,
                    )
                ).to(device)
            pred = model(
                slot_tensor,
                context_tensor,
                valid_tensor,
                visual_tensor,
                bev_tensor,
            )[:, :, 0]
            baseline_slot = len(slot_labels) - 1
            proposal_scores = pred[:, :baseline_slot].masked_fill(
                ~valid_tensor[:, :baseline_slot], -1e9
            )
            best_proposal = proposal_scores.argmax(dim=-1)
            override = (
                proposal_scores.max(dim=-1).values
                > pred[:, baseline_slot] + float(args.margin)
            )
            override = override & valid_tensor[:, baseline_slot]
            best_slots = torch.where(
                override,
                best_proposal,
                torch.full_like(best_proposal, baseline_slot),
            ).cpu().numpy()
            for i, token in enumerate(batch_tokens):
                if token not in active_tokens:
                    continue
                slot = int(best_slots[i])
                target = os.path.join(pred_dir, f"{token}.npy")
                temp = target + f".tmp{os.getpid()}.npy"
                label = int(slot_labels[slot])
                if label < -1:
                    base_path = os.path.join(
                        args.baseline_actions, f"{token}.npy"
                    )
                    base_pose = np.load(base_path).astype(np.float32)
                    physical = policy_residual_pose(base_pose, label)
                    np.save(temp, physical)
                    selected_residual += 1
                elif label == -1:
                    _link_or_copy(
                        os.path.join(args.baseline_actions, f"{token}.npy"), temp
                    )
                    selected_baseline += 1
                else:
                    row = proposal_index.get(token)
                    if row is None:
                        _link_or_copy(
                            os.path.join(args.baseline_actions, f"{token}.npy"),
                            temp,
                        )
                        selected_baseline += 1
                    else:
                        xy = np.asarray(
                            waypoints[row, label], dtype=np.float32
                        )
                        heading = np.asarray(
                            yaw[row, label], dtype=np.float32
                        )
                        physical = np.concatenate(
                            [xy, heading[:, None]], axis=-1
                        ).astype(np.float32)
                        np.save(temp, physical)
                        selected_proposal += 1
                os.replace(temp, target)
                written += 1
            if (offset // batch_size + 1) % 20 == 0:
                log(
                    f"selected {written}/{len(tokens)} "
                    f"proposal={selected_proposal} "
                    f"residual={selected_residual} "
                    f"baseline={selected_baseline} "
                    f"elapsed={time.time() - started:.0f}s"
                )
    log(
        f"selection done written={written} proposal={selected_proposal} "
        f"residual={selected_residual} "
        f"baseline={selected_baseline} elapsed={time.time() - started:.0f}s"
    )
    linked = 0
    if bool(args.link_baseline):
        linked = link_baseline_actions(
            args.baseline_actions, pred_dir, active_tokens
        )
    log(f"linked baseline={linked}")
    scored_path = os.path.join(args.out, "rows.jsonl")
    summary_path = os.path.join(args.out, "summary_pdm.json")
    need_score = True
    if os.path.isfile(summary_path) and os.path.isfile(scored_path):
        with open(scored_path, "r", encoding="utf-8") as handle:
            scored_count = sum(1 for line in handle if line.strip())
        base_rows = load_rows_map(args.baseline_action_rows)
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
    base_rows = load_rows_map(args.baseline_action_rows)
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
        "selected_proposal": selected_proposal,
        "selected_residual": selected_residual,
        "selected_baseline": selected_baseline,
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
