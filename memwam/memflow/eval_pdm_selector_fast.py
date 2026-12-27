"""Fast paired PDM evaluation of the PDM verifier on navtest active tokens."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from memwam.memflow.evaluate import (
    ACTION_KEYS,
    load_rows_map,
    paired_metrics,
    resolve_path,
)
from memwam.memflow.pdm_verifier import PDMVerifier
from memwam.memflow.policy_residual import policy_residual_pose
from memwam.memflow.route_planner_data import load_planner_records

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint", default="outputs/memflow/pdm_verifier_v2/checkpoint_best.pt"
    )
    parser.add_argument(
        "--features", default="outputs/memflow/verifier_features_v2_navtest.npz"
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
    parser.add_argument("--out", default="outputs/evaluation/pdm_selector_fast")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--allowed_labels", default="")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-limit", type=int, default=0)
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
        "baseline_actions",
        "baseline_action_rows",
        "out",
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
    allowed_raw = str(args.allowed_labels) or str(
        payload.get("args", {}).get("allowed_labels", "")
    )
    if allowed_raw:
        allowed = {
            int(value) for value in allowed_raw.split(",") if value.strip()
        }
        slot_mask = np.asarray(
            [int(label) in allowed for label in slot_labels], dtype=bool
        )
        slot_valid = slot_valid & slot_mask[None, :]
        log(f"allowed labels={sorted(allowed)}")
    records = load_planner_records(args.records)
    log_map = {str(r["token"]): str(r["log"]) for r in records}
    use_visual = bool(config.get("use_visual", False))
    use_route_bev = bool(config.get("use_route_bev", False))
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
    if use_route_bev:
        with np.load(args.route_bev, allow_pickle=True) as bev_data:
            bev_tokens = [str(t) for t in bev_data["tokens"].tolist()]
            bev_map = {token: i for i, token in enumerate(bev_tokens)}
            bev_mem = np.asarray(bev_data["route_bev"], dtype=np.float16)
        source = np.asarray([bev_map[token] for token in tokens])
        bev_array = bev_mem[source]
    baseline_rows = load_rows_map(args.baseline_action_rows)
    baseline_slot = len(slot_labels) - 1
    selected_labels = np.zeros(len(tokens), dtype=np.int64)
    selected_slots = np.zeros(len(tokens), dtype=np.int64)
    started = time.time()
    with torch.no_grad():
        for offset in range(0, len(tokens), int(args.batch_size)):
            end = min(offset + int(args.batch_size), len(tokens))
            slot_tensor = torch.from_numpy(
                np.array(slot_features[offset:end], dtype=np.float32)
            ).to(device)
            context_tensor = torch.from_numpy(
                np.array(context[offset:end], dtype=np.float32)
            ).to(device)
            valid_tensor = torch.from_numpy(
                np.array(slot_valid[offset:end], dtype=bool)
            ).to(device)
            visual_tensor = None
            if visual_array is not None:
                visual_tensor = torch.from_numpy(
                    np.array(visual_array[offset:end], dtype=np.float16)
                ).to(device)
            bev_tensor = None
            if bev_array is not None:
                bev_tensor = torch.from_numpy(
                    np.array(bev_array[offset:end], dtype=np.float16)
                ).to(device)
            pred = model(
                slot_tensor,
                context_tensor,
                valid_tensor,
                visual_tensor,
                bev_tensor,
            )[:, :, 0]
            proposal_scores = pred[:, :baseline_slot].masked_fill(
                ~valid_tensor[:, :baseline_slot], -1e9
            )
            best_proposal = proposal_scores.argmax(dim=-1)
            base_score = pred[:, baseline_slot]
            if float(args.margin) == 0.0:
                scores = pred.masked_fill(~valid_tensor, -1e9)
                best = scores.argmax(dim=-1)
            else:
                override = (
                    proposal_scores.max(dim=-1).values > base_score + float(args.margin)
                ) & valid_tensor[:, baseline_slot]
                best = torch.where(
                    override,
                    best_proposal,
                    torch.full_like(best_proposal, baseline_slot),
                )
            best_np = best.cpu().numpy()
            selected_slots[offset:end] = best_np
            for i, slot in enumerate(best_np):
                selected_labels[offset + i] = int(slot_labels[int(slot)])
    log(f"selection done elapsed={time.time() - started:.0f}s")
    unique, counts = np.unique(selected_labels, return_counts=True)
    log(
        "selected labels "
        + " ".join(f"{int(u)}:{int(c)}" for u, c in zip(unique, counts))
    )
    # Prepare selected poses for non-baseline tokens.
    residual_tokens = sorted(
        {
            tokens[index]
            for index in range(len(tokens))
            if int(selected_labels[index]) < -1
        }
    )
    base_pose_cache: dict[str, np.ndarray] = {}
    if residual_tokens:
        def load_base_pose(token: str):
            path = os.path.join(args.baseline_actions, f"{token}.npy")
            if not os.path.isfile(path):
                return token, None
            return token, np.load(path).astype(np.float32)

        with ThreadPoolExecutor(max_workers=32) as executor:
            for token, pose in executor.map(load_base_pose, residual_tokens):
                if pose is not None:
                    base_pose_cache[token] = pose
        log(
            f"loaded baseline poses {len(base_pose_cache)}/{len(residual_tokens)}"
        )
    items = []
    item_indices = []
    for index, token in enumerate(tokens):
        label = int(selected_labels[index])
        if label == -1:
            continue
        if label < -1:
            base_pose = base_pose_cache.get(token)
            if base_pose is None:
                continue
            pose = policy_residual_pose(base_pose, label)
        else:
            row = proposal_index.get(token)
            if row is None:
                continue
            xy = np.asarray(waypoints[row, label], dtype=np.float32)
            heading = np.asarray(yaw[row, label], dtype=np.float32)
            pose = np.concatenate([xy, heading[:, None]], axis=-1).astype(np.float32)
        items.append((log_map.get(token, ""), token, [pose]))
        item_indices.append(index)
    if int(args.score_limit) > 0:
        items = items[: int(args.score_limit)]
        item_indices = item_indices[: int(args.score_limit)]
    log(f"scoring {len(items)} selected trajectories")
    scored_rows = {}
    if items:
        with PdmPool("test", workers=int(args.workers)) as pool:
            batch = 256
            for offset in range(0, len(items), batch):
                results = pool.score_many(items[offset : offset + batch])
                for idx, score_list in zip(
                    item_indices[offset : offset + batch], results
                ):
                    scored_rows[tokens[idx]] = score_list[0]
                log(
                    f"scored {min(offset + batch, len(items))}/{len(items)} "
                    f"elapsed={time.time() - started:.0f}s"
                )
    rows = {}
    for index, token in enumerate(tokens):
        base_row = baseline_rows.get(token)
        label = int(selected_labels[index])
        if label == -1 and base_row is not None:
            row = {key: float(base_row[key]) for key in KEYS}
        elif token in scored_rows:
            row = {key: float(scored_rows[token][key]) for key in KEYS}
        elif base_row is not None:
            row = {key: float(base_row[key]) for key in KEYS}
        else:
            row = {key: float("nan") for key in KEYS}
        row["token"] = token
        row["label"] = label
        rows[token] = row
    common = [t for t in tokens if t in baseline_rows]
    new_active = [rows[t] for t in common]
    base_active = [baseline_rows[t] for t in common]
    full_rows = []
    for token, base_row in baseline_rows.items():
        if token in rows:
            full_rows.append(rows[token])
        else:
            full_rows.append(base_row)
    full_base = [baseline_rows[token] for token in rows if token in baseline_rows]
    full_new = [rows[token] for token in rows if token in baseline_rows]
    active_delta = paired_metrics(new_active, base_active, ACTION_KEYS)
    summary = {
        "config": vars(args),
        "active_tokens": len(common),
        "selected_non_baseline": len(items),
        "labels": {str(int(u)): int(c) for u, c in zip(unique, counts)},
        "active_paired": active_delta,
        "full_projected": {
            "n_total": len(baseline_rows),
            "pdms_delta": round(float(active_delta["pdms"]["delta"]) * len(common) / max(len(baseline_rows), 1), 6),
        },
    }
    save_json(os.path.join(args.out, "summary_fast.json"), summary, config=vars(args))
    np.savez(
        os.path.join(args.out, "selected_labels.npz"),
        tokens=np.asarray(tokens),
        labels=selected_labels,
        slots=selected_slots,
    )
    log(
        f"done active n={len(common)} pdms_new={active_delta['pdms']['new']:.5f} "
        f"base={active_delta['pdms']['base']:.5f} "
        f"delta={active_delta['pdms']['delta']:+.5f} "
        f"se={active_delta['pdms']['se']:.5f} "
        f"wins={active_delta['pdms']['wins']} losses={active_delta['pdms']['losses']}"
    )
    for key in ("nc", "dac", "ep", "ttc", "comfort", "ddc"):
        entry = active_delta[key]
        log(
            f"  {key:7s} new={entry['new']:.5f} base={entry['base']:.5f} "
            f"delta={entry['delta']:+.5f}"
        )


if __name__ == "__main__":
    main()
