"""Evaluate contextual action-pattern memory on val logs and navtest."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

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
)
from memwam.memflow.route_planner_data import load_planner_records


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def retrieve(
    query_emb: np.ndarray,
    bank_emb: np.ndarray,
    k: int,
    tau: float,
    device: torch.device,
    chunk: int = 1024,
):
    qn = torch.from_numpy(normalize_rows(query_emb).astype(np.float32)).to(device)
    bn = torch.from_numpy(normalize_rows(bank_emb).astype(np.float32)).to(device)
    indices = []
    weights = []
    for offset in range(0, len(qn), chunk):
        end = min(offset + chunk, len(qn))
        sim = qn[offset:end] @ bn.T
        values, idx = sim.topk(min(k, sim.shape[1]), dim=1)
        idx_cpu = idx.cpu().numpy()
        weight_cpu = torch.softmax(values / max(float(tau), 1e-4), dim=1).cpu().numpy()
        indices.append(idx_cpu)
        weights.append(weight_cpu)
    return np.concatenate(indices, axis=0), np.concatenate(weights, axis=0)


def predict_pattern_means(
    weights_np: np.ndarray,
    idx_np: np.ndarray,
    bank_candidate_pattern: np.ndarray,
    bank_outcomes: dict[str, np.ndarray],
    bank_baseline_col: int,
    k_patterns: int,
    device: torch.device,
):
    q_count, k = idx_np.shape
    slots = bank_candidate_pattern.shape[1]
    weights = torch.from_numpy(weights_np.astype(np.float32)).to(device)
    idx = torch.from_numpy(idx_np.astype(np.int64)).to(device)
    cp = torch.from_numpy(bank_candidate_pattern.astype(np.int64)).to(device)[idx]
    pdms = torch.from_numpy(bank_outcomes["pdms"].astype(np.float32)).to(device)[idx]
    mask = (cp >= 0) & torch.isfinite(pdms)
    cp_clamped = cp.clamp_min(0)
    flat_q = torch.arange(q_count, device=device).repeat_interleave(k * slots)
    flat_target = flat_q * int(k_patterns) + cp_clamped.reshape(-1)
    flat_mask = mask.reshape(-1)
    flat_w = weights[:, :, None].expand(q_count, k, slots).reshape(-1)
    denom = torch.zeros(q_count * int(k_patterns), device=device)
    denom.index_add_(0, flat_target[flat_mask], flat_w[flat_mask])
    pdms_flat = torch.nan_to_num(pdms.reshape(-1), nan=0.0)
    num_pdms = torch.zeros(q_count * int(k_patterns), device=device)
    num_pdms.index_add_(
        0, flat_target[flat_mask], (flat_w * pdms_flat)[flat_mask]
    )
    denom = denom.reshape(q_count, k_patterns)
    pred_pdms = (num_pdms.reshape(q_count, k_patterns) / denom.clamp_min(1e-8))
    pred_pdms = torch.where(denom > 1e-6, pred_pdms, torch.full_like(pred_pdms, -1e9))
    base_pdms = torch.from_numpy(
        bank_outcomes["pdms"][:, bank_baseline_col].astype(np.float32)
    ).to(device)[idx]
    base_mean = (weights * torch.nan_to_num(base_pdms, nan=0.0)).sum(dim=1)
    return (
        pred_pdms.cpu().numpy(),
        denom.cpu().numpy(),
        base_mean.cpu().numpy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--out", default="outputs/evaluation/pattern_memory_mvp")
    parser.add_argument("--memory_dir", default="outputs/memflow/pattern_memory_mvp")
    parser.add_argument(
        "--labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument("--k_patterns", type=int, default=64)
    parser.add_argument("--k_neighbors", type=int, default=128)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.01)
    parser.add_argument("--min_support", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score_navtest", type=int, default=0)
    parser.add_argument("--score_workers", type=int, default=32)
    parser.add_argument(
        "--baseline_actions", default="outputs/official_eval/navtest/pred_actions"
    )
    parser.add_argument(
        "--baseline_rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument("--limit_navtest", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "out",
        "memory_dir",
        "labels",
        "baseline_actions",
        "baseline_rows",
        "records",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    memory_dir = args.memory_dir
    tokens = [str(t) for t in np.load(os.path.join(memory_dir, "tokens.npy")).tolist()]
    embeddings = np.load(os.path.join(memory_dir, "context_emb_trainval.npy"))
    labeled_mask = np.load(os.path.join(memory_dir, "labeled_mask.npy"))
    val_mask = np.load(os.path.join(memory_dir, "val_mask.npy"))
    gt_delta = np.load(os.path.join(memory_dir, "gt_delta_raw.npy"))
    pattern_file = np.load(
        os.path.join(memory_dir, f"action_patterns_k{args.k_patterns}.npz"),
        allow_pickle=True,
    )
    gt_pattern = pattern_file["gt_pattern"]
    candidate_patterns = pattern_file["candidate_patterns"]
    centers_raw = pattern_file["centers_raw"]
    slot_labels = [int(x) for x in pattern_file["slot_labels"].tolist()]
    baseline_col = slot_labels.index(-1)
    labels = np.load(args.labels, allow_pickle=True)
    outcomes = {
        key: np.asarray(labels[key], dtype=np.float32) for key in ACTION_KEYS
    }
    train_rows = np.flatnonzero(labeled_mask & (~val_mask))
    val_rows = np.flatnonzero(labeled_mask & val_mask)
    log(
        f"memory train={len(train_rows)} val={len(val_rows)} "
        f"k_patterns={args.k_patterns}"
    )
    idx_val, w_val = retrieve(
        embeddings[val_rows],
        embeddings[train_rows],
        int(args.k_neighbors),
        float(args.tau),
        device,
    )
    bank_gt = gt_pattern[train_rows]
    pred_pdms, pred_support, pred_base = predict_pattern_means(
        w_val,
        idx_val,
        candidate_patterns[train_rows],
        {key: values[train_rows] for key, values in outcomes.items()},
        baseline_col,
        int(args.k_patterns),
        device,
    )
    # Pattern prediction metrics.
    neighbor_patterns = bank_gt[idx_val]
    pattern_votes = np.zeros((len(val_rows), int(args.k_patterns)), dtype=np.float32)
    for row in range(len(val_rows)):
        valid = neighbor_patterns[row] >= 0
        np.add.at(
            pattern_votes[row],
            neighbor_patterns[row][valid].astype(np.int64),
            w_val[row][valid],
        )
    true_val_patterns = gt_pattern[val_rows]
    valid_pat = true_val_patterns >= 0
    top1 = (pattern_votes[valid_pat].argmax(axis=1) == true_val_patterns[valid_pat]).mean()
    top3 = np.mean(
        [
            true_val_patterns[i]
            in np.argsort(-pattern_votes[i])[:3]
            for i in np.flatnonzero(valid_pat)
        ]
    )
    # Outcome prediction on val candidate slots.
    val_cp = candidate_patterns[val_rows]
    val_pdms = outcomes["pdms"][val_rows]
    valid_slots = (val_cp >= 0) & np.isfinite(val_pdms)
    pred_slot = np.full(val_pdms.shape, -1e9, dtype=np.float32)
    q_idx, s_idx = np.where(valid_slots)
    pred_slot[q_idx, s_idx] = pred_pdms[q_idx, val_cp[q_idx, s_idx]]
    pred_mask = valid_slots & (pred_slot > -1e8)
    actual = val_pdms[pred_mask]
    predicted = pred_slot[pred_mask]
    mae = float(np.abs(predicted - actual).mean())
    corr = float(np.corrcoef(predicted, actual)[0, 1])
    # Global per-pattern mean baseline for comparison.
    global_means = np.zeros((int(args.k_patterns),), dtype=np.float32)
    global_counts = np.zeros((int(args.k_patterns),), dtype=np.float32)
    bank_cp = candidate_patterns[train_rows]
    bank_pdms = outcomes["pdms"][train_rows]
    bank_valid = (bank_cp >= 0) & np.isfinite(bank_pdms)
    np.add.at(
        global_means,
        bank_cp[bank_valid].astype(np.int64),
        bank_pdms[bank_valid],
    )
    np.add.at(global_counts, bank_cp[bank_valid].astype(np.int64), 1.0)
    global_means = np.where(global_counts > 0, global_means / np.maximum(global_counts, 1.0), -1e9)
    global_pred = global_means[val_cp[pred_mask]]
    global_mae = float(np.abs(global_pred - actual).mean())
    log(
        f"pattern top1={top1:.3f} top3={top3:.3f} "
        f"outcome mae={mae:.4f} corr={corr:.3f} global_mae={global_mae:.4f}"
    )
    # Val selection over actual candidate slots (includes baseline slot).
    val_base_pdms = val_pdms[:, baseline_col]
    val_base_pattern = val_cp[:, baseline_col]
    pred_base_slot = pred_pdms[np.arange(len(val_rows)), val_base_pattern]
    selection_results = {}
    for margin in (0.0, 0.005, 0.01, 0.02, 0.05):
        best_slot = pred_slot.argmax(axis=1)
        best_score = pred_slot.max(axis=1)
        override = best_score > pred_base_slot + margin
        choice = np.where(override, best_slot, baseline_col)
        chosen_pdms = val_pdms[np.arange(len(val_rows)), choice]
        finite = np.isfinite(chosen_pdms) & np.isfinite(val_base_pdms)
        delta = chosen_pdms[finite] - val_base_pdms[finite]
        selection_results[str(margin)] = {
            "delta": float(delta.mean()),
            "override": float(override.mean()),
            "wins": float((delta > 1e-9).mean()),
            "losses": float((delta < -1e-9).mean()),
            "base": float(val_base_pdms[finite].mean()),
            "selected": float(chosen_pdms[finite].mean()),
        }
        log(
            f"val margin={margin:.3f} delta={delta.mean():+.5f} "
            f"override={override.mean():.2f} wins={(delta > 1e-9).mean():.2f} "
            f"losses={(delta < -1e-9).mean():.2f}"
        )
    summary = {
        "k_patterns": int(args.k_patterns),
        "k_neighbors": int(args.k_neighbors),
        "tau": float(args.tau),
        "pattern_top1": float(top1),
        "pattern_top3": float(top3),
        "outcome_mae": mae,
        "outcome_corr": corr,
        "global_outcome_mae": global_mae,
        "selection": selection_results,
    }
    # Navtest pattern retrieval + reconstruction.
    if int(args.score_navtest) == 1:
        bank_rows = np.flatnonzero(labeled_mask)
        nav = np.load(os.path.join(memory_dir, "context_navtest.npz"), allow_pickle=True)
        nav_tokens = [str(t) for t in nav["tokens"].tolist()]
        nav_emb = np.asarray(nav["embeddings"], dtype=np.float32)
        nav_records = load_planner_records(args.records)
        nav_log_map = {str(r["token"]): str(r["log"]) for r in nav_records}
        if int(args.limit_navtest) > 0:
            nav_tokens = nav_tokens[: int(args.limit_navtest)]
            nav_emb = nav_emb[: int(args.limit_navtest)]
        idx_nav, w_nav = retrieve(
            nav_emb,
            embeddings[bank_rows],
            int(args.k_neighbors),
            float(args.tau),
            device,
        )
        npred_pdms, npred_support, npred_base = predict_pattern_means(
            w_nav,
            idx_nav,
            candidate_patterns[bank_rows],
            {key: values[bank_rows] for key, values in outcomes.items()},
            baseline_col,
            int(args.k_patterns),
            device,
        )
        npred_pdms = np.where(
            npred_support >= float(args.min_support), npred_pdms, -1e9
        )
        best_pattern = npred_pdms.argmax(axis=1)
        best_pdms = npred_pdms[np.arange(len(nav_tokens)), best_pattern]
        override = best_pdms > npred_base + float(args.margin)
        selected_patterns = np.where(override, best_pattern, -1)
        # Retrieve weighted GT delta for each selected pattern from neighbors.
        bank_gt_delta = gt_delta[bank_rows]
        bank_gt_pat = gt_pattern[bank_rows]
        delta_out = np.zeros((len(nav_tokens), 24), dtype=np.float32)
        for row in range(len(nav_tokens)):
            pattern = int(selected_patterns[row])
            if pattern < 0:
                continue
            nei = idx_nav[row]
            mask = bank_gt_pat[nei] == pattern
            if np.any(mask):
                w = w_nav[row][mask]
                if float(w.sum()) > 1e-6:
                    delta_out[row] = (
                        (bank_gt_delta[nei][mask] * w[:, None]).sum(axis=0)
                        / float(w.sum())
                    )
                    continue
            delta_out[row] = centers_raw[pattern]
        base_rows = load_rows_map(args.baseline_rows)
        base_paths = {
            token: os.path.join(args.baseline_actions, f"{token}.npy")
            for token in nav_tokens
        }

        def load_base(token: str):
            return token, np.load(base_paths[token]).astype(np.float32)

        with ThreadPoolExecutor(max_workers=32) as executor:
            base_poses = dict(executor.map(load_base, nav_tokens))
        selected_poses = {}
        for row, token in enumerate(nav_tokens):
            pattern = int(selected_patterns[row])
            if pattern < 0:
                continue
            base = base_poses[token]
            pose = base.copy()
            pose[:, :2] = base[:, :2] + delta_out[row, :16].reshape(8, 2)
            pose[:, 2] = wrap_angle(base[:, 2] + delta_out[row, 16:24])
            selected_poses[token] = pose.astype(np.float32)
        log(
            f"navtest override={len(selected_poses)}/{len(nav_tokens)} "
            f"patterns={len(np.unique(selected_patterns[selected_patterns >= 0]))}"
        )
        scored_rows = {}
        if selected_poses:
            items = []
            item_tokens = []
            for token, pose in selected_poses.items():
                items.append((nav_log_map[token], token, [pose]))
                item_tokens.append(token)
            with PdmPool("test", workers=int(args.score_workers)) as pool:
                for offset in range(0, len(items), 256):
                    results = pool.score_many(items[offset : offset + 256])
                    for token, score_list in zip(
                        item_tokens[offset : offset + 256], results
                    ):
                        scored_rows[token] = score_list[0]
                    log(
                        f"navtest scored {min(offset + 256, len(items))}/{len(items)}"
                    )
        new_active = []
        base_active = []
        for token in nav_tokens:
            base_row = base_rows.get(token)
            if base_row is None:
                continue
            if token in scored_rows:
                row = dict(scored_rows[token])
            else:
                row = {key: float(base_row[key]) for key in ACTION_KEYS}
            new_active.append(row)
            base_active.append(base_row)
        delta_metrics = paired_metrics(new_active, base_active, ACTION_KEYS)
        summary["navtest"] = {
            "tokens": len(nav_tokens),
            "override": len(selected_poses),
            "active_paired": delta_metrics,
        }
        np.savez(
            os.path.join(args.out, "navtest_pattern_selection.npz"),
            tokens=np.asarray(nav_tokens),
            selected_patterns=selected_patterns,
            delta=delta_out,
            pred_pdms=best_pdms,
            pred_base=npred_base,
        )
        log(
            f"navtest pdms_new={delta_metrics['pdms']['new']:.5f} "
            f"base={delta_metrics['pdms']['base']:.5f} "
            f"delta={delta_metrics['pdms']['delta']:+.5f} "
            f"wins={delta_metrics['pdms']['wins']} "
            f"losses={delta_metrics['pdms']['losses']}"
        )
        for key in ACTION_KEYS:
            entry = delta_metrics[key]
            log(
                f"  {key:7s} new={entry['new']:.5f} base={entry['base']:.5f} "
                f"delta={entry['delta']:+.5f}"
            )
    save_json(
        os.path.join(args.out, f"summary_k{args.k_patterns}.json"),
        summary,
        config=vars(args),
    )
    log(f"saved summary to {args.out}")


if __name__ == "__main__":
    main()
