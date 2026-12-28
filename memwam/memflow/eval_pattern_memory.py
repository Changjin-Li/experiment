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
from memwam.memflow.policy_residual import policy_residual_pose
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


def predict_pattern_metrics_all(
    weights_np: np.ndarray,
    idx_np: np.ndarray,
    bank_candidate_pattern: np.ndarray,
    bank_outcomes: dict[str, np.ndarray],
    baseline_col: int,
    k_patterns: int,
    device: torch.device,
):
    """Predict per-pattern expected metric vector and baseline mean per query."""
    q_count, k = idx_np.shape
    slots = bank_candidate_pattern.shape[1]
    weights = torch.from_numpy(weights_np.astype(np.float32)).to(device)
    idx = torch.from_numpy(idx_np.astype(np.int64)).to(device)
    cp = torch.from_numpy(bank_candidate_pattern.astype(np.int64)).to(device)[idx]
    flat_q = torch.arange(q_count, device=device).repeat_interleave(k * slots)
    flat_cp = cp.reshape(-1)
    valid_cp = flat_cp >= 0
    flat_target = flat_q * int(k_patterns) + flat_cp.clamp_min(0)
    flat_w = weights[:, :, None].expand(q_count, k, slots).reshape(-1)
    support = torch.zeros(q_count * int(k_patterns), device=device)
    support.index_add_(0, flat_target[valid_cp], flat_w[valid_cp])
    pred = {}
    base = {}
    for key, values in bank_outcomes.items():
        values_ar = np.asarray(values, dtype=np.float32)
        tensor = torch.from_numpy(values_ar).to(device)[idx]
        flat_v = tensor.reshape(-1)
        finite = torch.isfinite(flat_v)
        mask = valid_cp & finite
        denom = torch.zeros(q_count * int(k_patterns), device=device)
        denom.index_add_(0, flat_target[mask], flat_w[mask])
        num = torch.zeros(q_count * int(k_patterns), device=device)
        num.index_add_(
            0, flat_target[mask], (flat_w * torch.nan_to_num(flat_v, nan=0.0))[mask]
        )
        out = torch.where(
            denom > 1e-6,
            num / denom.clamp_min(1e-8),
            torch.full_like(num, float("nan")),
        )
        pred[key] = out.reshape(q_count, int(k_patterns)).cpu().numpy()
        base_values = torch.from_numpy(
            values_ar[:, baseline_col].astype(np.float32)
        ).to(device)[idx]
        base_mask = torch.isfinite(base_values)
        base_denom = (weights * base_mask.float()).sum(dim=1).clamp_min(1e-8)
        base[key] = (
            (weights * torch.nan_to_num(base_values, nan=0.0)).sum(dim=1)
            / base_denom
        ).cpu().numpy()
    return pred, support.reshape(q_count, int(k_patterns)).cpu().numpy(), base


def delta_vector(pose: np.ndarray, base: np.ndarray) -> np.ndarray:
    delta_xy = (pose[..., :2] - base[..., :2]).reshape(*pose.shape[:-2], 16)
    dyaw = wrap_angle(pose[..., 2] - base[..., 2])
    return np.concatenate([delta_xy, dyaw], axis=-1).astype(np.float32)


def assign_patterns(
    x: np.ndarray, centers_std: np.ndarray, device: torch.device, chunk: int = 4096
) -> np.ndarray:
    center_t = torch.from_numpy(centers_std.astype(np.float32)).to(device)
    output = np.zeros((len(x),), dtype=np.int64)
    for offset in range(0, len(x), chunk):
        end = min(offset + chunk, len(x))
        values = torch.from_numpy(x[offset:end].astype(np.float32)).to(device)
        dist = torch.cdist(values, center_t)
        output[offset:end] = dist.argmin(dim=1).cpu().numpy()
    return output


def build_candidate_slots(
    token: str,
    prop_index: int,
    slot_labels: list[int],
    waypoints: np.ndarray,
    yaw: np.ndarray,
    valid: np.ndarray,
    base: np.ndarray,
) -> list[tuple[int, np.ndarray]]:
    slots = []
    for col, label in enumerate(slot_labels):
        if label == -1:
            slots.append((col, base))
        elif label >= 0:
            if not bool(valid[prop_index, label]):
                continue
            xy = np.asarray(waypoints[prop_index, label], dtype=np.float32)
            heading = np.asarray(yaw[prop_index, label], dtype=np.float32)
            slots.append((col, np.concatenate([xy, heading[:, None]], axis=-1)))
        else:
            slots.append((col, policy_residual_pose(base, label).astype(np.float32)))
    return slots


def eval_navtest_candidates(
    args,
    nav_tokens: list[str],
    pred_metrics: dict[str, np.ndarray],
    pred_support: np.ndarray,
    base_means: dict[str, np.ndarray],
    centers_std: np.ndarray,
    pattern_mean: np.ndarray,
    pattern_std: np.ndarray,
    slot_labels: list[int],
    baseline_col: int,
    records: list[dict],
    device: torch.device,
) -> dict | None:
    log_map = {str(r["token"]): str(r["log"]) for r in records}
    proposals = np.load(args.proposals_navtest, allow_pickle=True)
    prop_tokens = [str(t) for t in proposals["tokens"].tolist()]
    prop_map = {t: i for i, t in enumerate(prop_tokens)}
    waypoints = proposals["waypoints"]
    yaw = proposals["yaw"]
    valid = proposals["valid"]
    slot_count = len(slot_labels)
    base_paths = {
        token: os.path.join(args.baseline_actions, f"{token}.npy")
        for token in nav_tokens
    }

    def load_base(token: str):
        path = base_paths[token]
        if not os.path.isfile(path):
            return token, None
        return token, np.load(path).astype(np.float32)

    with ThreadPoolExecutor(max_workers=32) as executor:
        base_poses = {
            token: pose for token, pose in executor.map(load_base, nav_tokens) if pose is not None
        }
    log(f"loaded navtest baseline actions={len(base_poses)}/{len(nav_tokens)}")
    standard = np.maximum(pattern_std, 1e-3)
    deltas = np.zeros((len(nav_tokens), slot_count, 24), dtype=np.float32)
    cand_patterns = np.full((len(nav_tokens), slot_count), -1, dtype=np.int16)
    slot_valid = np.zeros((len(nav_tokens), slot_count), dtype=bool)
    pose_table: dict[str, dict[int, np.ndarray]] = {}
    for row, token in enumerate(nav_tokens):
        base = base_poses.get(token)
        if base is None:
            pose_table[token] = {}
            continue
        index = prop_map[token]
        slots = build_candidate_slots(
            token,
            index,
            slot_labels,
            waypoints,
            yaw,
            valid,
            base,
        )
        table = {}
        for col, pose in slots:
            slot_valid[row, col] = True
            table[col] = pose
            deltas[row, col] = delta_vector(pose, base)
        pose_table[token] = table
    flat_rows, flat_cols = np.where(slot_valid)
    flat_std = (deltas[flat_rows, flat_cols] - pattern_mean) / standard
    flat_assign = assign_patterns(flat_std, centers_std, device)
    cand_patterns[flat_rows, flat_cols] = flat_assign.astype(np.int16)
    log(f"assigned navtest candidates slots={int(slot_valid.sum())}")
    q_count = len(nav_tokens)
    base_pattern = cand_patterns[:, baseline_col].astype(np.int64)
    clamped_base = np.maximum(base_pattern, 0)
    row_index = np.arange(q_count)
    base_pred = {}
    for key in ACTION_KEYS:
        raw = pred_metrics[key][row_index, clamped_base]
        raw = np.where(np.isfinite(raw), raw, base_means[key])
        base_pred[key] = np.where(base_pattern >= 0, raw, base_means[key])
    base_support_ok = (base_pattern >= 0) & (
        pred_support[row_index, clamped_base] >= float(args.min_support)
    )
    base_pred["pdms"] = np.where(
        base_support_ok, base_pred["pdms"], base_means["pdms"]
    )
    pred_slot = {
        key: np.full((q_count, slot_count), np.nan, dtype=np.float32)
        for key in ACTION_KEYS
    }
    support_ok = np.zeros((q_count, slot_count), dtype=bool)
    for row in range(q_count):
        valid_cols = np.flatnonzero(slot_valid[row])
        if len(valid_cols) == 0:
            continue
        pats = cand_patterns[row, valid_cols].astype(np.int64)
        for key in ACTION_KEYS:
            pred_slot[key][row, valid_cols] = pred_metrics[key][row, pats]
        support_ok[row, valid_cols] = pred_support[row, pats] >= float(
            args.min_support
        )
    eligible = slot_valid & support_ok & np.isfinite(pred_slot["pdms"])
    gates = (
        ("nc", float(args.gate_nc_drop)),
        ("ttc", float(args.gate_ttc_drop)),
        ("comfort", float(args.gate_comfort_drop)),
    )
    for key, drop in gates:
        if drop < 0.999:
            eligible &= np.nan_to_num(
                pred_slot[key], nan=-1e9
            ) >= (base_pred[key][:, None] - drop)
    pdms_slot = np.where(eligible, pred_slot["pdms"], -1e9)
    margins = [float(x) for x in str(args.margin_sweep).split(",") if x.strip()]
    choices = {}
    for margin in margins:
        best_slot = pdms_slot.argmax(axis=1)
        best_score = pdms_slot.max(axis=1)
        override = best_score > base_pred["pdms"] + margin
        chosen = np.where(override, best_slot, baseline_col)
        choices[margin] = chosen
        log(
            f"candidate margin={margin:.3f} override="
            f"{float(np.mean([(chosen[r] != baseline_col and bool(eligible[r, chosen[r]])) for r in range(q_count)])):.3f}"
        )
    # Collect unique chosen poses per token across margins.
    unique_poses: dict[str, list[np.ndarray]] = {}
    unique_keys: dict[str, dict[bytes, int]] = {}
    score_requests: list[tuple[str, int, int]] = []
    for margin in margins:
        chosen = choices[margin]
        for row, token in enumerate(nav_tokens):
            if token not in pose_table or len(pose_table[token]) == 0:
                continue
            col = int(chosen[row])
            if col == baseline_col or not slot_valid[row, col]:
                continue
            pose = pose_table[token][col]
            key = pose.tobytes()
            keys = unique_keys.setdefault(token, {})
            if key not in keys:
                keys[key] = len(unique_poses.setdefault(token, []))
                unique_poses[token].append(pose)
            score_requests.append((margin, row, keys[key]))
    log(
        f"scoring unique poses tokens={len(unique_poses)} "
        f"total={sum(len(v) for v in unique_poses.values())}"
    )
    items = [
        (log_map[token], token, poses)
        for token, poses in unique_poses.items()
        if token in log_map
    ]
    tokens_order = [item[1] for item in items]
    scored: dict[str, list[dict]] = {}
    if items:
        with PdmPool("test", workers=int(args.score_workers)) as pool:
            for offset in range(0, len(items), 256):
                batch = items[offset : offset + 256]
                results = pool.score_many(batch)
                for token, score_list in zip(tokens_order[offset : offset + 256], results):
                    scored[token] = score_list
                log(f"scored {min(offset + 256, len(items))}/{len(items)}")
    base_rows = load_rows_map(args.baseline_rows)
    result_summary = {}
    for margin in margins:
        chosen = choices[margin]
        new_rows = []
        base_active = []
        active_new = []
        active_base = []
        override_count = 0
        for row, token in enumerate(nav_tokens):
            base_row = base_rows.get(token)
            if base_row is None:
                continue
            col = int(chosen[row])
            if col == baseline_col or not slot_valid[row, col]:
                new_row = {key: float(base_row[key]) for key in ACTION_KEYS}
            else:
                pose = pose_table[token][col]
                pos_index = unique_keys[token][pose.tobytes()]
                score = scored.get(token, [])
                if pos_index < len(score):
                    new_row = {
                        key: float(score[pos_index][key]) for key in ACTION_KEYS
                    }
                else:
                    new_row = {key: float(base_row[key]) for key in ACTION_KEYS}
                override_count += 1
                active_new.append(new_row)
                active_base.append(base_row)
            new_rows.append(new_row)
            base_active.append(base_row)
        full_metrics = paired_metrics(new_rows, base_active, ACTION_KEYS)
        active_metrics = (
            paired_metrics(active_new, active_base, ACTION_KEYS)
            if active_new
            else {}
        )
        result_summary[str(margin)] = {
            "override": override_count,
            "full_paired": full_metrics,
            "active_paired": active_metrics,
        }
        pdms = full_metrics["pdms"]
        log(
            f"margin={margin:.3f} override={override_count}/{len(nav_tokens)} "
            f"full pdms_new={pdms['new']:.5f} base={pdms['base']:.5f} "
            f"delta={pdms['delta']:+.5f} wins={pdms['wins']} losses={pdms['losses']}"
        )
        if active_metrics:
            apdms = active_metrics["pdms"]
            log(
                f"  active n={override_count} pdms delta={apdms['delta']:+.5f} "
                f"wins={apdms['wins']} losses={apdms['losses']} "
                f"comfort={active_metrics['comfort']['delta']:+.5f} "
                f"ttc={active_metrics['ttc']['delta']:+.5f} "
                f"nc={active_metrics['nc']['delta']:+.5f}"
            )
    np.savez(
        os.path.join(
            args.out, f"navtest_candidate_selection_k{args.k_patterns}.npz"
        ),
        tokens=np.asarray(nav_tokens),
        margins=np.asarray(margins, dtype=np.float32),
        chosen_slots=np.stack([choices[m] for m in margins], axis=0),
        cand_patterns=cand_patterns,
        slot_valid=slot_valid,
        base_pred=base_pred["pdms"],
    )
    return result_summary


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
    parser.add_argument(
        "--navtest_mode", choices=("reconstruct", "candidates"), default="reconstruct"
    )
    parser.add_argument(
        "--proposals_navtest", default="outputs/memflow/route_proposals_navtest.npz"
    )
    parser.add_argument("--margin_sweep", default="0.005,0.01,0.02")
    parser.add_argument("--gate_nc_drop", type=float, default=1.0)
    parser.add_argument("--gate_ttc_drop", type=float, default=1.0)
    parser.add_argument("--gate_comfort_drop", type=float, default=1.0)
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
        "proposals_navtest",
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
    centers_std = pattern_file["centers_std"]
    pattern_mean = np.asarray(pattern_file["pattern_mean"], dtype=np.float32)
    pattern_std = np.asarray(pattern_file["pattern_std"], dtype=np.float32)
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
    val_metrics_pred, val_support, val_base_means = predict_pattern_metrics_all(
        w_val,
        idx_val,
        candidate_patterns[train_rows],
        {key: values[train_rows] for key, values in outcomes.items()},
        baseline_col,
        int(args.k_patterns),
        device,
    )
    val_pred_slot = {}
    for key in ACTION_KEYS:
        arr = np.full(val_pdms.shape, np.nan, dtype=np.float32)
        arr[q_idx, s_idx] = val_metrics_pred[key][q_idx, val_cp[q_idx, s_idx]]
        val_pred_slot[key] = arr
    val_base_pred = {}
    for key in ACTION_KEYS:
        raw = val_metrics_pred[key][
            np.arange(len(val_rows)), np.maximum(val_base_pattern, 0)
        ]
        val_base_pred[key] = np.where(
            np.isfinite(raw), raw, val_base_means[key]
        )
    gate_configs = [
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 1.0),
        (0.005, 0.005, 1.0),
        (0.02, 0.02, 1.0),
        (0.0, 0.0, 0.005),
        (0.005, 0.0, 1.0),
        (0.0, 0.005, 1.0),
    ]
    gated_results = {}
    for margin in (0.005, 0.01, 0.02):
        for gate_nc, gate_ttc, gate_comfort in gate_configs:
            eligible = valid_slots.copy()
            if gate_nc < 0.999:
                eligible &= (
                    val_pred_slot["nc"] >= val_base_pred["nc"][:, None] - gate_nc
                )
            if gate_ttc < 0.999:
                eligible &= (
                    val_pred_slot["ttc"] >= val_base_pred["ttc"][:, None] - gate_ttc
                )
            if gate_comfort < 0.999:
                eligible &= (
                    val_pred_slot["comfort"]
                    >= val_base_pred["comfort"][:, None] - gate_comfort
                )
            score = np.where(
                eligible & np.isfinite(val_pred_slot["pdms"]),
                val_pred_slot["pdms"],
                -1e9,
            )
            best_slot = score.argmax(axis=1)
            best_score = score.max(axis=1)
            override = best_score > val_base_pred["pdms"] + margin
            choice = np.where(override, best_slot, baseline_col)
            chosen_pdms = val_pdms[np.arange(len(val_rows)), choice]
            finite = np.isfinite(chosen_pdms) & np.isfinite(val_base_pdms)
            delta = chosen_pdms[finite] - val_base_pdms[finite]
            components = {}
            for key in ("nc", "ttc", "comfort", "ep"):
                values = outcomes[key][val_rows]
                chosen = values[np.arange(len(val_rows)), choice]
                base_values = values[:, baseline_col]
                mask = np.isfinite(chosen) & np.isfinite(base_values)
                components[key] = float(
                    np.nanmean(chosen[mask] - base_values[mask])
                )
            entry = {
                "margin": margin,
                "gates": [gate_nc, gate_ttc, gate_comfort],
                "override": float(override.mean()),
                "delta": float(delta.mean()),
                "wins": float((delta > 1e-9).mean()),
                "losses": float((delta < -1e-9).mean()),
                "components": components,
                "base": float(val_base_pdms[finite].mean()),
                "selected": float(chosen_pdms[finite].mean()),
            }
            label = f"m{margin}_gate{gate_nc}_{gate_ttc}_{gate_comfort}"
            gated_results[label] = entry
            log(
                f"val gated margin={margin:.3f} gates=({gate_nc},{gate_ttc},{gate_comfort}) "
                f"delta={entry['delta']:+.5f} override={entry['override']:.2f} "
                f"wins={entry['wins']:.2f} losses={entry['losses']:.2f} "
                f"nc={components['nc']:+.5f} ttc={components['ttc']:+.5f} "
                f"comfort={components['comfort']:+.5f}"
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
        "selection_gated": gated_results,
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
        if args.navtest_mode == "candidates":
            pred_metrics, pred_support, base_means = predict_pattern_metrics_all(
                w_nav,
                idx_nav,
                candidate_patterns[bank_rows],
                {key: values[bank_rows] for key, values in outcomes.items()},
                baseline_col,
                int(args.k_patterns),
                device,
            )
            nav_result = eval_navtest_candidates(
                args,
                nav_tokens,
                pred_metrics,
                pred_support,
                base_means,
                centers_std,
                pattern_mean,
                pattern_std,
                slot_labels,
                baseline_col,
                nav_records,
                device,
            )
            summary["navtest"] = {
                "mode": "candidates",
                "tokens": len(nav_tokens),
                "margins": nav_result,
            }
            gate_tag = (
                f"g{args.gate_nc_drop}_{args.gate_ttc_drop}_{args.gate_comfort_drop}"
            )
            save_json(
                os.path.join(
                    args.out,
                    f"summary_k{args.k_patterns}_m{args.margin_sweep.replace(',', '_')}_{gate_tag}.json",
                ),
                summary,
                config=vars(args),
            )
            log(f"saved summary to {args.out}")
            return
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
