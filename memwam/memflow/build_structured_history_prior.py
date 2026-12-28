"""Structured dynamic memory prior conditioned on ego history sequences."""

from __future__ import annotations

import argparse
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

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import (
    denormalize_action_poses,
    normalize_action_poses,
)
from memwam.memflow.data import load_packed_records

HISTORY_STEPS = 4
DT = 0.5
FUTURE_STEPS = 8


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def history_anchor(
    history_features: np.ndarray,
    *,
    accel_decay: float = 0.8,
    yaw_decay: float = 0.8,
    accel_clip: float = 3.0,
    yaw_rate_clip: float = 0.6,
) -> np.ndarray:
    """Integrate a kinematic future anchor from the ego history sequence."""
    n = history_features.shape[0]
    anchors = np.zeros((n, FUTURE_STEPS, 3), dtype=np.float32)
    for row in range(n):
        features = history_features[row]
        speed_terms = []
        accel_terms = []
        yaw_rates = []
        for step in range(1, HISTORY_STEPS + 1):
            base = (step - 1) * 8
            segment = features[base : base + 8]
            if float(segment[7]) < 0.5:
                continue
            speed_terms.append(float(segment[3]) * 15.0)
            accel_terms.append(float(segment[5]) * 0.5)
            yaw_rates.append(-float(segment[2]))
        if not speed_terms:
            continue
        recent = speed_terms[: min(2, len(speed_terms))]
        speed = float(np.mean(recent))
        accel = float(np.mean(accel_terms[: min(2, len(accel_terms))]))
        accel = float(np.clip(accel, -accel_clip, accel_clip))
        yaw_rate = float(np.mean(yaw_rates[: min(2, len(yaw_rates))]))
        yaw_rate = float(np.clip(yaw_rate, -yaw_rate_clip, yaw_rate_clip))
        x = 0.0
        y = 0.0
        heading = 0.0
        velocity = max(speed, 0.0)
        for index in range(FUTURE_STEPS):
            t = float(index + 1) * DT
            step_yaw_rate = yaw_rate * (yaw_decay ** (index + 1))
            step_accel = accel * (accel_decay ** (index + 1))
            next_heading = heading + step_yaw_rate * DT
            next_velocity = float(np.clip(velocity + step_accel * DT, 0.0, 35.0))
            mid_heading = 0.5 * (heading + next_heading)
            mid_velocity = 0.5 * (velocity + next_velocity)
            x += mid_velocity * float(np.cos(mid_heading)) * DT
            y += mid_velocity * float(np.sin(mid_heading)) * DT
            heading = next_heading
            velocity = next_velocity
            anchors[row, index, 0] = np.clip(x, -1.57, 65.17)
            anchors[row, index, 1] = np.clip(y, -19.68, 22.32)
            anchors[row, index, 2] = wrap_angle(heading)
    return anchors


def kmeans_torch(values: np.ndarray, k: int, seed: int, device: torch.device, iters: int = 60):
    tensor = torch.from_numpy(values.astype(np.float32)).to(device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    centers = tensor[
        torch.randperm(tensor.shape[0], generator=generator, device=device)[: int(k)]
    ].clone()
    for _ in range(int(iters)):
        dist = torch.cdist(tensor, centers)
        assign = dist.argmin(dim=1)
        counts = torch.bincount(assign, minlength=int(k)).float()
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assign, tensor)
        centers = sums / counts.clamp_min(1.0).unsqueeze(1)
    assign = torch.cdist(tensor, centers).argmin(dim=1)
    return centers.cpu().numpy(), assign.cpu().numpy()


def normalize_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def retrieve_combined(
    query_context: np.ndarray,
    bank_context: np.ndarray,
    query_history: np.ndarray,
    bank_history: np.ndarray,
    alpha: float,
    k: int,
    tau: float,
    device: torch.device,
    chunk: int = 1024,
):
    qc = torch.from_numpy(normalize_rows(query_context.astype(np.float32))).to(device)
    bc = torch.from_numpy(normalize_rows(bank_context.astype(np.float32))).to(device)
    qh = torch.from_numpy(normalize_rows(query_history.astype(np.float32))).to(device)
    bh = torch.from_numpy(normalize_rows(bank_history.astype(np.float32))).to(device)
    indices = []
    weights = []
    for offset in range(0, len(qc), chunk):
        end = min(offset + chunk, len(qc))
        sim = qc[offset:end] @ bc.T
        if alpha > 0.0:
            sim = sim + float(alpha) * (qh[offset:end] @ bh.T)
        values, idx = sim.topk(min(k, sim.shape[1]), dim=1)
        weight = torch.softmax(values / max(float(tau), 1e-4), dim=1)
        indices.append(idx.cpu().numpy())
        weights.append(weight.cpu().numpy())
    return np.concatenate(indices, axis=0), np.concatenate(weights, axis=0)


def metrics_physical(pred_norm: np.ndarray, target_norm: np.ndarray):
    pred = denormalize_action_poses(pred_norm)
    target = denormalize_action_poses(target_norm)
    xy_err = np.linalg.norm(pred[..., :2] - target[..., :2], axis=-1)
    heading_err = np.abs(wrap_angle(pred[..., 2] - target[..., 2]))
    return {
        "ade": float(xy_err.mean()),
        "fde": float(xy_err[:, -1].mean()),
        "heading_mae": float(heading_err.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--packed_cache", default="/tmp/memflow_packed")
    parser.add_argument(
        "--context_embeddings",
        default="outputs/memflow/pattern_memory_mvp/context_emb_trainval.npy",
    )
    parser.add_argument(
        "--history_features",
        default="outputs/memflow/history_tokens_trainval.npz",
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--navtest_context", default="outputs/memflow/pattern_memory_mvp/context_navtest.npz"
    )
    parser.add_argument(
        "--navtest_history",
        default="outputs/memflow/history_tokens_navtest.npz",
    )
    parser.add_argument("--out", default="outputs/memflow/structured_history_prior")
    parser.add_argument("--k_patterns", type=int, default=32)
    parser.add_argument("--k_neighbors", type=int, default=128)
    parser.add_argument("--tau_value", type=float, default=0.1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "packed_cache",
        "context_embeddings",
        "history_features",
        "val_mask",
        "navtest_context",
        "navtest_history",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, resolve(value))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(
        args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    records = load_packed_records(args.packed_cache)
    tokens = [str(r["token"]) for r in records]
    logs = [str(r["log"]) for r in records]
    target_norm = np.asarray(
        np.load(os.path.join(args.packed_cache, "action_target.npy"), mmap_mode="r"),
        dtype=np.float32,
    )
    context_emb = np.load(args.context_embeddings).astype(np.float32)
    val_mask = np.load(args.val_mask).astype(bool)
    train_rows = np.flatnonzero(~val_mask)
    val_rows = np.flatnonzero(val_mask)
    hist_payload = np.load(args.history_features, allow_pickle=True)
    hist_tokens = [str(t) for t in hist_payload["tokens"].tolist()]
    hist_values = np.asarray(hist_payload["history_features"], dtype=np.float32)
    hist_map = {token: index for index, token in enumerate(hist_tokens)}
    hist_rows = np.asarray([hist_map[token] for token in tokens])
    history = hist_values[hist_rows]
    val_target = target_norm[val_rows]
    anchor_sweep = {}
    best_anchor = None
    best_anchor_ade = float("inf")
    for accel_decay, yaw_decay in (
        (0.0, 0.0),
        (0.5, 0.5),
        (0.8, 0.8),
        (1.0, 1.0),
        (0.8, 0.5),
        (0.5, 0.8),
        (0.0, 0.8),
        (0.8, 0.0),
    ):
        candidate = history_anchor(
            history, accel_decay=accel_decay, yaw_decay=yaw_decay
        )
        candidate_norm = normalize_action_poses(candidate).astype(np.float32)
        metrics = metrics_physical(candidate_norm[val_rows], val_target)
        anchor_sweep[f"{accel_decay}_{yaw_decay}"] = metrics
        log(
            f"anchor sweep decay=({accel_decay},{yaw_decay}) "
            f"ADE={metrics['ade']:.4f} FDE={metrics['fde']:.4f}"
        )
        if metrics["ade"] < best_anchor_ade:
            best_anchor_ade = metrics["ade"]
            best_anchor = (accel_decay, yaw_decay, candidate_norm)
    best_accel_decay, best_yaw_decay, anchors_norm = best_anchor
    log(
        f"best anchor decay=({best_accel_decay},{best_yaw_decay}) "
        f"ADE={best_anchor_ade:.4f}"
    )
    residual_norm = (target_norm - anchors_norm).astype(np.float32)
    # Pattern codebook over residual shapes.
    residual_features = residual_norm.reshape(len(target_norm), -1)
    r_mean = residual_features[train_rows].mean(axis=0)
    r_std = np.maximum(residual_features[train_rows].std(axis=0), 1e-4)
    r_std_feat = (residual_features - r_mean) / r_std
    centers_std, _ = kmeans_torch(
        r_std_feat[train_rows], int(args.k_patterns), int(args.seed), device
    )
    centers_feat = centers_std * r_std[None, :] + r_mean[None, :]
    centers_norm = centers_feat.reshape(len(centers_std), FUTURE_STEPS, 3).astype(np.float32)
    # History dynamics descriptor: standardized history features.
    h_mean = history[train_rows].mean(axis=0)
    h_std = np.maximum(history[train_rows].std(axis=0), 1e-4)
    history_desc = ((history - h_mean) / h_std).astype(np.float32)
    # Assign all residuals to nearest residual centers once.
    all_factor = (residual_features - r_mean) / r_std
    flat = torch.from_numpy(all_factor.astype(np.float32)).to(device)
    center_t = torch.from_numpy(centers_std.astype(np.float32)).to(device)
    bank_patterns = np.zeros((len(target_norm),), dtype=np.int64)
    for off in range(0, len(flat), 4096):
        enc = min(off + 4096, len(flat))
        bank_patterns[off:enc] = torch.cdist(flat[off:enc], center_t).argmin(dim=1).cpu().numpy()
    # Leave-one-log-out folds for trainval priors.
    unique_logs = sorted(set(logs))
    log_fold = {name: index % int(args.folds) for index, name in enumerate(unique_logs)}
    folds = np.asarray([log_fold[name] for name in logs])

    def run_queries(query_rows, bank_rows, alpha):
        idx, w = retrieve_combined(
            context_emb[query_rows],
            context_emb[bank_rows],
            history_desc[query_rows],
            history_desc[bank_rows],
            float(alpha),
            int(args.k_neighbors),
            float(args.tau_value),
            device,
        )
        q_anchor = anchors_norm[query_rows]
        resid_mean = np.zeros_like(q_anchor)
        neigh_mean = np.zeros_like(q_anchor)
        for offset in range(0, len(query_rows), 1024):
            end = min(offset + 1024, len(query_rows))
            ww = w[offset:end].astype(np.float32)
            res = residual_norm[bank_rows][idx[offset:end]]
            tgt = target_norm[bank_rows][idx[offset:end]]
            resid_mean[offset:end] = np.einsum("qj,qjht->qht", ww, res)
            neigh_mean[offset:end] = np.einsum("qj,qjht->qht", ww, tgt)
        residual_prior = q_anchor + resid_mean
        pat_probs = np.zeros((len(query_rows), len(centers_std)), dtype=np.float32)
        for offset in range(0, len(query_rows), 1024):
            end = min(offset + 1024, len(query_rows))
            ww = w[offset:end].astype(np.float32)
            pats = bank_patterns[bank_rows][idx[offset:end]]
            for row in range(end - offset):
                np.add.at(pat_probs[offset + row], pats[row], ww[row])
            pat_probs[offset:end] /= np.maximum(
                pat_probs[offset:end].sum(axis=1, keepdims=True), 1e-8
            )
        pattern_resid = np.einsum("qk,kht->qht", pat_probs, centers_norm)
        pattern_prior = q_anchor + pattern_resid
        return residual_prior, neigh_mean, pattern_prior, pat_probs, idx, w

    # Alpha sweep on val.
    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    alpha_results = {}
    best_alpha = 0.0
    best_ade = float("inf")
    best_kind = "residual"
    for alpha in alphas:
        rp, neigh_pred, pp, _, _, _ = run_queries(val_rows, train_rows, alpha)
        res_m = metrics_physical(rp, val_target)
        alt_m = metrics_physical(pp, val_target)
        neigh_m = metrics_physical(neigh_pred, val_target)
        alpha_results[str(alpha)] = {
            "residual": res_m,
            "pattern": alt_m,
            "neighbor_mean": neigh_m,
        }
        log(
            f"val alpha={alpha:.2f} residual ADE={res_m['ade']:.4f} "
            f"FDE={res_m['fde']:.4f} pattern ADE={alt_m['ade']:.4f} "
            f"FDE={alt_m['fde']:.4f} neighbor ADE={neigh_m['ade']:.4f}"
        )
        for kind, metric in (("residual", res_m), ("pattern", alt_m)):
            if metric["ade"] < best_ade:
                best_ade = metric["ade"]
                best_alpha = alpha
                best_kind = kind
    log(f"best_alpha={best_alpha} best_kind={best_kind} best_ade={best_ade:.4f}")
    # Build trainval LOO priors at best alpha.
    trainval_residual = np.zeros_like(target_norm)
    trainval_pattern = np.zeros_like(target_norm)
    trainval_weights = np.zeros((len(tokens), FUTURE_STEPS), dtype=np.float32)
    for fold in range(int(args.folds)):
        query_rows = np.flatnonzero(folds == fold)
        bank_rows = np.flatnonzero(folds != fold)
        rp, _, pp, pat_probs, _, _ = run_queries(query_rows, bank_rows, best_alpha)
        trainval_residual[query_rows] = rp
        trainval_pattern[query_rows] = pp
        confidence = pat_probs.max(axis=1)
        trainval_weights[query_rows] = np.clip(0.2 + 0.8 * confidence[:, None], 0.1, 1.0)
        log(f"trainval fold={fold + 1}/{int(args.folds)} queries={len(query_rows)}")
    trainval_chosen = (
        trainval_residual if best_kind == "residual" else trainval_pattern
    )
    trainval_other = (
        trainval_pattern if best_kind == "residual" else trainval_residual
    )
    np.savez(
        os.path.join(args.out, "trainval_structured_priors.npz"),
        tokens=np.asarray(tokens),
        prior_norm=trainval_chosen.astype(np.float32),
        alt_prior_norm=trainval_other.astype(np.float32),
        prior_weights=trainval_weights.astype(np.float32),
        anchor_norm=anchors_norm.astype(np.float32),
        prior_kind=np.asarray(best_kind),
    )
    # Navtest priors.
    nav_ctx = np.load(args.navtest_context, allow_pickle=True)
    nav_tokens = [str(t) for t in nav_ctx["tokens"].tolist()]
    nav_context = np.asarray(nav_ctx["embeddings"], dtype=np.float32)
    nav_hist_payload = np.load(args.navtest_history, allow_pickle=True)
    nav_hist_tokens = [str(t) for t in nav_hist_payload["tokens"].tolist()]
    nav_hist_values = np.asarray(nav_hist_payload["history_features"], dtype=np.float32)
    nav_hist_map = {token: index for index, token in enumerate(nav_hist_tokens)}
    nav_hist_rows = [nav_hist_map.get(token) for token in nav_tokens]
    nav_history = np.zeros((len(nav_tokens), hist_values.shape[1]), dtype=np.float32)
    for row, src in enumerate(nav_hist_rows):
        if src is not None:
            nav_history[row] = nav_hist_values[src]
    nav_anchor_physical = history_anchor(
        nav_history,
        accel_decay=best_accel_decay,
        yaw_decay=best_yaw_decay,
    )
    nav_anchor_norm = normalize_action_poses(nav_anchor_physical).astype(np.float32)
    nav_history_desc = ((nav_history - h_mean) / h_std).astype(np.float32)
    idx, w = retrieve_combined(
        nav_context,
        context_emb,
        nav_history_desc,
        history_desc,
        best_alpha,
        int(args.k_neighbors),
        float(args.tau_value),
        device,
    )
    nav_resid_mean = np.zeros_like(nav_anchor_norm)
    for offset in range(0, len(nav_tokens), 1024):
        end = min(offset + 1024, len(nav_tokens))
        ww = w[offset:end].astype(np.float32)
        res = residual_norm[idx[offset:end]]
        nav_resid_mean[offset:end] = np.einsum("qj,qjht->qht", ww, res)
    nav_residual_prior = (nav_anchor_norm + nav_resid_mean).astype(np.float32)
    pat_probs = np.zeros((len(nav_tokens), len(centers_std)), dtype=np.float32)
    for offset in range(0, len(nav_tokens), 1024):
        end = min(offset + 1024, len(nav_tokens))
        ww = w[offset:end].astype(np.float32)
        pats = bank_patterns[idx[offset:end]]
        for row in range(end - offset):
            np.add.at(pat_probs[offset + row], pats[row], ww[row])
    pat_probs /= np.maximum(pat_probs.sum(axis=1, keepdims=True), 1e-8)
    nav_pattern_prior = nav_anchor_norm + np.einsum(
        "qk,kht->qht", pat_probs, centers_norm
    )
    nav_weights = np.clip(0.2 + 0.8 * pat_probs.max(axis=1)[:, None], 0.1, 1.0)
    nav_chosen = (
        nav_residual_prior if best_kind == "residual" else nav_pattern_prior
    )
    nav_other = (
        nav_pattern_prior if best_kind == "residual" else nav_residual_prior
    )
    np.savez(
        os.path.join(args.out, "navtest_structured_priors.npz"),
        tokens=np.asarray(nav_tokens),
        prior_norm=nav_chosen.astype(np.float32),
        alt_prior_norm=nav_other.astype(np.float32),
        prior_weights=nav_weights.astype(np.float32),
        anchor_norm=nav_anchor_norm,
        pattern_probs=pat_probs.astype(np.float16),
        prior_kind=np.asarray(best_kind),
    )
    metadata = {
        "k_patterns": int(args.k_patterns),
        "k_neighbors": int(args.k_neighbors),
        "tau": float(args.tau_value),
        "best_alpha": float(best_alpha),
        "best_kind": str(best_kind),
        "best_accel_decay": float(best_accel_decay),
        "best_yaw_decay": float(best_yaw_decay),
        "val_anchor_sweep": anchor_sweep,
        "val_alpha_sweep": alpha_results,
        "n_trainval": len(tokens),
        "n_navtest": len(nav_tokens),
    }
    save_json(os.path.join(args.out, "summary.json"), metadata, config=vars(args))
    log("done")


if __name__ == "__main__":
    main()
