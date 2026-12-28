"""Discrete prototype action memory without mean aggregation.

The memory stores real trajectory exemplars (prototype medoids) and their
residuals relative to a history-conditioned kinematic anchor.  Queries select a
single prototype by MAP over context and history-sequence similarity instead of
averaging multiple future trajectories.
"""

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
from memwam.memflow.build_structured_history_prior import (
    FUTURE_STEPS,
    history_anchor,
    kmeans_torch,
    metrics_physical,
)
from memwam.memflow.data import load_packed_records


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def normalize_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True), 1e-8
    )


def knn_map_select(
    query_context: np.ndarray,
    bank_context: np.ndarray,
    query_history: np.ndarray,
    bank_history: np.ndarray,
    alpha: float,
    device: torch.device,
    k_conf: int = 64,
    chunk: int = 1024,
):
    """Return MAP index, posterior confidence, and top-k indices/scores."""
    qc = torch.from_numpy(normalize_rows(query_context.astype(np.float32))).to(device)
    bc = torch.from_numpy(normalize_rows(bank_context.astype(np.float32))).to(device)
    qh = torch.from_numpy(normalize_rows(query_history.astype(np.float32))).to(device)
    bh = torch.from_numpy(normalize_rows(bank_history.astype(np.float32))).to(device)
    top_indices = []
    top_scores = []
    for offset in range(0, len(qc), chunk):
        end = min(offset + chunk, len(qc))
        sim = qc[offset:end] @ bc.T
        if alpha > 0.0:
            sim = sim + float(alpha) * (qh[offset:end] @ bh.T)
        values, indices = sim.topk(min(int(k_conf), sim.shape[1]), dim=1)
        top_indices.append(indices.cpu().numpy())
        top_scores.append(values.cpu().numpy())
    top_indices = np.concatenate(top_indices, axis=0)
    top_scores = np.concatenate(top_scores, axis=0)
    # Confidence from softmax over top-k similarities and top1-top2 margin.
    temperature = 0.1
    centred = top_scores - top_scores.max(axis=1, keepdims=True)
    probs = np.exp(centred / temperature)
    probs /= probs.sum(axis=1, keepdims=True)
    confidence = probs[:, 0]
    if top_scores.shape[1] > 1:
        margin = top_scores[:, 0] - top_scores[:, 1]
    else:
        margin = np.zeros_like(confidence)
    return top_indices[:, 0], confidence, margin, top_indices, top_scores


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
    parser.add_argument("--out", default="outputs/memflow/discrete_action_memory")
    parser.add_argument("--k_patterns", type=int, default=64)
    parser.add_argument("--k_neighbors", type=int, default=64)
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
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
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
    anchor_physical = history_anchor(history, accel_decay=0.8, yaw_decay=0.8)
    anchor_norm = normalize_action_poses(anchor_physical).astype(np.float32)
    residual_norm = (target_norm - anchor_norm).astype(np.float32)
    residual_features = residual_norm.reshape(len(target_norm), -1)
    res_mean = residual_features[train_rows].mean(axis=0)
    res_std = np.maximum(residual_features[train_rows].std(axis=0), 1e-4)
    scaled = (residual_features - res_mean) / res_std
    # Build trajectory prototype clusters and take real medoid exemplars.
    centers_std, train_assign = kmeans_torch(
        scaled[train_rows], int(args.k_patterns), int(args.seed), device, iters=80
    )
    assignment = np.full((len(tokens),), -1, dtype=np.int64)
    assignment[train_rows] = train_assign
    medoid_rows = []
    for pattern in range(int(args.k_patterns)):
        members = train_rows[assignment[train_rows] == pattern]
        if len(members) == 0:
            medoid_rows.append(int(train_rows[0]))
            continue
        diffs = scaled[members] - centers_std[pattern][None, :]
        distances = np.linalg.norm(diffs, axis=1)
        medoid_rows.append(int(members[int(np.argmin(distances))]))
    medoid_rows = np.asarray(medoid_rows, dtype=np.int64)
    prototype_residual = residual_norm[medoid_rows]
    prototype_anchor = anchor_norm[medoid_rows]
    prototype_context = context_emb[medoid_rows]
    # History descriptors standardized with train statistics.
    hist_mean = history[train_rows].mean(axis=0)
    hist_std = np.maximum(history[train_rows].std(axis=0), 1e-4)
    history_desc = ((history - hist_mean) / hist_std).astype(np.float32)
    prototype_history = history_desc[medoid_rows]
    np.savez(
        os.path.join(args.out, f"prototype_memory_k{args.k_patterns}.npz"),
        tokens=np.asarray([tokens[row] for row in medoid_rows]),
        prototype_rows=medoid_rows,
        prototype_residual_norm=prototype_residual.astype(np.float32),
        prototype_anchor_norm=prototype_anchor.astype(np.float32),
        prototype_context=prototype_context.astype(np.float32),
        prototype_history=prototype_history.astype(np.float32),
        prototype_prior_norm=(
            prototype_anchor + prototype_residual
        ).astype(np.float32),
        prototype_prior_physical=denormalize_action_poses(
            prototype_residual + prototype_anchor
        ).astype(np.float32),
    )
    # Evaluate discrete MAP prototype prior on val for alpha sweep.
    val_target = target_norm[val_rows]
    alpha_results = {}
    best_alpha = 0.0
    best_ade = float("inf")
    best_proto_idx = None
    for alpha in (0.0, 0.25, 0.5, 1.0, 2.0):
        proto_idx, confidence, margin, _, _ = knn_map_select(
            context_emb[val_rows],
            prototype_context,
            history_desc[val_rows],
            prototype_history,
            alpha,
            device,
            k_conf=int(args.k_patterns),
        )
        prior = anchor_norm[val_rows] + prototype_residual[proto_idx]
        metrics = metrics_physical(prior, val_target)
        alpha_results[str(alpha)] = {
            "metrics": metrics,
            "confidence_mean": float(confidence.mean()),
            "margin_mean": float(margin.mean()),
        }
        log(
            f"val alpha={alpha:.2f} MAP prototype ADE={metrics['ade']:.4f} "
            f"FDE={metrics['fde']:.4f} conf={confidence.mean():.3f}"
        )
        if metrics["ade"] < best_ade:
            best_ade = metrics["ade"]
            best_alpha = alpha
            best_proto_idx = proto_idx
    # Nearest actual training exemplar MAP baseline (no prototype clustering).
    for alpha in (0.0, 1.0):
        near_idx, confidence, margin, _, _ = knn_map_select(
            context_emb[val_rows],
            context_emb[train_rows],
            history_desc[val_rows],
            history_desc[train_rows],
            alpha,
            device,
            k_conf=int(args.k_neighbors),
        )
        prior = anchor_norm[val_rows] + residual_norm[train_rows][near_idx]
        metrics = metrics_physical(prior, val_target)
        alpha_results[f"exemplar_{alpha}"] = {
            "metrics": metrics,
            "confidence_mean": float(confidence.mean()),
        }
        log(
            f"val alpha={alpha:.2f} MAP exemplar ADE={metrics['ade']:.4f} "
            f"FDE={metrics['fde']:.4f}"
        )
    # Trainval leave-log-out top-1 prototype priors.
    unique_logs = sorted(set(logs))
    log_fold = {name: index % int(args.folds) for index, name in enumerate(unique_logs)}
    folds = np.asarray([log_fold[name] for name in logs])
    trainval_prior = np.zeros_like(target_norm)
    trainval_conf = np.zeros((len(tokens),), dtype=np.float32)
    trainval_proto = np.zeros((len(tokens),), dtype=np.int16)
    for fold in range(int(args.folds)):
        query_rows = np.flatnonzero(folds == fold)
        bank_rows = np.flatnonzero(folds != fold)
        # Prototypes restricted to bank rows for leak-free training priors.
        bank_centers, bank_assign = kmeans_torch(
            scaled[bank_rows], int(args.k_patterns), int(args.seed), device, iters=50
        )
        bank_medoids = []
        for pattern in range(int(args.k_patterns)):
            members = bank_rows[bank_assign == pattern]
            if len(members) == 0:
                bank_medoids.append(int(bank_rows[0]))
                continue
            distances = np.linalg.norm(
                scaled[members] - bank_centers[pattern][None, :], axis=1
            )
            bank_medoids.append(int(members[int(np.argmin(distances))]))
        bank_medoids = np.asarray(bank_medoids, dtype=np.int64)
        bank_res = residual_norm[bank_medoids]
        bank_ctx = context_emb[bank_medoids]
        bank_hist = history_desc[bank_medoids]
        proto_idx, conf, _, _, _ = knn_map_select(
            context_emb[query_rows],
            bank_ctx,
            history_desc[query_rows],
            bank_hist,
            best_alpha,
            device,
            k_conf=int(args.k_patterns),
        )
        trainval_prior[query_rows] = anchor_norm[query_rows] + bank_res[proto_idx]
        trainval_conf[query_rows] = conf
        trainval_proto[query_rows] = proto_idx.astype(np.int16)
        log(f"trainval fold={fold + 1}/{int(args.folds)} queries={len(query_rows)}")
    np.savez(
        os.path.join(args.out, "trainval_discrete_priors.npz"),
        tokens=np.asarray(tokens),
        prior_norm=trainval_prior.astype(np.float32),
        prior_weights=np.clip(
            0.2 + 0.8 * trainval_conf[:, None], 0.1, 1.0
        ).astype(np.float32),
        confidence=trainval_conf,
        prototype_index=trainval_proto,
        anchor_norm=anchor_norm.astype(np.float32),
    )
    # Navtest MAP prototype prior.
    nav_ctx = np.load(args.navtest_context, allow_pickle=True)
    nav_tokens = [str(t) for t in nav_ctx["tokens"].tolist()]
    nav_context = np.asarray(nav_ctx["embeddings"], dtype=np.float32)
    nav_hist_payload = np.load(args.navtest_history, allow_pickle=True)
    nav_hist_tokens = [str(t) for t in nav_hist_payload["tokens"].tolist()]
    nav_hist_values = np.asarray(
        nav_hist_payload["history_features"], dtype=np.float32
    )
    nav_hist_map = {token: index for index, token in enumerate(nav_hist_tokens)}
    nav_history = np.zeros((len(nav_tokens), hist_values.shape[1]), dtype=np.float32)
    for row, token in enumerate(nav_tokens):
        src = nav_hist_map.get(token)
        if src is not None:
            nav_history[row] = nav_hist_values[src]
    nav_anchor_physical = history_anchor(
        nav_history, accel_decay=0.8, yaw_decay=0.8
    )
    nav_anchor_norm = normalize_action_poses(nav_anchor_physical).astype(np.float32)
    nav_history_desc = ((nav_history - hist_mean) / hist_std).astype(np.float32)
    prot_idx, conf, margin, top_indices, top_scores = knn_map_select(
        nav_context,
        prototype_context,
        nav_history_desc,
        prototype_history,
        best_alpha,
        device,
        k_conf=min(4, int(args.k_patterns)),
    )
    # Save top-4 discrete multimodal prototypes for model-side conditioning.
    top_modes = (
        nav_anchor_norm[:, None, :, :]
        + prototype_residual[top_indices[:, :4]]
    ).astype(np.float32)
    nav_prior = nav_anchor_norm + prototype_residual[prot_idx]
    np.savez(
        os.path.join(args.out, "navtest_discrete_priors.npz"),
        tokens=np.asarray(nav_tokens),
        prior_norm=nav_prior.astype(np.float32),
        prior_weights=np.clip(0.2 + 0.8 * conf[:, None], 0.1, 1.0).astype(
            np.float32
        ),
        confidence=conf.astype(np.float32),
        margin=margin.astype(np.float32),
        prototype_index=prot_idx.astype(np.int16),
        top_modes_norm=top_modes,
        top_scores=top_scores.astype(np.float32),
        anchor_norm=nav_anchor_norm.astype(np.float32),
    )
    metadata = {
        "k_patterns": int(args.k_patterns),
        "best_alpha": float(best_alpha),
        "val_alpha_sweep": alpha_results,
        "n_trainval": len(tokens),
        "n_navtest": len(nav_tokens),
        "navtest_confidence_mean": float(conf.mean()),
        "navtest_top_indices": top_indices[:, :4].tolist()[:5],
    }
    save_json(os.path.join(args.out, "summary.json"), metadata, config=vars(args))
    log("done")


if __name__ == "__main__":
    main()
