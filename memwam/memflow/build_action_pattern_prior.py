"""Build GT-only action-pattern memory and context-conditioned pattern priors."""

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


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def pose_features(physical: np.ndarray) -> np.ndarray:
    """Physical [N,8,3] -> standardized-ready [N,24]."""
    xy = physical[..., :2].reshape(*physical.shape[:-2], 16)
    return np.concatenate([xy, physical[..., 2]], axis=-1).astype(np.float32)


def kmeans_torch(
    values: np.ndarray,
    k: int,
    seed: int,
    device: torch.device,
    iters: int = 80,
):
    tensor = torch.from_numpy(values.astype(np.float32)).to(device)
    n = tensor.shape[0]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    centers = tensor[
        torch.randperm(n, generator=generator, device=device)[: int(k)]
    ].clone()
    for _ in range(int(iters)):
        dist = torch.cdist(tensor, centers)
        assign = dist.argmin(dim=1)
        counts = torch.bincount(assign, minlength=int(k)).float()
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assign, tensor)
        centers = sums / counts.clamp_min(1.0).unsqueeze(1)
        empty = counts == 0
        if bool(empty.any()):
            rows = torch.randint(
                0,
                n,
                size=(int(empty.sum()),),
                generator=generator,
                device=device,
            )
            centers[empty] = tensor[rows]
    assign = torch.cdist(tensor, centers).argmin(dim=1)
    return centers.cpu().numpy(), assign.cpu().numpy()


def assign_nearest(
    values: np.ndarray, centers: np.ndarray, device: torch.device, chunk: int = 4096
) -> np.ndarray:
    center_t = torch.from_numpy(centers.astype(np.float32)).to(device)
    output = np.zeros((len(values),), dtype=np.int64)
    for offset in range(0, len(values), chunk):
        end = min(offset + chunk, len(values))
        batch = torch.from_numpy(values[offset:end].astype(np.float32)).to(device)
        output[offset:end] = torch.cdist(batch, center_t).argmin(dim=1).cpu().numpy()
    return output


def retrieve(queries: np.ndarray, bank: np.ndarray, k: int, tau: float, device, chunk=1024):
    qn = torch.from_numpy(queries.astype(np.float32)).to(device)
    bn = torch.from_numpy(bank.astype(np.float32)).to(device)
    qn = qn / qn.norm(dim=1, keepdim=True).clamp_min(1e-8)
    bn = bn / bn.norm(dim=1, keepdim=True).clamp_min(1e-8)
    indices = []
    weights = []
    for offset in range(0, len(qn), chunk):
        end = min(offset + chunk, len(qn))
        sim = qn[offset:end] @ bn.T
        values, idx = sim.topk(min(k, sim.shape[1]), dim=1)
        weight = torch.softmax(values / max(float(tau), 1e-4), dim=1)
        indices.append(idx.cpu().numpy())
        weights.append(weight.cpu().numpy())
    return np.concatenate(indices, axis=0), np.concatenate(weights, axis=0)


def posterior_prior(
    idx: np.ndarray,
    weights: np.ndarray,
    bank_pattern: np.ndarray,
    bank_centers_norm: np.ndarray,
    bank_target_norm: np.ndarray,
    k_patterns: int,
):
    """Return pattern posterior prior and neighbor posterior prior."""
    q_count, k = idx.shape
    pattern_probs = np.zeros((q_count, k_patterns), dtype=np.float32)
    prior_norm = np.zeros((q_count, 8, 3), dtype=np.float32)
    neighbor_norm = np.zeros((q_count, 8, 3), dtype=np.float32)
    for offset in range(0, q_count, 1024):
        end = min(offset + 1024, q_count)
        w = weights[offset:end].astype(np.float32)
        pats = bank_pattern[idx[offset:end]].astype(np.int64)
        targets = bank_target_norm[idx[offset:end]]
        pp = np.zeros((end - offset, k_patterns), dtype=np.float32)
        for row in range(end - offset):
            np.add.at(pp[row], pats[row], w[row])
        pp /= np.maximum(pp.sum(axis=1, keepdims=True), 1e-8)
        pattern_probs[offset:end] = pp
        prior_norm[offset:end] = np.einsum(
            "qk,kht->qht", pp, bank_centers_norm
        )
        neighbor_norm[offset:end] = np.einsum(
            "qj,qjht->qht", w, targets
        )
    top1 = pattern_probs.max(axis=1)
    entropy = -(pattern_probs * np.log(np.clip(pattern_probs, 1e-8, 1.0))).sum(axis=1)
    confidence = top1 / max(float(np.log(k_patterns)), 1e-6)
    return pattern_probs, prior_norm, neighbor_norm, top1, entropy, confidence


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
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--navtest_context", default="outputs/memflow/pattern_memory_mvp/context_navtest.npz"
    )
    parser.add_argument("--out", default="outputs/memflow/action_pattern_prior")
    parser.add_argument("--k_patterns", type=int, default=64)
    parser.add_argument("--k_neighbors", type=int, default=128)
    parser.add_argument("--tau", type=float, default=0.1)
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
        "val_mask",
        "navtest_context",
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
    if target_norm.shape[0] != len(tokens):
        raise ValueError("action_target rows do not match packed records")
    heuristic_prior_norm = np.asarray(
        np.load(os.path.join(args.packed_cache, "action_prior.npy"), mmap_mode="r"),
        dtype=np.float32,
    )
    target_physical = denormalize_action_poses(target_norm)
    features = pose_features(target_physical)
    embeddings = np.load(args.context_embeddings).astype(np.float32)
    if embeddings.shape[0] != len(tokens):
        raise ValueError("context embeddings do not match packed records")
    val_mask = np.load(args.val_mask).astype(bool)
    train_rows = np.flatnonzero(~val_mask)
    val_rows = np.flatnonzero(val_mask)
    mean = features[train_rows].mean(axis=0)
    std = np.maximum(features[train_rows].std(axis=0), 1e-4)
    standardized = (features - mean) / std
    centers_std, train_assign = kmeans_torch(
        standardized[train_rows],
        int(args.k_patterns),
        int(args.seed),
        device,
    )
    centered = (centers_std - 0.0) * std[None, :] + mean[None, :]
    centers_xy = centered[:, :16].reshape(-1, 8, 2)
    centers_raw = np.concatenate([centers_xy, centered[:, 16:24, None]], axis=-1)
    centers_norm = normalize_action_poses(centers_raw).astype(np.float32)
    all_assign = assign_nearest(standardized, centers_std, device)
    counts = np.bincount(all_assign, minlength=int(args.k_patterns))
    log(
        f"kmeans k={args.k_patterns} train={len(train_rows)} val={len(val_rows)} "
        f"counts_min={int(counts.min())} counts_max={int(counts.max())}"
    )
    np.savez(
        os.path.join(args.out, f"pattern_codebook_k{args.k_patterns}.npz"),
        tokens=np.asarray(tokens),
        centers_raw=centers_raw.astype(np.float32),
        centers_norm=centers_norm,
        feature_mean=mean.astype(np.float32),
        feature_std=std.astype(np.float32),
        gt_pattern=all_assign.astype(np.int16),
    )
    # Val prior: query val rows against train rows only.
    idx_val, w_val = retrieve(
        embeddings[val_rows],
        embeddings[train_rows],
        int(args.k_neighbors),
        float(args.tau),
        device,
    )
    bank_pat_val = all_assign[train_rows]
    bank_center_val = centers_norm
    bank_target_val = target_norm[train_rows]
    pp_val, prior_val, neighbor_val, top1_val, ent_val, conf_val = posterior_prior(
        idx_val,
        w_val,
        bank_pat_val,
        bank_center_val,
        bank_target_val,
        int(args.k_patterns),
    )
    q_target_val = target_norm[val_rows]
    val_metrics = {
        "heuristic_prior": metrics_physical(
            heuristic_prior_norm[val_rows], q_target_val
        ),
        "pattern_prior": metrics_physical(prior_val, q_target_val),
        "neighbor_prior": metrics_physical(neighbor_val, q_target_val),
        "pattern_center_oracle": metrics_physical(
            centers_norm[all_assign[val_rows]].astype(np.float32), q_target_val
        ),
        "mean_confidence": float(conf_val.mean()),
        "mean_top1": float(top1_val.mean()),
    }
    log(
        "val ADE/FDE: "
        f"heuristic={val_metrics['heuristic_prior']['ade']:.4f}/"
        f"{val_metrics['heuristic_prior']['fde']:.4f} "
        f"pattern={val_metrics['pattern_prior']['ade']:.4f}/"
        f"{val_metrics['pattern_prior']['fde']:.4f} "
        f"neighbor={val_metrics['neighbor_prior']['ade']:.4f}/"
        f"{val_metrics['neighbor_prior']['fde']:.4f} "
        f"oracle_center={val_metrics['pattern_center_oracle']['ade']:.4f}/"
        f"{val_metrics['pattern_center_oracle']['fde']:.4f}"
    )
    # Trainval leave-log-out priors for joint initializer training.
    unique_logs = sorted(set(logs))
    log_fold = {log: index % int(args.folds) for index, log in enumerate(unique_logs)}
    trainval_prior = np.zeros_like(target_norm)
    trainval_neighbor = np.zeros_like(target_norm)
    trainval_weights = np.zeros((len(tokens), 8), dtype=np.float32)
    trainval_conf = np.zeros((len(tokens),), dtype=np.float32)
    trainval_top1 = np.zeros((len(tokens),), dtype=np.float32)
    for fold in range(int(args.folds)):
        query_rows = np.flatnonzero(
            np.asarray([log_fold[log] == fold for log in logs], dtype=bool)
        )
        bank_rows = np.flatnonzero(
            np.asarray([log_fold[log] != fold for log in logs], dtype=bool)
        )
        idx, w = retrieve(
            embeddings[query_rows],
            embeddings[bank_rows],
            int(args.k_neighbors),
            float(args.tau),
            device,
        )
        pp, prior_rows, neighbor_rows, top1_rows, _, conf_rows = posterior_prior(
            idx,
            w,
            all_assign[bank_rows],
            centers_norm,
            target_norm[bank_rows],
            int(args.k_patterns),
        )
        trainval_prior[query_rows] = prior_rows
        trainval_neighbor[query_rows] = neighbor_rows
        trainval_top1[query_rows] = top1_rows
        trainval_conf[query_rows] = conf_rows
        trainval_weights[query_rows] = np.clip(
            0.2 + 0.8 * conf_rows[:, None], 0.1, 1.0
        )
        log(f"trainval fold={fold + 1}/{int(args.folds)} queries={len(query_rows)}")
    np.savez(
        os.path.join(args.out, "trainval_priors.npz"),
        tokens=np.asarray(tokens),
        prior_norm=trainval_prior.astype(np.float32),
        neighbor_norm=trainval_neighbor.astype(np.float32),
        prior_weights=trainval_weights.astype(np.float32),
        confidence=trainval_conf.astype(np.float32),
        top1_prob=trainval_top1.astype(np.float32),
    )
    # Navtest prior against the full trainval memory bank.
    nav = np.load(args.navtest_context, allow_pickle=True)
    nav_tokens = [str(t) for t in nav["tokens"].tolist()]
    nav_emb = np.asarray(nav["embeddings"], dtype=np.float32)
    idx_nav, w_nav = retrieve(
        nav_emb,
        embeddings,
        int(args.k_neighbors),
        float(args.tau),
        device,
    )
    pp_nav, prior_nav, neighbor_nav, top1_nav, _, conf_nav = posterior_prior(
        idx_nav,
        w_nav,
        all_assign,
        centers_norm,
        target_norm,
        int(args.k_patterns),
    )
    nav_weights = np.clip(0.2 + 0.8 * conf_nav[:, None], 0.1, 1.0)
    np.savez(
        os.path.join(args.out, "navtest_priors.npz"),
        tokens=np.asarray(nav_tokens),
        prior_norm=prior_nav.astype(np.float32),
        neighbor_norm=neighbor_nav.astype(np.float32),
        prior_weights=nav_weights.astype(np.float32),
        confidence=conf_nav.astype(np.float32),
        top1_prob=top1_nav.astype(np.float32),
        pattern_probs=pp_nav.astype(np.float16),
    )
    metadata = {
        "k_patterns": int(args.k_patterns),
        "k_neighbors": int(args.k_neighbors),
        "tau": float(args.tau),
        "folds": int(args.folds),
        "n_trainval": len(tokens),
        "n_val": len(val_rows),
        "n_navtest": len(nav_tokens),
        "val_metrics": val_metrics,
        "trainval_top1_mean": float(trainval_top1.mean()),
        "navtest_top1_mean": float(top1_nav.mean()),
        "navtest_confidence_mean": float(conf_nav.mean()),
    }
    save_json(os.path.join(args.out, "summary.json"), metadata, config=vars(args))
    log("done")


if __name__ == "__main__":
    main()
