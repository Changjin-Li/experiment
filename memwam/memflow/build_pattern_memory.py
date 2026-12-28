"""Build contextual action-pattern memory for pattern-level action prior."""

from __future__ import annotations

import argparse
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

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import denormalize_action_poses
from memwam.memflow.data import load_packed_records
from memwam.memflow.policy_residual import policy_residual_pose
from memwam.memflow.route_planner_data import (
    load_planner_records,
    split_planner_records,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def delta_vector(pose: np.ndarray, base: np.ndarray) -> np.ndarray:
    delta_xy = (pose[..., :2] - base[..., :2]).reshape(*pose.shape[:-2], 16)
    dyaw = wrap_angle(pose[..., 2] - base[..., 2])
    return np.concatenate([delta_xy, dyaw], axis=-1).astype(np.float32)


def build_context_raw(
    tokens: list[str],
    proposals_path: str,
    history_path: str,
    route_bev_path: str,
    world_path: str,
    chunk: int = 256,
) -> np.ndarray:
    n = len(tokens)
    props = np.load(proposals_path, allow_pickle=True)
    prop_tokens = [str(t) for t in props["tokens"].tolist()]
    prop_map = {t: i for i, t in enumerate(prop_tokens)}
    prop_rows = np.asarray([prop_map[t] for t in tokens])
    parts = [
        np.asarray(props["memory_pool"][prop_rows], dtype=np.float32),
        np.asarray(props["proprio"][prop_rows], dtype=np.float32),
        np.asarray(props["context"][prop_rows], dtype=np.float32),
        np.asarray(props["quality"][prop_rows], dtype=np.float32)[:, None],
        np.asarray(props["static_features"][prop_rows], dtype=np.float32),
        np.asarray(props["behavior_features"][prop_rows], dtype=np.float32),
        np.asarray(props["action_mode_weights"][prop_rows], dtype=np.float32),
    ]
    history = np.load(history_path, allow_pickle=True)
    hist_tokens = [str(t) for t in history["tokens"].tolist()]
    hist_map = {t: i for i, t in enumerate(hist_tokens)}
    hist_values = np.asarray(history["history_features"], dtype=np.float32)
    hist_out = np.zeros((n, hist_values.shape[1]), dtype=np.float32)
    for row, token in enumerate(tokens):
        src = hist_map.get(token)
        if src is not None:
            hist_out[row] = hist_values[src]
    parts.append(hist_out)
    bev_payload = np.load(route_bev_path, allow_pickle=True)
    bev_tokens = [str(t) for t in bev_payload["tokens"].tolist()]
    bev_map = {t: i for i, t in enumerate(bev_tokens)}
    bev_array = bev_payload["route_bev"]
    bev_out = np.zeros((n, 8 * 4 * 4), dtype=np.float32)
    for offset in range(0, n, chunk):
        end = min(offset + chunk, n)
        rows = np.asarray([bev_map[t] for t in tokens[offset:end]])
        values = np.asarray(bev_array[rows], dtype=np.float32)
        pooled = values.reshape(
            end - offset, 8, 4, 8, 4, 8
        ).mean(axis=(3, 5)).reshape(end - offset, 128)
        bev_out[offset:end] = pooled
    parts.append(bev_out)
    world = np.load(world_path, mmap_mode="r")
    world_out = np.zeros((n, 384), dtype=np.float32)
    for offset in range(0, n, chunk):
        end = min(offset + chunk, n)
        values = np.asarray(world[offset:end], dtype=np.float32)
        mean = values.mean(axis=(2, 3)).reshape(end - offset, 144)
        std = values.std(axis=(2, 3)).reshape(end - offset, 144)
        diff0 = np.abs(values[:, 1] - values[:, 0]).mean(axis=(1, 2))
        diff1 = np.abs(values[:, 2] - values[:, 1]).mean(axis=(1, 2))
        world_out[offset:end] = np.concatenate(
            [mean, std, diff0, diff1], axis=1
        )
    parts.append(world_out)
    output = np.concatenate(parts, axis=1).astype(np.float32)
    log(
        f"context raw shape={output.shape} "
        f"groups=memory384+ego74+hist36+bev128+world384"
    )
    return output


def kmeans_torch(
    x: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    iters: int = 60,
    device: str = "cuda",
):
    torch_device = torch.device(
        device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    values = torch.from_numpy(x.astype(np.float32)).to(torch_device)
    n = values.shape[0]
    generator = torch.Generator(device=torch_device).manual_seed(int(seed))
    centers = values[
        torch.randperm(n, generator=generator, device=torch_device)[: int(k)]
    ].clone()
    assign = None
    for _ in range(int(iters)):
        dist = torch.cdist(values, centers)
        assign = dist.argmin(dim=1)
        counts = torch.bincount(assign, minlength=int(k)).float()
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assign, values)
        new_centers = sums / counts.clamp_min(1.0).unsqueeze(1)
        empty = counts == 0
        if bool(empty.any()):
            rows = torch.randint(
                0, n, size=(int(empty.sum()),), generator=generator, device=torch_device
            )
            new_centers[empty] = values[rows]
        shift = float((new_centers - centers).norm())
        centers = new_centers
        if shift < 1e-4:
            break
    assign = torch.cdist(values, centers).argmin(dim=1)
    return centers.cpu().numpy(), assign.cpu().numpy()


def assign_nearest(x: np.ndarray, centers: np.ndarray, chunk: int = 4096) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    center_t = torch.from_numpy(centers.astype(np.float32)).to(device)
    output = np.zeros((len(x),), dtype=np.int16)
    for offset in range(0, len(x), chunk):
        end = min(offset + chunk, len(x))
        values = torch.from_numpy(x[offset:end].astype(np.float32)).to(device)
        dist = torch.cdist(values, center_t)
        output[offset:end] = dist.argmin(dim=1).cpu().numpy().astype(np.int16)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--packed_cache", default="/tmp/memflow_packed")
    parser.add_argument(
        "--proposals", default="outputs/memflow/route_proposals_trainval.npz"
    )
    parser.add_argument(
        "--labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument(
        "--baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--history_tokens",
        default="outputs/memflow/history_tokens_trainval.npz",
    )
    parser.add_argument(
        "--route_bev", default="outputs/memflow/route_bev_trainval.npz"
    )
    parser.add_argument(
        "--world_tokens",
        default="/tmp/navsim_local/memflow/world_tokens_trainval.npy",
    )
    parser.add_argument(
        "--navtest_proposals",
        default="outputs/memflow/route_proposals_navtest.npz",
    )
    parser.add_argument(
        "--navtest_history_tokens",
        default="outputs/memflow/history_tokens_navtest.npz",
    )
    parser.add_argument(
        "--navtest_route_bev",
        default="outputs/memflow/route_bev_navtest.npz",
    )
    parser.add_argument(
        "--navtest_world_tokens",
        default="/tmp/navsim_local/memflow/world_tokens_navtest.npy",
    )
    parser.add_argument(
        "--navtest_records",
        default="outputs/memflow/navtest_records.json",
    )
    parser.add_argument(
        "--out", default="outputs/memflow/pattern_memory_mvp"
    )
    parser.add_argument("--k_values", default="32,64,128")
    parser.add_argument("--context_pca_dim", type=int, default=96)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--world_chunk", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "packed_cache",
        "proposals",
        "labels",
        "baseline",
        "history_tokens",
        "route_bev",
        "world_tokens",
        "navtest_proposals",
        "navtest_history_tokens",
        "navtest_route_bev",
        "navtest_world_tokens",
        "navtest_records",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, resolve(value))
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    records = load_packed_records(args.packed_cache)
    tokens = [str(r["token"]) for r in records]
    token_index = {t: i for i, t in enumerate(tokens)}
    labels = np.load(args.labels, allow_pickle=True)
    label_tokens = [str(t) for t in labels["tokens"].tolist()]
    if label_tokens != tokens:
        raise ValueError("labels token order differs from packed records")
    slot_labels = [int(x) for x in labels["slot_labels"].tolist()]
    proposals = np.load(args.proposals, allow_pickle=True)
    waypoints = proposals["waypoints"]
    yaw = proposals["yaw"]
    baseline_payload = np.load(args.baseline, allow_pickle=True)
    baseline_tokens = [str(t) for t in baseline_payload["tokens"].tolist()]
    baseline_map = {t: i for i, t in enumerate(baseline_tokens)}
    baseline_norm = baseline_payload["baseline_norm"]
    target_norm = np.asarray(
        np.load(os.path.join(args.packed_cache, "action_target.npy"), mmap_mode="r"),
        dtype=np.float32,
    )
    gt_pose_all = denormalize_action_poses(target_norm)
    base_pose_map = {}
    for token, src in baseline_map.items():
        base_pose_map[token] = denormalize_action_poses(
            baseline_norm[src].astype(np.float32)
        ).astype(np.float32)
    log(f"loaded tokens={len(tokens)} baseline={len(base_pose_map)}")
    # 1. Build GT action delta features relative to frozen baseline.
    n = len(tokens)
    gt_delta = np.full((n, 24), np.nan, dtype=np.float32)
    base_poses = [None] * n
    for row, token in enumerate(tokens):
        pose = base_pose_map.get(token)
        if pose is not None:
            base_poses[row] = pose
            gt_delta[row] = delta_vector(gt_pose_all[row], pose)
    labeled_mask = np.isfinite(labels["pdms"][:, -1]) & np.isfinite(
        gt_delta
    ).all(axis=1)
    _, val_records = split_planner_records(
        records, float(args.val_fraction), int(args.seed)
    )
    val_token_set = {str(r["token"]) for r in val_records}
    is_val = np.asarray([t in val_token_set for t in tokens], dtype=bool)
    train_rows = np.flatnonzero(labeled_mask & (~is_val))
    val_rows = np.flatnonzero(labeled_mask & is_val)
    log(f"labeled={int(labeled_mask.sum())} train={len(train_rows)} val={len(val_rows)}")
    # 2. Build context raw and PCA embedding.
    context_raw = build_context_raw(
        tokens,
        args.proposals,
        args.history_tokens,
        args.route_bev,
        args.world_tokens,
        chunk=int(args.world_chunk),
    )
    np.save(os.path.join(out_dir, "context_raw_trainval.npy"), context_raw.astype(np.float32))
    mean = context_raw[train_rows].mean(axis=0)
    std = context_raw[train_rows].std(axis=0)
    keep = std > 1e-4
    log(f"context features raw={context_raw.shape[1]} kept={int(keep.sum())}")
    standardized = (context_raw[:, keep] - mean[keep]) / std[keep]
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    train_x = torch.from_numpy(standardized[train_rows]).to(device)
    cov = (train_x.T @ train_x) / max(float(len(train_rows)), 1.0)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    order = torch.argsort(eigenvalues, descending=True)
    pca_dim = min(int(args.context_pca_dim), eigenvectors.shape[1])
    components = eigenvectors[:, order[:pca_dim]].cpu().numpy()
    explained = float(
        eigenvalues[order[:pca_dim]].sum() / eigenvalues.clamp_min(0).sum()
    )
    log(f"context PCA dim={pca_dim} explained={explained:.3f}")
    embeddings = standardized.astype(np.float32) @ components.astype(np.float32)
    np.save(os.path.join(out_dir, "context_emb_trainval.npy"), embeddings.astype(np.float32))
    np.savez(
        os.path.join(out_dir, "context_norm.npz"),
        mean=mean,
        std=std,
        keep=keep,
        components=components.astype(np.float32),
        explained=np.float32(explained),
    )
    # 3. Candidate action deltas and pattern codebooks.
    candidate_delta = np.full((n, len(slot_labels), 24), np.nan, dtype=np.float32)
    pdms = labels["pdms"]
    for row in range(n):
        base = base_poses[row]
        if base is None:
            continue
        valid_cols = np.flatnonzero(np.isfinite(pdms[row]))
        if len(valid_cols) == 0:
            continue
        for col in valid_cols:
            label = int(slot_labels[int(col)])
            if label == -1:
                cand = base
            elif label >= 0:
                xy = np.asarray(waypoints[row, label], dtype=np.float32)
                heading = np.asarray(yaw[row, label], dtype=np.float32)
                cand = np.concatenate([xy, heading[:, None]], axis=-1)
            else:
                cand = policy_residual_pose(base, label)
            candidate_delta[row, int(col)] = delta_vector(cand, base)
        if row % 4000 == 0 and row > 0:
            log(f"candidate deltas row={row}/{n}")
    pattern_mean = gt_delta[train_rows].mean(axis=0)
    pattern_std = gt_delta[train_rows].std(axis=0)
    pattern_std = np.maximum(pattern_std, 1e-3)
    gt_std = (gt_delta - pattern_mean) / pattern_std
    pattern_total = time.time()
    for k_text in str(args.k_values).split(","):
        k = int(k_text.strip())
        if k <= 0:
            continue
        centers_std, train_assign = kmeans_torch(
            gt_std[train_rows],
            k,
            seed=int(args.seed),
            device=str(device),
        )
        centers_raw = centers_std * pattern_std[None, :] + pattern_mean[None, :]
        gt_nearest = np.full((n,), -1, dtype=np.int16)
        valid_gt_rows = np.flatnonzero(np.isfinite(gt_delta).all(axis=1))
        gt_nearest[valid_gt_rows] = assign_nearest(
            gt_std[valid_gt_rows], centers_std
        )
        candidate_pattern = np.full(
            (n, len(slot_labels)), -1, dtype=np.int16
        )
        flat_rows, flat_cols = np.where(np.isfinite(candidate_delta).all(axis=-1))
        flat_delta = candidate_delta[flat_rows, flat_cols]
        flat_std = (flat_delta - pattern_mean) / pattern_std
        flat_assign = assign_nearest(flat_std, centers_std)
        candidate_pattern[flat_rows, flat_cols] = flat_assign
        np.savez(
            os.path.join(out_dir, f"action_patterns_k{k}.npz"),
            tokens=np.asarray(tokens),
            gt_pattern=gt_nearest,
            candidate_patterns=candidate_pattern,
            centers_raw=centers_raw.astype(np.float32),
            centers_std=centers_std.astype(np.float32),
            pattern_mean=pattern_mean.astype(np.float32),
            pattern_std=pattern_std.astype(np.float32),
            slot_labels=np.asarray(slot_labels, dtype=np.int64),
        )
        counts = np.bincount(
            gt_nearest[valid_gt_rows].astype(np.int64), minlength=k
        )
        log(
            f"k={k} action clusters built counts_min={counts.min()} "
            f"counts_max={counts.max()} elapsed={time.time() - pattern_total:.0f}s"
        )
    np.save(os.path.join(out_dir, "gt_delta_raw.npy"), gt_delta.astype(np.float32))
    np.save(os.path.join(out_dir, "candidate_delta_raw.npy"), candidate_delta.astype(np.float32))
    np.save(os.path.join(out_dir, "labeled_mask.npy"), labeled_mask)
    np.save(os.path.join(out_dir, "val_mask.npy"), is_val)
    np.save(os.path.join(out_dir, "tokens.npy"), np.asarray(tokens))
    # 4. Navtest context embedding.
    nav_records = load_planner_records(args.navtest_records)
    nav_tokens = [str(r["token"]) for r in nav_records]
    nav_raw = build_context_raw(
        nav_tokens,
        args.navtest_proposals,
        args.navtest_history_tokens,
        args.navtest_route_bev,
        args.navtest_world_tokens,
        chunk=int(args.world_chunk),
    )
    nav_std = (nav_raw[:, keep] - mean[keep]) / std[keep]
    nav_emb = nav_std.astype(np.float32) @ components.astype(np.float32)
    np.savez(
        os.path.join(out_dir, "context_navtest.npz"),
        tokens=np.asarray(nav_tokens),
        embeddings=nav_emb.astype(np.float32),
    )
    metadata = {
        "context_dim_raw": int(context_raw.shape[1]),
        "context_pca_dim": int(pca_dim),
        "pca_explained": explained,
        "labeled_train": len(train_rows),
        "labeled_val": len(val_rows),
        "n_tokens": n,
        "n_navtest": len(nav_tokens),
        "k_values": [int(x) for x in str(args.k_values).split(",") if x.strip()],
        "elapsed": time.time() - started,
    }
    save_json(os.path.join(out_dir, "summary.json"), metadata, config=vars(args))
    log(f"done elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
