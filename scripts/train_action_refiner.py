"""Train the cross-modal reliability-gated action refiner.

The refiner consumes retimed, reliability-weighted SSM memory latent features
and the retrieved geometric/uncertainty context, and predicts a residual
correction to the geometric action prior plus a per-horizon predictive
log-variance.  Training supervision comes from the official NAVSIM trainval
future trajectories on memory-active scenes; validation is split by log so the
reported trajectory errors are measured on unseen logs.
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.injection.action_memory import (
    load_static_memory_quality,
    memory_action_prior_uncertainty,
    normalize_action_poses,
    scene_injection_gate,
    static_memory_quality,
)
from dcrm.injection.action_refiner import (
    FEATURE_DIM,
    BaseAnchoredActionRefiner,
    action_refiner_loss,
    build_metadata_features,
    denormalize_action_poses_torch,
    memory_latent_features,
    resolve_fused_clip_path,
    save_action_refiner,
)
from dcrm.memory import MemoryConfig, load_memory, retrieve_memory
from dcrm.paths import NAVSIM_DATA_ROOT


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _extract_log_targets(task):
    """Extract normalized-style local future trajectories for tokens in one log."""
    import pickle

    from pyquaternion import Quaternion

    log_path, tokens, horizon, num_history, num_future = task
    wanted = set(tokens)
    results = {}
    if not os.path.isfile(log_path):
        return results
    with open(log_path, "rb") as handle:
        frames = pickle.load(handle)
    num_frames = int(num_history) + int(num_future)
    if len(frames) < num_frames:
        return results
    current_offset = int(num_history) - 1
    for start in range(0, len(frames) - num_frames + 1):
        window = frames[start : start + num_frames]
        current_frame = window[current_offset]
        if len(current_frame.get("roadblock_ids", [])) == 0:
            continue
        token = str(current_frame.get("token", ""))
        if token not in wanted:
            continue
        if current_offset + int(horizon) >= len(window):
            continue
        global_poses = []
        for index in range(current_offset, current_offset + int(horizon) + 1):
            frame = window[index]
            translation = frame["ego2global_translation"]
            rotation = Quaternion(*frame["ego2global_rotation"])
            global_poses.append(
                [
                    float(translation[0]),
                    float(translation[1]),
                    float(rotation.yaw_pitch_roll[0]),
                ]
            )
        poses = np.asarray(global_poses, dtype=np.float64)
        origin = poses[0]
        future = poses[1:]
        cos_yaw = float(np.cos(origin[2]))
        sin_yaw = float(np.sin(origin[2]))
        dx = future[:, 0] - origin[0]
        dy = future[:, 1] - origin[1]
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        heading_diff = future[:, 2] - origin[2]
        local_yaw = np.arctan2(np.sin(heading_diff), np.cos(heading_diff))
        results[token] = np.stack([local_x, local_y, local_yaw], axis=-1).astype(
            np.float32
        )
    return results


def _extract_targets(args, candidates: dict) -> dict[str, np.ndarray]:
    by_log: dict[str, list[str]] = {}
    for token, record in candidates.items():
        by_log.setdefault(record["log"], []).append(token)
    log_root = os.path.join(args.data_root, "navsim_logs", "trainval")
    tasks = []
    missing_logs = 0
    for log_name in sorted(by_log):
        log_path = os.path.join(log_root, f"{log_name}.pkl")
        if not os.path.isfile(log_path):
            missing_logs += 1
            continue
        tasks.append((log_path, by_log[log_name], int(args.horizon), 4, 10))
    log(f"extracting targets from {len(tasks)} logs (missing_logs={missing_logs})")
    targets: dict[str, np.ndarray] = {}
    if not tasks:
        return targets
    workers = max(int(args.dataset_workers), 1)
    if workers == 1:
        iterator = map(_extract_log_targets, tasks)
        pool = None
    else:
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        iterator = pool.map(_extract_log_targets, tasks)
    try:
        for index, result in enumerate(iterator):
            targets.update(result)
            if (index + 1) % 100 == 0 or index + 1 == len(tasks):
                log(f"logs={index + 1}/{len(tasks)} targets={len(targets)}")
    finally:
        if pool is not None:
            pool.shutdown()
    return targets


def _collect_candidates(args, memory_path: str, index_path: str):
    memory = load_memory(memory_path)
    memory_root = os.path.dirname(os.path.abspath(memory_path))
    sidecar_quality = load_static_memory_quality(memory_root)
    config_values = dict(memory.get("config", {}))
    config_values["min_retrieval_score"] = float(args.min_retrieval_score)
    config_values["top_k_prototypes"] = int(args.top_k_prototypes)
    memory_config = MemoryConfig.from_mapping(config_values)
    with open(index_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    visited = 0
    counts = {
        "abstain": 0,
        "no_prototype": 0,
        "same_log": 0,
        "missing_fused": 0,
        "no_prior": 0,
    }
    candidates = {}
    stride = max(int(args.stride), 1)
    for log_name in sorted(raw):
        entries = raw[log_name]
        for start in range(0, len(entries), stride):
            if args.max_samples and len(candidates) >= int(args.max_samples):
                break
            entry = entries[start]
            visited += 1
            query = {
                "pose": entry["pose"][:3],
                "ego": entry["ego"],
                "cmd": entry["cmd"],
                "log": log_name,
            }
            result = retrieve_memory(memory, query, memory_config, query_signature=None)
            if result.get("abstain"):
                counts["abstain"] += 1
                continue
            prototypes = result.get("prototypes", [])
            if not prototypes:
                counts["no_prototype"] += 1
                continue
            prototype = prototypes[0]
            clip_path = str(prototype.get("clip_path", ""))
            side_stats = sidecar_quality.get(clip_path)
            if args.exclude_same_log and (prototype.get("source") or {}).get("log") == log_name:
                counts["same_log"] += 1
                continue
            fused_path = resolve_fused_clip_path(
                memory_root, clip_path, side_stats, memory_config
            )
            if fused_path is None:
                counts["missing_fused"] += 1
                continue
            prior, weights, _ = memory_action_prior_uncertainty(
                entry,
                result,
                horizon=args.horizon,
                frame_dt=args.frame_dt,
                speed_mode=args.speed_mode,
                uncertainty_tau=args.uncertainty_tau,
            )
            if prior is None:
                counts["no_prior"] += 1
                continue
            _, gate_stats = scene_injection_gate(
                result,
                sidecar_quality,
                static_reference=args.static_reference,
                beta_floor=args.beta_floor,
            )
            _, effective_side = static_memory_quality(result, sidecar_quality)
            metadata = build_metadata_features(
                confidence=result.get("confidence", {}),
                geometry=result.get("geometry", {}),
                entry=entry,
                sidecar_stats=effective_side,
            )
            token = str(entry.get("token", ""))
            if not token or token in candidates:
                continue
            candidates[token] = {
                "token": token,
                "log": log_name,
                "segment_key": str(result.get("segment_key")),
                "fused_path": fused_path,
                "retime": list(result.get("retime", [])),
                "prior_norm": normalize_action_poses(prior),
                "prior_weights": np.asarray(weights, dtype=np.float32),
                "metadata": metadata,
                "quality": float(gate_stats.get("quality", 1.0)),
            }
            if args.log_every and len(candidates) % int(args.log_every) == 0:
                log(
                    f"candidates={len(candidates)} visited={visited} "
                    f"counts={counts}"
                )
        if args.max_samples and len(candidates) >= int(args.max_samples):
            break
    log(f"candidate scan done visited={visited} candidates={len(candidates)} counts={counts}")
    return candidates, memory_config


def _extract_cache(args, memory_path: str, index_path: str, cache_path: str) -> None:
    candidates, memory_config = _collect_candidates(args, memory_path, index_path)
    if not candidates:
        raise RuntimeError("no memory-active training candidates were found")
    out_dir = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(out_dir, exist_ok=True)
    targets = _extract_targets(args, candidates)
    clip_cache = {}
    features = []
    prior_norm = []
    prior_weights = []
    target_norm = []
    quality = []
    tokens = []
    token_logs = []
    segment_keys = []
    skipped = {"missing_target": 0, "shape": 0}
    started = time.time()
    ordered = sorted(candidates)
    for index, token in enumerate(ordered):
        record = candidates[token]
        local = targets.get(token)
        if local is None:
            skipped["missing_target"] += 1
            continue
        if local.shape != (int(args.horizon), 3):
            skipped["shape"] += 1
            continue
        fused_path = record["fused_path"]
        clip = clip_cache.get(fused_path)
        if clip is None:
            with np.load(fused_path) as data:
                latents = np.asarray(data["latents"], dtype=np.float16)
                reliability = (
                    np.asarray(data["reliability"], dtype=np.float16)
                    if "reliability" in data.files
                    else None
                )
            clip = (latents, reliability)
            clip_cache[fused_path] = clip
        latents, reliability = clip
        latent_feature = memory_latent_features(
            latents,
            reliability,
            retime=record["retime"],
            retime_frames=memory_config.frames,
        )
        feature = torch.cat(
            [
                latent_feature,
                torch.from_numpy(record["metadata"]).reshape(1, -1),
            ],
            dim=-1,
        )[0].numpy()
        features.append(feature.astype(np.float16))
        prior_norm.append(record["prior_norm"].astype(np.float32))
        prior_weights.append(record["prior_weights"].astype(np.float32))
        target_norm.append(normalize_action_poses(local))
        quality.append(record["quality"])
        tokens.append(token)
        token_logs.append(record["log"])
        segment_keys.append(record["segment_key"])
        if args.log_every and (index + 1) % int(args.log_every) == 0:
            elapsed = time.time() - started
            log(f"extracted={len(features)}/{len(ordered)} elapsed={elapsed:.0f}s")
    if not features:
        raise RuntimeError("no training samples were extracted")
    feature_array = np.stack(features, axis=0)
    if feature_array.shape[1] != FEATURE_DIM:
        raise RuntimeError(
            f"feature dimension mismatch: got {feature_array.shape[1]} expected {FEATURE_DIM}"
        )
    np.savez(
        cache_path,
        tokens=np.asarray(tokens),
        logs=np.asarray(token_logs),
        segment_keys=np.asarray(segment_keys),
        features=feature_array,
        prior_norm=np.stack(prior_norm, axis=0),
        prior_weights=np.stack(prior_weights, axis=0),
        target_norm=np.stack(target_norm, axis=0),
        quality=np.asarray(quality, dtype=np.float32),
    )
    log(
        f"saved cache={cache_path} samples={len(features)} skipped={skipped} "
        f"clips_cached={len(clip_cache)}"
    )


def _physical_metrics(
    pred_phys: torch.Tensor, target_phys: torch.Tensor
) -> dict[str, float]:
    xy_diff = pred_phys[..., :2] - target_phys[..., :2]
    distance = torch.sqrt(xy_diff.pow(2).sum(dim=-1) + 1e-6)
    heading = torch.atan2(
        torch.sin(pred_phys[..., 2] - target_phys[..., 2]),
        torch.cos(pred_phys[..., 2] - target_phys[..., 2]),
    )
    return {
        "ade": float(distance.mean()),
        "fde": float(distance[:, -1].mean()),
        "heading": float(heading.abs().mean()),
    }


def _trajectory_metrics(pred_norm: torch.Tensor, target_norm: torch.Tensor) -> dict[str, float]:
    return _physical_metrics(
        denormalize_action_poses_torch(pred_norm.float()),
        denormalize_action_poses_torch(target_norm.float()),
    )


def _evaluate(
    model: BaseAnchoredActionRefiner,
    features: torch.Tensor,
    base_norm: torch.Tensor,
    prior_norm: torch.Tensor,
    prior_weights: torch.Tensor,
    target_norm: torch.Tensor,
    quality: torch.Tensor,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    nll_sum = 0.0
    total = 0
    pred_chunks = []
    target_chunks = []
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            end = start + batch_size
            feat_b = features[start:end]
            base_b = base_norm[start:end]
            prior_b = prior_norm[start:end]
            weights_b = prior_weights[start:end]
            target_b = target_norm[start:end]
            quality_b = quality[start:end]
            out = model(feat_b, base_b, prior_b, weights_b)
            _, metrics = action_refiner_loss(out, base_b, target_b, quality_b)
            nll_sum += metrics["nll"] * feat_b.shape[0]
            total += feat_b.shape[0]
            base_phys = denormalize_action_poses_torch(base_b.float())
            pred_chunks.append(
                base_phys + quality_b.view(-1, 1, 1) * out["delta_phys"].float()
            )
            target_chunks.append(denormalize_action_poses_torch(target_b.float()))
    pred = torch.cat(pred_chunks, dim=0)
    target = torch.cat(target_chunks, dim=0)
    metrics = _physical_metrics(pred, target)
    metrics["nll"] = nll_sum / max(total, 1)
    return metrics


def _train(args, cache_path: str, out_dir: str) -> None:
    data = np.load(cache_path, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    logs = data["logs"].astype(str)
    features = data["features"].astype(np.float32)
    prior_norm = data["prior_norm"].astype(np.float32)
    prior_weights = data["prior_weights"].astype(np.float32)
    target_norm = data["target_norm"].astype(np.float32)
    quality = data["quality"].astype(np.float32)
    baseline_actions = args.baseline_actions
    baseline_cache_path = os.path.join(
        os.path.dirname(os.path.abspath(cache_path)), "trainval_baseline_norm.npz"
    )
    cached_baseline = {}
    if os.path.isfile(baseline_cache_path):
        with np.load(baseline_cache_path, allow_pickle=True) as cached:
            cached_tokens = cached["tokens"].astype(str)
            cached_values = cached["baseline_norm"].astype(np.float32)
        cached_baseline = {
            token: cached_values[index]
            for index, token in enumerate(cached_tokens)
        }
        log(f"loaded cached baseline norm tokens={len(cached_baseline)}")
    valid_indices = []
    baseline_norm_list = []
    missing_baseline = 0
    for index, token in enumerate(tokens):
        cached_pose = cached_baseline.get(token)
        if cached_pose is not None and cached_pose.shape == (int(args.horizon), 3):
            baseline_norm_list.append(cached_pose)
            valid_indices.append(index)
            continue
        path = os.path.join(baseline_actions, f"{token}.npy")
        if not os.path.isfile(path):
            missing_baseline += 1
            continue
        pose = np.load(path).astype(np.float32)
        if pose.shape != (int(args.horizon), 3):
            missing_baseline += 1
            continue
        baseline_norm_list.append(normalize_action_poses(pose))
        valid_indices.append(index)
    if not valid_indices:
        raise RuntimeError(
            f"no baseline action predictions found under {baseline_actions}"
        )
    valid = np.asarray(valid_indices, dtype=np.int64)
    tokens = tokens[valid]
    logs = logs[valid]
    features = torch.from_numpy(features[valid])
    prior_norm = torch.from_numpy(prior_norm[valid])
    prior_weights = torch.from_numpy(prior_weights[valid])
    target_norm = torch.from_numpy(target_norm[valid])
    quality = torch.from_numpy(quality[valid])
    base_norm = torch.from_numpy(np.stack(baseline_norm_list, axis=0))
    if len(cached_baseline) < len(tokens):
        os.makedirs(os.path.dirname(os.path.abspath(baseline_cache_path)), exist_ok=True)
        np.savez(
            baseline_cache_path,
            tokens=tokens,
            baseline_norm=base_norm.numpy().astype(np.float32),
        )
        log(f"saved baseline norm cache={baseline_cache_path}")
    n_samples, feature_dim = features.shape
    log(
        f"training samples={n_samples} feature_dim={feature_dim} "
        f"unique_logs={len(set(logs.tolist()))} missing_baseline={missing_baseline}"
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    features = features.to(device)
    base_norm = base_norm.to(device)
    prior_norm = prior_norm.to(device)
    prior_weights = prior_weights.to(device)
    target_norm = target_norm.to(device)
    quality = quality.to(device)
    unique_logs = sorted(set(logs.tolist()))
    rng = np.random.default_rng(int(args.seed))
    rng.shuffle(unique_logs)
    n_val = 0
    val_logs = set()
    if args.val_fraction > 0.0 and len(unique_logs) > 1:
        n_val = max(1, int(round(len(unique_logs) * float(args.val_fraction))))
        n_val = min(n_val, len(unique_logs) - 1)
        val_logs = set(unique_logs[:n_val])
    train_index = np.asarray(
        [index for index, log_name in enumerate(logs.tolist()) if log_name not in val_logs],
        dtype=np.int64,
    )
    val_index = np.asarray(
        [index for index, log_name in enumerate(logs.tolist()) if log_name in val_logs],
        dtype=np.int64,
    )
    if val_index.size == 0:
        val_index = train_index
    train_tensor = torch.from_numpy(train_index).to(device)
    val_tensor = torch.from_numpy(val_index).to(device)
    log(
        f"train_samples={len(train_index)} val_samples={len(val_index)} "
        f"val_logs={len(val_logs)}"
    )
    model = BaseAnchoredActionRefiner(
        feature_dim=feature_dim,
        horizon=args.horizon,
        action_dim=3,
        hidden=args.hidden,
        dropout=args.dropout,
    ).to(device)
    train_features = features[train_tensor]
    mean = train_features.mean(dim=0).cpu()
    std = train_features.std(dim=0, unbiased=False).cpu().clamp_min(1e-3)
    model.set_feature_normalization(mean, std)
    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )
    baseline_metrics = _trajectory_metrics(
        base_norm[val_tensor], target_norm[val_tensor]
    )
    prior_metrics = _trajectory_metrics(
        prior_norm[val_tensor], target_norm[val_tensor]
    )
    log(f"val baseline metrics={baseline_metrics}")
    log(f"val geometric prior metrics={prior_metrics}")
    best_val = baseline_metrics
    best_state = initial_state
    best_epoch = 0
    history = []
    batch_size = max(int(args.batch_size), 1)
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        permutation = torch.randperm(train_tensor.numel(), device=device)
        epoch_loss = 0.0
        epoch_batches = 0
        for start in range(0, train_tensor.numel(), batch_size):
            index = train_tensor[permutation[start : start + batch_size]]
            out = model(
                features[index], base_norm[index], prior_norm[index], prior_weights[index]
            )
            loss, _ = action_refiner_loss(
                out, base_norm[index], target_norm[index], quality[index]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += float(loss.detach())
            epoch_batches += 1
        scheduler.step()
        val_metrics = _evaluate(
            model,
            features[val_tensor],
            base_norm[val_tensor],
            prior_norm[val_tensor],
            prior_weights[val_tensor],
            target_norm[val_tensor],
            quality[val_tensor],
        )
        row = {
            "epoch": epoch,
            "loss": round(epoch_loss / max(epoch_batches, 1), 5),
            **{name: round(value, 5) for name, value in val_metrics.items()},
        }
        history.append(row)
        if val_metrics["ade"] < best_val["ade"] - 1e-6:
            best_val = val_metrics
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        if epoch == 1 or epoch == int(args.epochs) or epoch % 5 == 0:
            log(
                f"epoch={epoch}/{args.epochs} loss={row['loss']:.5f} "
                f"ade={val_metrics['ade']:.4f} fde={val_metrics['fde']:.4f} "
                f"heading={val_metrics['heading']:.4f} nll={val_metrics['nll']:.4f}"
            )
    model.load_state_dict(best_state)
    model_config = {
        "feature_dim": feature_dim,
        "horizon": int(args.horizon),
        "action_dim": 3,
        "hidden": int(args.hidden),
        "dropout": float(args.dropout),
    }
    save_action_refiner(os.path.join(out_dir, "adapter.pt"), model, model_config)
    summary = {
        "samples": int(n_samples),
        "train_samples": int(len(train_index)),
        "val_samples": int(len(val_index)),
        "missing_baseline": int(missing_baseline),
        "feature_dim": int(feature_dim),
        "params": int(sum(parameter.numel() for parameter in model.parameters())),
        "baseline_val": {k: round(float(v), 5) for k, v in baseline_metrics.items()},
        "geometric_prior_val": {k: round(float(v), 5) for k, v in prior_metrics.items()},
        "best_epoch": int(best_epoch),
        "best_val": {k: round(float(v), 5) for k, v in best_val.items()},
        "history": history,
        "config": vars(args),
    }
    save_json(os.path.join(out_dir, "summary.json"), summary, config=vars(args))
    log(f"saved adapter={os.path.join(out_dir, 'adapter.pt')} best_val={summary['best_val']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--memory", default="")
    parser.add_argument("--index", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--cache", default="")
    parser.add_argument("--baseline-actions", default="")
    parser.add_argument("--rebuild-cache", type=int, default=0)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    parser.add_argument("--top-k-prototypes", type=int, default=2)
    parser.add_argument("--exclude-same-log", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--frame-dt", type=float, default=0.5)
    parser.add_argument(
        "--speed-mode",
        choices=("scaled", "query", "memory", "hybrid", "uncertainty"),
        default="uncertainty",
    )
    parser.add_argument("--uncertainty-tau", type=float, default=1.5)
    parser.add_argument("--beta-floor", type=float, default=0.6)
    parser.add_argument("--static-reference", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--dataset-workers", type=int, default=6)
    parser.add_argument("--log-every", type=int, default=1000)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        REPO_ROOT, "outputs", "memory", "trainval_3d_ssm_active", "memory_index.json"
    )
    index_path = args.index or os.path.join(REPO_ROOT, "outputs", "clip_index_trainval.json")
    out_dir = args.out or os.path.join(REPO_ROOT, "outputs", "injection", "action_refiner")
    cache_path = args.cache or os.path.join(out_dir, "trainval_features.npz")
    args.baseline_actions = args.baseline_actions or os.path.join(
        REPO_ROOT,
        "outputs",
        "injection",
        "action_trainval_baseline",
        "pred_actions",
    )
    os.makedirs(out_dir, exist_ok=True)
    log(f"memory={memory_path} index={index_path} out={out_dir} cache={cache_path}")
    if bool(args.rebuild_cache) or not os.path.isfile(cache_path):
        _extract_cache(args, memory_path, index_path, cache_path)
    else:
        log("reusing existing feature cache (pass --rebuild-cache 1 to rebuild)")
    _train(args, cache_path, out_dir)
    log("done")


if __name__ == "__main__":
    main()
