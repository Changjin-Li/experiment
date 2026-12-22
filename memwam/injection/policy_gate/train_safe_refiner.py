"""Train an A2-policy memory refiner with trajectory safety constraints.

The frozen IL refiner is trained to minimize geometric ADE/FDE against human
targets.  On the risk-gated A2 policy this pulls trajectories toward human
targets at the cost of progress and drivable-area safety.  This trainer keeps
the base-anchored refiner architecture but adds two physical regularizers:

* progress preservation: penalize predicted path length below the base policy;
* lateral safety: penalize mean absolute lateral residual above a tolerance.

The resulting residual is anchored on the base A2 proposal and can be combined
with the geometric injection guard for full-navtest evaluation.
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import normalize_action_poses
from memwam.injection.action_refiner import (
    BaseAnchoredActionRefiner,
    denormalize_action_poses_torch,
    save_action_refiner,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def safe_refiner_loss(
    out: dict,
    base_norm: torch.Tensor,
    target_norm: torch.Tensor,
    refine_scale: torch.Tensor,
    *,
    progress_weight: float,
    progress_slack: float,
    lateral_weight: float,
    lateral_tolerance: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    base = denormalize_action_poses_torch(base_norm.float())
    pred = base + refine_scale.view(-1, 1, 1) * out["delta_phys"].float()
    target = denormalize_action_poses_torch(target_norm.float())
    xy_diff = pred[..., :2] - target[..., :2]
    error_sq = xy_diff.pow(2).sum(dim=-1)
    log_var = out["log_var"].float()
    nll = 0.5 * (torch.exp(-log_var) * error_sq + log_var).mean()
    ade = torch.sqrt(error_sq + 1e-6).mean()
    fde = torch.sqrt(error_sq[:, -1] + 1e-6).mean()
    heading_diff = pred[..., 2] - target[..., 2]
    heading_diff = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff))
    heading = heading_diff.abs().mean()
    scale = refine_scale.view(-1, 1, 1).clamp_min(1e-3)
    delta_reg = ((out["delta_phys"].float() / scale).pow(2)).mean()

    base_steps = torch.linalg.norm(base[:, 1:, :2] - base[:, :-1, :2], dim=-1)
    pred_steps = torch.linalg.norm(pred[:, 1:, :2] - pred[:, :-1, :2], dim=-1)
    base_path = base_steps.sum(dim=-1)
    pred_path = pred_steps.sum(dim=-1)
    progress_penalty = torch.relu(base_path - pred_path - float(progress_slack)).mean()
    lateral_sample = (pred[..., 1] - base[..., 1]).abs().mean(dim=1)
    lateral_penalty = torch.relu(lateral_sample - float(lateral_tolerance)).mean()

    loss = (
        0.5 * nll
        + ade
        + 0.5 * fde
        + 0.5 * heading
        + 0.01 * delta_reg
        + float(progress_weight) * progress_penalty
        + float(lateral_weight) * lateral_penalty
    )
    metrics = {
        "loss": float(loss.detach()),
        "nll": float(nll.detach()),
        "ade": float(ade.detach()),
        "fde": float(fde.detach()),
        "heading": float(heading.detach()),
        "progress_penalty": float(progress_penalty.detach()),
        "lateral_penalty": float(lateral_penalty.detach()),
        "guard_fraction": float(
            (
                (lateral_sample <= float(lateral_tolerance))
                & (pred_path >= base_path - 0.1)
            )
            .float()
            .mean()
            .detach()
        ),
    }
    return loss, metrics


def _evaluate(
    model: BaseAnchoredActionRefiner,
    tensors: dict,
    index: torch.Tensor,
    args,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for start in range(0, index.numel(), batch_size):
            batch = index[start : start + batch_size]
            out = model(
                tensors["features"][batch],
                tensors["base_norm"][batch],
                tensors["prior_norm"][batch],
                tensors["prior_weights"][batch],
            )
            _, metrics = safe_refiner_loss(
                out,
                tensors["base_norm"][batch],
                tensors["target_norm"][batch],
                tensors["quality"][batch],
                progress_weight=float(args.progress_weight),
                progress_slack=float(args.progress_slack),
                lateral_weight=float(args.lateral_weight),
                lateral_tolerance=float(args.lateral_tolerance),
            )
            n = int(batch.numel())
            count += n
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value) * n
    return {key: value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--cache", default="")
    parser.add_argument("--baseline-actions", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--progress-weight", type=float, default=0.5)
    parser.add_argument("--progress-slack", type=float, default=0.05)
    parser.add_argument("--lateral-weight", type=float, default=0.5)
    parser.add_argument("--lateral-tolerance", type=float, default=0.075)
    parser.add_argument("--log-every", type=int, default=5)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("cache", "baseline_actions", "out_dir"):
        if not getattr(args, name):
            raise ValueError(f"missing required argument: {name}")
    torch.set_num_threads(1)
    started = time.time()
    data = np.load(args.cache, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    logs = data["logs"].astype(str)
    features = data["features"].astype(np.float32)
    prior_norm = data["prior_norm"].astype(np.float32)
    prior_weights = data["prior_weights"].astype(np.float32)
    target_norm = data["target_norm"].astype(np.float32)
    quality = data["quality"].astype(np.float32)
    horizon = int(args.horizon)

    def load_baseline(token: str):
        path = os.path.join(args.baseline_actions, f"{token}.npy")
        if not os.path.isfile(path):
            return token, None
        pose = np.load(path).astype(np.float32)
        if pose.shape != (horizon, 3):
            return token, None
        return token, normalize_action_poses(pose)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        loaded = dict(pool.map(load_baseline, tokens.tolist()))
    valid = np.asarray(
        [
            index
            for index, token in enumerate(tokens.tolist())
            if loaded.get(token) is not None
        ],
        dtype=np.int64,
    )
    if valid.size == 0:
        raise RuntimeError(f"no baseline actions found under {args.baseline_actions}")
    tokens = tokens[valid]
    logs = logs[valid]
    base_norm = np.stack([loaded[token] for token in tokens.tolist()], axis=0)
    features = features[valid]
    prior_norm = prior_norm[valid]
    prior_weights = prior_weights[valid]
    target_norm = target_norm[valid]
    quality = quality[valid]
    log(
        f"samples={len(tokens)} feature_dim={features.shape[1]} "
        f"unique_logs={len(set(logs.tolist()))}"
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tensors = {
        "features": torch.from_numpy(features).to(device),
        "base_norm": torch.from_numpy(base_norm).to(device),
        "prior_norm": torch.from_numpy(prior_norm).to(device),
        "prior_weights": torch.from_numpy(prior_weights).to(device),
        "target_norm": torch.from_numpy(target_norm).to(device),
        "quality": torch.from_numpy(quality).to(device),
    }
    unique_logs = sorted(set(logs.tolist()))
    rng = np.random.default_rng(int(args.seed))
    rng.shuffle(unique_logs)
    folds = int(args.cv_folds)
    fold_of_log = {name: index % folds for index, name in enumerate(unique_logs)}
    assignments = np.asarray(
        [fold_of_log[name] for name in logs.tolist()], dtype=np.int64
    )
    os.makedirs(args.out_dir, exist_ok=True)
    summary = {
        "samples": int(len(tokens)),
        "feature_dim": int(features.shape[1]),
        "cv_folds": folds,
        "config": vars(args),
        "folds": [],
    }
    model_config = {
        "feature_dim": int(features.shape[1]),
        "horizon": horizon,
        "action_dim": 3,
        "hidden": int(args.hidden),
        "dropout": float(args.dropout),
    }
    for fold in range(folds):
        val_mask = assignments == fold
        train_index = np.flatnonzero(~val_mask)
        val_index = np.flatnonzero(val_mask)
        torch.manual_seed(int(args.seed) + fold)
        train_tensor = torch.from_numpy(train_index.astype(np.int64)).to(device)
        val_tensor = torch.from_numpy(val_index.astype(np.int64)).to(device)
        model = BaseAnchoredActionRefiner(**model_config).to(device)
        train_features = tensors["features"][train_tensor]
        mean = train_features.mean(dim=0).cpu()
        std = train_features.std(dim=0, unbiased=False).cpu().clamp_min(1e-3)
        model.set_feature_normalization(mean, std)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(int(args.epochs), 1)
        )
        best_ade = float("inf")
        best_state = None
        best_epoch = 0
        history = []
        for epoch in range(1, int(args.epochs) + 1):
            model.train()
            permutation = torch.randperm(train_tensor.numel(), device=device)
            loss_sum = 0.0
            batches = 0
            for start in range(0, train_tensor.numel(), int(args.batch_size)):
                index = train_tensor[permutation[start : start + int(args.batch_size)]]
                out = model(
                    tensors["features"][index],
                    tensors["base_norm"][index],
                    tensors["prior_norm"][index],
                    tensors["prior_weights"][index],
                )
                loss, _ = safe_refiner_loss(
                    out,
                    tensors["base_norm"][index],
                    tensors["target_norm"][index],
                    tensors["quality"][index],
                    progress_weight=float(args.progress_weight),
                    progress_slack=float(args.progress_slack),
                    lateral_weight=float(args.lateral_weight),
                    lateral_tolerance=float(args.lateral_tolerance),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                loss_sum += float(loss.detach())
                batches += 1
            scheduler.step()
            val = _evaluate(model, tensors, val_tensor, args)
            row = {
                "epoch": epoch,
                "loss": round(loss_sum / max(batches, 1), 5),
                **{k: round(v, 5) for k, v in val.items()},
            }
            history.append(row)
            if val["ade"] < best_ade - 1e-6:
                best_ade = val["ade"]
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            if (
                epoch == 1
                or epoch == int(args.epochs)
                or epoch % int(args.log_every) == 0
            ):
                log(
                    f"fold{fold + 1} epoch={epoch}/{args.epochs} loss={row['loss']:.5f} "
                    f"ade={val['ade']:.4f} fde={val['fde']:.4f} "
                    f"prog={val['progress_penalty']:.4f} lat={val['lateral_penalty']:.4f} "
                    f"guard={val['guard_fraction']:.3f}"
                )
        if best_state is not None:
            model.load_state_dict(best_state)
        save_action_refiner(
            os.path.join(args.out_dir, f"fold{fold + 1}.pt"), model, model_config
        )
        summary["folds"].append(
            {
                "fold": fold + 1,
                "train_samples": int(train_index.size),
                "val_samples": int(val_index.size),
                "best_epoch": int(best_epoch),
                "best_val": history[best_epoch - 1] if best_epoch else history[-1],
                "history": history,
            }
        )
        log(
            f"fold{fold + 1} saved best_epoch={best_epoch} "
            f"ade={summary['folds'][-1]['best_val']['ade']:.4f} "
            f"guard={summary['folds'][-1]['best_val']['guard_fraction']:.3f}"
        )
    summary["elapsed"] = round(time.time() - started, 1)
    save_json(os.path.join(args.out_dir, "summary.json"), summary, config=vars(args))
    log(f"done elapsed={summary['elapsed']}s")


if __name__ == "__main__":
    main()
