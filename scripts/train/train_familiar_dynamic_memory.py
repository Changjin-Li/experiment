"""Train the familiarity-calibrated dynamic memory action policy."""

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
from memwam.memflow.data import load_packed_records
from memwam.memflow.action.familiar_dynamic_memory import (
    FamiliarDynamicMemoryPolicy,
    familiar_dynamic_memory_loss,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def build_scene_features(
    proprio: np.ndarray,
    context: np.ndarray,
    quality: np.ndarray,
    prior_weights: np.ndarray,
) -> np.ndarray:
    """Leak-free scene metadata: current ego state, retrieval context, quality."""
    prior_mean = np.asarray(prior_weights, dtype=np.float32).mean(
        axis=-1, keepdims=True
    )
    return np.concatenate(
        [
            np.nan_to_num(proprio.astype(np.float32)),
            np.nan_to_num(context.astype(np.float32)),
            np.nan_to_num(quality.astype(np.float32))[:, None],
            np.nan_to_num(prior_mean),
        ],
        axis=-1,
    ).astype(np.float32)


def load_trainval_arrays(args) -> dict[str, object]:
    records = load_packed_records(args.packed_cache)
    tokens = [str(record["token"]) for record in records]
    baseline = np.load(args.baseline, allow_pickle=True)
    baseline_tokens = [str(token) for token in baseline["tokens"].tolist()]
    baseline_map = {token: index for index, token in enumerate(baseline_tokens)}
    baseline_norm = np.asarray(baseline["baseline_norm"], dtype=np.float32)
    candidate_payload = np.load(args.candidates, allow_pickle=True)
    if "tokens" in candidate_payload.files:
        candidate_tokens = [
            str(token) for token in candidate_payload["tokens"].tolist()
        ]
        if candidate_tokens != tokens:
            raise ValueError("candidate tokens do not match packed records")
    matched_rows = np.asarray(
        [index for index, token in enumerate(tokens) if token in baseline_map],
        dtype=np.int64,
    )
    baseline_rows = np.asarray(
        [baseline_map[tokens[index]] for index in matched_rows], dtype=np.int64
    )
    static_payload = np.load(args.static_features, allow_pickle=True)
    static_tokens = [
        str(token) for token in static_payload["tokens"].tolist()
    ]
    static_map = {token: index for index, token in enumerate(static_tokens)}
    missing_static = [
        tokens[index] for index in matched_rows if tokens[index] not in static_map
    ]
    if missing_static:
        raise KeyError(
            f"static features missing {len(missing_static)} tokens, "
            f"first={missing_static[0]}"
        )
    static_rows = np.asarray(
        [static_map[tokens[index]] for index in matched_rows], dtype=np.int64
    )
    static_features = np.asarray(
        static_payload["features"][static_rows], dtype=np.float16
    )
    packed_dir = os.path.abspath(args.packed_cache)
    target_norm = np.asarray(
        np.load(os.path.join(packed_dir, "action_target.npy"), mmap_mode="r")
    )[matched_rows].astype(np.float32)
    proprio = np.asarray(
        np.load(os.path.join(packed_dir, "proprio.npy"), mmap_mode="r")
    )[matched_rows].astype(np.float32)
    context = np.asarray(
        np.load(os.path.join(packed_dir, "context.npy"), mmap_mode="r")
    )[matched_rows].astype(np.float32)
    quality = np.asarray(
        np.load(os.path.join(packed_dir, "action_quality.npy"), mmap_mode="r")
    )[matched_rows].astype(np.float32)
    prior_weights = np.asarray(
        np.load(os.path.join(packed_dir, "action_prior_weights.npy"), mmap_mode="r")
    )[matched_rows].astype(np.float32)
    scene = build_scene_features(proprio, context, quality, prior_weights)
    val_mask = np.load(args.val_mask).astype(bool)
    val_flags = val_mask[matched_rows]
    log(
        f"matched rows={len(matched_rows)} train={int((~val_flags).sum())} "
        f"val={int(val_flags.sum())}"
    )
    return {
        "tokens": [tokens[index] for index in matched_rows],
        "base_norm": baseline_norm[baseline_rows],
        "target_norm": target_norm,
        "query_history": np.asarray(
            candidate_payload["query_history"], dtype=np.float32
        )[matched_rows],
        "query_anchor": np.asarray(
            candidate_payload["query_anchor"], dtype=np.float32
        )[matched_rows],
        "cand_history": np.asarray(
            candidate_payload["cand_history"], dtype=np.float32
        )[matched_rows],
        "cand_residual": np.asarray(
            candidate_payload["cand_residual"], dtype=np.float32
        )[matched_rows],
        "cand_valid": np.asarray(candidate_payload["cand_valid"], dtype=bool)[
            matched_rows
        ],
        "scene_features": scene,
        "static_features": static_features,
        "val_flags": val_flags,
    }


def slice_batch(
    arrays: dict[str, torch.Tensor], index: torch.Tensor
) -> dict[str, torch.Tensor]:
    return {key: value[index] for key, value in arrays.items()}


def run_epoch(
    model: FamiliarDynamicMemoryPolicy,
    arrays: dict[str, torch.Tensor],
    rows: np.ndarray,
    args,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    epoch: int = 0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    indices = np.arange(len(rows))
    if training:
        rng = np.random.default_rng(int(args.seed) + int(epoch))
        rng.shuffle(indices)
    totals: dict[str, float] = {}
    count = 0
    weights = {
        "route_weight": float(args.route_weight),
        "candidate_weight": float(args.candidate_weight),
        "gate_weight": float(args.gate_weight),
    }
    steps = 0
    for offset in range(0, len(indices), int(args.batch_size)):
        batch_rows = rows[indices[offset : offset + int(args.batch_size)]]
        if len(batch_rows) == 0:
            continue
        batch_index = torch.from_numpy(batch_rows.astype(np.int64)).to(device)
        batch = slice_batch(arrays, batch_index)
        with torch.set_grad_enabled(training):
            outputs = model(
                base_norm=batch["base_norm"],
                query_history=batch["query_history"],
                query_anchor=batch["query_anchor"],
                cand_history=batch["cand_history"],
                cand_residual=batch["cand_residual"],
                cand_valid=batch["cand_valid"],
                scene_features=batch["scene_features"],
                static_features=batch["static_features"],
            )
            loss, metrics, _ = familiar_dynamic_memory_loss(
                outputs,
                base_norm=batch["base_norm"],
                target_norm=batch["target_norm"],
                query_anchor=batch["query_anchor"],
                cand_residual=batch["cand_residual"],
                cand_valid=batch["cand_valid"],
                route_tau=float(args.route_tau),
                candidate_tau=float(args.candidate_tau),
                familiarity_tau=float(args.familiarity_tau),
                weights=weights,
            )
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(args.grad_clip)
            )
            optimizer.step()
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value)
        count += 1
        steps += 1
        if training and (
            steps % int(args.log_every) == 0 or int(args.log_every) <= 0
        ):
            log(
                f"step={steps} loss={totals['loss'] / count:.5f} "
                f"ade={totals['ade'] / count:.4f} "
                f"base_ade={totals['base_ade'] / count:.4f} "
                f"gate={totals['gate_mean'] / count:.3f}"
            )
        if int(args.limit_batches) > 0 and steps >= int(args.limit_batches):
            break
    return {name: value / max(count, 1) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--packed_cache", default="outputs/memflow/packed_cache"
    )
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--static_features",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--out", default="outputs/memflow/familiar_dynamic_memory"
    )
    parser.add_argument("--hypotheses", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--residual_bounds", default="2.0,1.5,0.2")
    parser.add_argument("--gate_init_bias", type=float, default=0.0)
    parser.add_argument("--route_tau", type=float, default=0.2)
    parser.add_argument("--candidate_tau", type=float, default=0.25)
    parser.add_argument("--familiarity_tau", type=float, default=0.25)
    parser.add_argument("--route_weight", type=float, default=0.5)
    parser.add_argument("--candidate_weight", type=float, default=0.5)
    parser.add_argument("--gate_weight", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.0004)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit_batches", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=20)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "packed_cache",
        "candidates",
        "baseline",
        "static_features",
        "val_mask",
        "out",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    started = time.time()
    data = load_trainval_arrays(args)
    val_flags = data["val_flags"]
    train_rows = np.flatnonzero(~val_flags)
    val_rows = np.flatnonzero(val_flags)
    static_values = data["static_features"].astype(np.float32)
    static_mean = torch.from_numpy(static_values[train_rows].mean(axis=0))
    static_std = torch.from_numpy(
        static_values[train_rows].std(axis=0)
    ).clamp_min(1e-3)
    del static_values
    arrays: dict[str, torch.Tensor] = {}
    for name, value in data.items():
        if name in ("tokens", "val_flags"):
            continue
        arrays[name] = torch.from_numpy(
            np.ascontiguousarray(value)
        ).to(device)
    model = FamiliarDynamicMemoryPolicy(
        horizon=int(arrays["base_norm"].shape[1]),
        action_dim=int(arrays["base_norm"].shape[2]),
        candidate_count=int(arrays["cand_history"].shape[1]),
        history_dim=int(arrays["query_history"].shape[1]),
        scene_dim=int(arrays["scene_features"].shape[1]),
        static_dim=int(arrays["static_features"].shape[1]),
        hypotheses=int(args.hypotheses),
        d_model=int(args.d_model),
        heads=int(args.heads),
        layers=int(args.layers),
        dropout=float(args.dropout),
        residual_bounds=str(args.residual_bounds),
        gate_init_bias=float(args.gate_init_bias),
        route_tau=float(args.route_tau),
        candidate_tau=float(args.candidate_tau),
        familiarity_tau=float(args.familiarity_tau),
    ).to(device)
    model.set_static_normalization(static_mean, static_std)
    log(f"model params={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )
    history = []
    best_composite = float("inf")
    best_epoch = 0
    best_val: dict[str, float] = {}
    for epoch in range(1, int(args.epochs) + 1):
        epoch_started = time.time()
        train_metrics = run_epoch(
            model, arrays, train_rows, args, device, optimizer, epoch=epoch
        )
        scheduler.step()
        with torch.no_grad():
            val_metrics = run_epoch(model, arrays, val_rows, args, device, None)
        composite = (
            val_metrics.get("ade", float("inf"))
            + 0.5 * val_metrics.get("fde", 0.0)
            + 0.5 * val_metrics.get("heading", 0.0)
        )
        history.append(
            {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        )
        log(
            f"epoch={epoch}/{args.epochs} "
            f"train_loss={train_metrics.get('loss', 0):.5f} "
            f"val_ade={val_metrics.get('ade', 0):.4f} "
            f"val_base_ade={val_metrics.get('base_ade', 0):.4f} "
            f"val_fde={val_metrics.get('fde', 0):.4f} "
            f"val_gate={val_metrics.get('gate_mean', 0):.3f} "
            f"elapsed={time.time() - epoch_started:.1f}s"
        )
        if composite < best_composite:
            best_composite = composite
            best_epoch = epoch
            best_val = dict(val_metrics)
            model.save(os.path.join(args.out, "checkpoint_best.pt"))
        model.save(os.path.join(args.out, "checkpoint_last.pt"))
        if int(args.limit_batches) > 0:
            break
    summary = {
        "best_epoch": best_epoch,
        "best_val": best_val,
        "best_composite": best_composite,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "model_config": model.config(),
        "params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "elapsed": round(time.time() - started, 1),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(
        f"done best_epoch={best_epoch} val_ade={best_val.get('ade', 0):.4f} "
        f"base_ade={best_val.get('base_ade', 0):.4f} "
        f"gate={best_val.get('gate_mean', 0):.3f}"
    )


if __name__ == "__main__":
    main()
