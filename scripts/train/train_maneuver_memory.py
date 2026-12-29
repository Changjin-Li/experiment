"""Train the maneuver-aligned scene/trajectory memory encoder."""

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
from memwam.experiments.device import (
    assert_model_on_device,
    describe_device,
    resolve_device,
)
from memwam.experiments.provenance import save_json
from memwam.memflow.action.memory_dataset import (
    compute_scene_stats,
    encode_scene_embeddings,
    load_packed_trainval,
    normalize_scene_inputs,
    normalize_trajectories,
    physical_trajectory_errors,
    rule_maneuver_labels,
    scene_numeric_arrays,
)
from memwam.memflow.action.scene_memory import (
    SceneTrajectoryAligner,
    kmeans_torch,
    retrieve_topk,
    scene_trajectory_alignment_loss,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def prototype_purity(
    labels: np.ndarray, directions: np.ndarray
) -> float:
    total = 0
    correct = 0
    for cluster in np.unique(labels):
        mask = labels == cluster
        counts = np.bincount(directions[mask], minlength=3)
        total += int(mask.sum())
        correct += int(counts.max())
    return float(correct / max(total, 1))


def evaluate_split(
    model: SceneTrajectoryAligner,
    maneuver_std: np.ndarray,
    interaction_std: np.ndarray,
    route_bev: np.ndarray,
    target_std: np.ndarray,
    labels: np.ndarray,
    rows: np.ndarray,
    args,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    batch_size = max(int(args.batch_size), 1)
    with torch.no_grad():
        for offset in range(0, len(rows), batch_size):
            index = rows[offset : offset + batch_size]
            outputs = model(
                torch.from_numpy(maneuver_std[index]).to(device),
                torch.from_numpy(interaction_std[index]).to(device),
                torch.from_numpy(route_bev[index]).to(device),
                torch.from_numpy(target_std[index]).to(device),
            )
            _, metrics = scene_trajectory_alignment_loss(
                outputs,
                torch.from_numpy(target_std[index]).to(device),
                torch.from_numpy(labels[index]).long().to(device),
                temperature=float(args.temperature),
                prototype_weight=float(args.prototype_weight),
                reconstruction_weight=float(args.reconstruction_weight),
                uniformity_weight=float(args.uniformity_weight),
            )
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
            count += 1
    return {key: value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--packed_cache", default="outputs/memflow/packed_cache")
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--route_bev", default="outputs/memflow/route_bev_trainval.npz"
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument("--out", default="outputs/memflow/maneuver_memory")
    parser.add_argument("--prototype_count", type=int, default=32)
    parser.add_argument("--route_dim", type=int, default=64)
    parser.add_argument("--maneuver_dim", type=int, default=128)
    parser.add_argument("--interaction_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--prototype_weight", type=float, default=1.0)
    parser.add_argument("--reconstruction_weight", type=float, default=0.5)
    parser.add_argument("--uniformity_weight", type=float, default=0.05)
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--maneuver_similarity_weight", type=float, default=0.6)
    parser.add_argument("--route_similarity_weight", type=float, default=0.2)
    parser.add_argument("--interaction_similarity_weight", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit_batches", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=50)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "packed_cache",
        "candidates",
        "route_bev",
        "val_mask",
        "out",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = resolve_device(args.device)
    log(f"device={describe_device(device)}")
    started = time.time()
    raw = load_packed_trainval(
        args.packed_cache, args.candidates, args.route_bev, args.val_mask
    )
    tokens = raw["tokens"]
    logs = raw["logs"]
    val_flags = np.asarray(raw["val_flags"], dtype=bool)
    train_rows = np.flatnonzero(~val_flags)
    val_rows = np.flatnonzero(val_flags)
    maneuver_num, interaction_num = scene_numeric_arrays(raw)
    stats = compute_scene_stats(
        maneuver_num, interaction_num, raw["target_norm"], ~val_flags
    )
    maneuver_std, interaction_std = normalize_scene_inputs(
        maneuver_num, interaction_num, stats
    )
    target_std = normalize_trajectories(raw["target_norm"], stats)
    centers, _ = kmeans_torch(
        target_std[train_rows],
        int(args.prototype_count),
        int(args.seed),
        device,
    )
    distances = torch.cdist(
        torch.from_numpy(target_std).to(device),
        torch.from_numpy(centers).to(device),
    )
    prototype_labels = distances.argmin(dim=1).cpu().numpy().astype(np.int64)
    directions = rule_maneuver_labels(raw["target_norm"])
    log(
        f"rows={len(tokens)} train={len(train_rows)} val={len(val_rows)} "
        f"prototype_purity={prototype_purity(prototype_labels, directions):.4f}"
    )
    model = SceneTrajectoryAligner(
        maneuver_num_dim=int(maneuver_num.shape[1]),
        interaction_num_dim=int(interaction_num.shape[1]),
        route_in_channels=int(raw["route_bev"].shape[1]),
        route_dim=int(args.route_dim),
        maneuver_dim=int(args.maneuver_dim),
        interaction_dim=int(args.interaction_dim),
        trajectory_dim=int(target_std[0].size),
        hidden_dim=int(args.hidden_dim),
        prototype_count=int(args.prototype_count),
    ).to(device)
    assert_model_on_device(model, device)
    log(
        f"model params={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M "
        f"device={describe_device(device)}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_path = os.path.join(args.out, "checkpoint_best.pt")
    route_bev = raw["route_bev"]
    batch_size = max(int(args.batch_size), 1)
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        rng = np.random.default_rng(int(args.seed) + epoch)
        order = rng.permutation(train_rows)
        running: dict[str, float] = {}
        batches = 0
        for offset in range(0, len(order), batch_size):
            index = order[offset : offset + batch_size]
            if len(index) == 0:
                continue
            outputs = model(
                torch.from_numpy(maneuver_std[index]).to(device),
                torch.from_numpy(interaction_std[index]).to(device),
                torch.from_numpy(route_bev[index]).to(device),
                torch.from_numpy(target_std[index]).to(device),
            )
            loss, metrics = scene_trajectory_alignment_loss(
                outputs,
                torch.from_numpy(target_std[index]).to(device),
                torch.from_numpy(prototype_labels[index]).long().to(device),
                temperature=float(args.temperature),
                prototype_weight=float(args.prototype_weight),
                reconstruction_weight=float(args.reconstruction_weight),
                uniformity_weight=float(args.uniformity_weight),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(args.grad_clip)
            )
            optimizer.step()
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + float(value)
            batches += 1
            if int(args.log_every) > 0 and batches % int(args.log_every) == 0:
                log(
                    f"epoch={epoch} batch={batches} "
                    f"loss={running['loss'] / batches:.4f} "
                    f"align={running['align_loss'] / batches:.4f} "
                    f"proto={running['prototype_loss'] / batches:.4f}"
                )
            if int(args.limit_batches) > 0 and batches >= int(args.limit_batches):
                break
        scheduler.step()
        train_metrics = {
            key: value / max(batches, 1) for key, value in running.items()
        }
        val_metrics = evaluate_split(
            model,
            maneuver_std,
            interaction_std,
            route_bev,
            target_std,
            prototype_labels,
            val_rows,
            args,
            device,
        )
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        log(
            f"epoch={epoch}/{args.epochs} "
            f"train_loss={train_metrics.get('loss', 0.0):.4f} "
            f"val_loss={val_metrics.get('loss', 0.0):.4f} "
            f"elapsed={time.time() - started:.0f}s"
        )
        payload = {
            "model_config": model.config_dict(),
            "state_dict": model.state_dict(),
            "stats": stats,
            "epoch": epoch,
        }
        if val_metrics["loss"] < best_loss:
            best_loss = float(val_metrics["loss"])
            best_epoch = epoch
            torch.save(payload, best_path)
        if int(args.limit_batches) > 0:
            break
    torch.save(
        {
            "model_config": model.config_dict(),
            "state_dict": model.state_dict(),
            "stats": stats,
            "epoch": history[-1]["epoch"] if history else 0,
        },
        os.path.join(args.out, "checkpoint_last.pt"),
    )
    # Build the train-only memory bank from the best encoder.
    payload = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    embeddings = encode_scene_embeddings(
        model,
        maneuver_num,
        interaction_num,
        route_bev,
        stats,
        device=str(device),
    )
    residual_norm = (
        np.asarray(raw["target_norm"], dtype=np.float32)
        - np.asarray(raw["anchor_norm"], dtype=np.float32)
    ).astype(np.float32)
    np.savez(
        os.path.join(args.out, "memory_bank.npz"),
        tokens=np.asarray(tokens),
        logs=np.asarray(logs),
        val_flags=val_flags,
        prototype_labels=prototype_labels,
        anchor_norm=np.asarray(raw["anchor_norm"], dtype=np.float32),
        target_norm=np.asarray(raw["target_norm"], dtype=np.float32),
        residual_norm=residual_norm,
        emb_maneuver=embeddings["maneuver"],
        emb_route=embeddings["route"],
        emb_interaction=embeddings["interaction"],
    )
    bank_rows = train_rows
    query = {
        key: embeddings[key][val_rows]
        for key in ("maneuver", "route", "interaction")
    }
    bank = {
        "maneuver": embeddings["maneuver"][bank_rows],
        "route": embeddings["route"][bank_rows],
        "interaction": embeddings["interaction"][bank_rows],
    }
    retrieval = retrieve_topk(
        query,
        bank,
        weights=(
            float(args.maneuver_similarity_weight),
            float(args.route_similarity_weight),
            float(args.interaction_similarity_weight),
        ),
        top_k=int(args.retrieval_top_k),
        temperature=float(args.retrieval_temperature),
        device=str(device),
    )
    weights = retrieval["weights"]
    retrieved = residual_norm[bank_rows][retrieval["indices"]]
    weighted_residual = (weights[:, :, None, None] * retrieved).sum(axis=1)
    prior_norm = (
        np.asarray(raw["anchor_norm"], dtype=np.float32)[val_rows]
        + weighted_residual
    )
    target_val = np.asarray(raw["target_norm"], dtype=np.float32)[val_rows]
    anchor_val = np.asarray(raw["anchor_norm"], dtype=np.float32)[val_rows]
    prior_metrics = physical_trajectory_errors(prior_norm, target_val)
    anchor_metrics = physical_trajectory_errors(anchor_val, target_val)
    val_directions = directions[val_rows]
    top1_directions = directions[bank_rows][retrieval["indices"][:, 0]]
    direction_accuracy = {
        "overall": float((val_directions == top1_directions).mean()),
    }
    for label, name in ((0, "straight"), (1, "left"), (2, "right")):
        mask = val_directions == label
        direction_accuracy[name] = (
            float((top1_directions[mask] == label).mean())
            if mask.any()
            else 0.0
        )
    summary = {
        "rows": len(tokens),
        "train_rows": int(len(train_rows)),
        "val_rows": int(len(val_rows)),
        "best_epoch": int(best_epoch),
        "best_val_loss": best_loss,
        "prototype_purity": prototype_purity(
            prototype_labels, directions
        ),
        "retrieval_top1_direction_accuracy": direction_accuracy,
        "retrieval_prior_val": prior_metrics,
        "anchor_val": anchor_metrics,
        "model_config": model.config_dict(),
        "history": history,
        "elapsed": round(time.time() - started, 1),
    }
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    log(
        f"done best_epoch={best_epoch} val_loss={best_loss:.4f} "
        f"prior_ade={prior_metrics['ade']:.4f} "
        f"anchor_ade={anchor_metrics['ade']:.4f} "
        f"top1_direction_acc={direction_accuracy['overall']:.4f}"
    )


if __name__ == "__main__":
    main()
