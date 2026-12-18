"""Train the reliability-aware cross-modal action decoder.

Uses the cached SSM memory features and frozen SimWAM proposals.  The decoder
attends over 72 reliability-weighted latent tokens, performs two iterative
refinement stages, and learns scene/horizon trust gates.  Hard-example
weighting emphasizes scenes where the frozen baseline proposal has larger
trajectory error.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dcrm.experiments.provenance import save_json
from dcrm.injection.action_decoder import (
    CrossModalActionDecoder,
    action_decoder_loss,
    save_action_decoder,
)
from dcrm.injection.action_refiner import denormalize_action_poses_torch


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _val_metrics(model, features, base, prior, weights, target, quality):
    model.eval()
    preds = []
    targets = []
    gates = []
    with torch.no_grad():
        for start in range(0, features.shape[0], 1024):
            end = start + 1024
            out = model(
                features[start:end],
                base[start:end],
                prior[start:end],
                weights[start:end],
                quality=quality[start:end],
            )
            preds.append(
                denormalize_action_poses_torch(base[start:end].float())
                + out["effective_delta"].float()
            )
            targets.append(denormalize_action_poses_torch(target[start:end].float()))
            gates.append(out["gate_scene"].float().mean())
    pred = torch.cat(preds, dim=0)
    target_phys = torch.cat(targets, dim=0)
    distance = torch.sqrt(
        (pred[..., :2] - target_phys[..., :2]).pow(2).sum(dim=-1) + 1e-6
    )
    heading = torch.atan2(
        torch.sin(pred[..., 2] - target_phys[..., 2]),
        torch.cos(pred[..., 2] - target_phys[..., 2]),
    ).abs()
    return {
        "ade": float(distance.mean()),
        "fde": float(distance[:, -1].mean()),
        "heading": float(heading.mean()),
        "gate": float(torch.stack(gates).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--cache", default="outputs/injection/action_refiner/trainval_features.npz")
    parser.add_argument("--baseline-cache", default="outputs/injection/action_refiner/trainval_baseline_norm.npz")
    parser.add_argument("--out", default="outputs/injection/action_decoder")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hard-weight", type=float, default=0.5)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults_path = args.config
        import yaml

        config = yaml.safe_load(open(apply_defaults_path))
        for key, value in (config or {}).items():
            if hasattr(args, key):
                setattr(args, key, value)
    os.makedirs(args.out, exist_ok=True)
    data = np.load(args.cache, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    logs = data["logs"].astype(str)
    features = data["features"].astype(np.float32)
    prior_norm = data["prior_norm"].astype(np.float32)
    prior_weights = data["prior_weights"].astype(np.float32)
    target_norm = data["target_norm"].astype(np.float32)
    quality = data["quality"].astype(np.float32)
    base_cache = np.load(args.baseline_cache, allow_pickle=True)
    base_tokens = base_cache["tokens"].astype(str)
    base_values = base_cache["baseline_norm"].astype(np.float32)
    base_map = {token: base_values[index] for index, token in enumerate(base_tokens)}
    missing = [token for token in tokens if token not in base_map]
    if missing:
        raise RuntimeError(f"missing {len(missing)} baseline proposals")
    base_norm = np.stack([base_map[token] for token in tokens], axis=0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    features_t = torch.from_numpy(features).to(device)
    base_t = torch.from_numpy(base_norm).to(device)
    prior_t = torch.from_numpy(prior_norm).to(device)
    weights_t = torch.from_numpy(prior_weights).to(device)
    target_t = torch.from_numpy(target_norm).to(device)
    quality_t = torch.from_numpy(quality).to(device)
    unique_logs = sorted(set(logs.tolist()))
    rng = np.random.default_rng(int(args.seed))
    rng.shuffle(unique_logs)
    n_val = max(1, int(round(len(unique_logs) * float(args.val_fraction))))
    val_logs = set(unique_logs[:n_val])
    train_index = np.asarray(
        [i for i, log_name in enumerate(logs.tolist()) if log_name not in val_logs],
        dtype=np.int64,
    )
    val_index = np.asarray(
        [i for i, log_name in enumerate(logs.tolist()) if log_name in val_logs],
        dtype=np.int64,
    )
    log(
        f"samples={len(tokens)} train={len(train_index)} val={len(val_index)} "
        f"val_logs={len(val_logs)} device={device}"
    )
    model = CrossModalActionDecoder(
        hidden=args.hidden,
        heads=args.heads,
        horizon=args.horizon,
        dropout=args.dropout,
    ).to(device)
    model.set_normalization_from_features(features_t[torch.from_numpy(train_index).to(device)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )
    train_tensor = torch.from_numpy(train_index).to(device)
    val_tensor = torch.from_numpy(val_index).to(device)
    best_ade = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    batch_size = max(int(args.batch_size), 1)
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        permutation = torch.randperm(train_tensor.numel(), device=device)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, train_tensor.numel(), batch_size):
            index = train_tensor[permutation[start : start + batch_size]]
            out = model(
                features_t[index],
                base_t[index],
                prior_t[index],
                weights_t[index],
                quality=quality_t[index],
            )
            loss, _ = action_decoder_loss(
                out,
                base_t[index],
                target_t[index],
                hard_weight=args.hard_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += float(loss.detach())
            batches += 1
        scheduler.step()
        val = _val_metrics(
            model,
            features_t[val_tensor],
            base_t[val_tensor],
            prior_t[val_tensor],
            weights_t[val_tensor],
            target_t[val_tensor],
            quality_t[val_tensor],
        )
        row = {"epoch": epoch, "loss": round(epoch_loss / max(batches, 1), 5), **{k: round(v, 5) for k, v in val.items()}}
        history.append(row)
        if val["ade"] < best_ade - 1e-6:
            best_ade = val["ade"]
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        if epoch == 1 or epoch % 5 == 0 or epoch == int(args.epochs):
            log(
                f"epoch={epoch}/{args.epochs} loss={row['loss']:.5f} "
                f"ade={val['ade']:.5f} fde={val['fde']:.5f} "
                f"heading={val['heading']:.5f} gate={val['gate']:.4f}"
            )
    model.load_state_dict(best_state)
    model_config = {
        "feature_dim": int(model.feature_dim),
        "hidden": int(args.hidden),
        "heads": int(args.heads),
        "horizon": int(args.horizon),
        "action_dim": 3,
        "dropout": float(args.dropout),
    }
    save_action_decoder(os.path.join(args.out, "adapter.pt"), model, model_config)
    summary = {
        "samples": int(len(tokens)),
        "train_samples": int(len(train_index)),
        "val_samples": int(len(val_index)),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "best_val": history[best_epoch - 1] if history else {},
        "history": history,
        "config": vars(args),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(f"saved adapter={os.path.join(args.out, 'adapter.pt')} best_epoch={best_epoch}")


if __name__ == "__main__":
    main()
