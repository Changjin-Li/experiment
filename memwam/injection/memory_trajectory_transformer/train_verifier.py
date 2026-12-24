"""Train the memory-conditioned structured counterfactual PDM verifier."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.memory_trajectory_transformer.data import (
    DEFAULT_TRAINVAL_BASE,
    DEFAULT_TRAINVAL_FEATURES,
    load_trainval_tokens,
)
from memwam.injection.memory_trajectory_transformer.model import (
    MemoryTrajectoryTransformer,
)
from memwam.injection.memory_trajectory_transformer.verifier import (
    METRIC_KEYS,
    StructuredListwiseVerifier,
    structured_verifier_loss,
)

DEFAULT_GENERATOR = (
    "outputs/memwam/memory_trajectory_transformer/stage_a_refined/checkpoint_best.pt"
)
MARGINS = (
    -0.01,
    -0.005,
    0.0,
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.0125,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def compute_memory_tokens(
    generator: MemoryTrajectoryTransformer,
    token_order,
    tensors: dict,
    device: torch.device,
    batch_size: int = 128,
) -> dict:
    """Align raw memory inputs and generator memory tokens to ``token_order``."""
    index_of = {token: index for index, token in enumerate(tensors["tokens"])}
    missing = [token for token in token_order if token not in index_of]
    if missing:
        raise KeyError(f"missing generator features for {len(missing)} tokens")
    indices = torch.tensor(
        [index_of[token] for token in token_order], dtype=torch.long
    )
    raw = {
        "video_tokens": tensors["video_tokens"][indices].to(device),
        "meta_features": tensors["meta_features"][indices].to(device),
        "prior_tokens": tensors["prior_tokens"][indices].to(device),
        "reliability_stats": tensors["reliability_stats"][indices].to(device),
    }
    chunks = []
    with torch.no_grad():
        for start in range(0, len(token_order), batch_size):
            end = min(start + batch_size, len(token_order))
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                memory = generator.memory_tokens_from_inputs(
                    raw["video_tokens"][start:end],
                    raw["meta_features"][start:end],
                    raw["prior_tokens"][start:end],
                    raw["reliability_stats"][start:end],
                )
            chunks.append(memory.float())
    raw["memory_tokens"] = torch.cat(chunks, dim=0)
    return raw


def policy_sweep(pred: torch.Tensor, target: torch.Tensor):
    """Select margin on predicted PDM gains; returns best and full sweep."""
    base_true = target[:, 0]
    oracle_true = target.max(dim=1).values
    best_option = pred.argmax(dim=1)
    greedy_true = torch.gather(target, 1, best_option.unsqueeze(1)).squeeze(1)
    pred_best = pred.max(dim=1).values
    pred_base = pred[:, 0]
    best_margin = 0.0
    best_policy = float(base_true.mean().item())
    best_accepted = 0
    sweep = {}
    rows = torch.arange(target.shape[0], device=target.device)
    for margin in MARGINS:
        accept = (best_option > 0) & ((pred_best - pred_base) > float(margin))
        cand_true = torch.gather(
            target, 1, best_option.clamp_min(0).unsqueeze(1)
        ).squeeze(1)
        policy = torch.where(accept, cand_true, base_true)
        mean_pdms = float(policy.mean().item())
        sweep[str(margin)] = {
            "policy_pdms": mean_pdms,
            "accepted": int(accept.sum().item()),
        }
        if mean_pdms > best_policy + 1e-12:
            best_policy = mean_pdms
            best_margin = float(margin)
            best_accepted = int(accept.sum().item())
    metrics = {
        "base_pdms": float(base_true.mean().item()),
        "oracle_pdms": float(oracle_true.mean().item()),
        "greedy_pdms": float(greedy_true.mean().item()),
        "policy_pdms": best_policy,
        "margin": best_margin,
        "accepted": best_accepted,
        "mae": float((pred - target).abs().mean().item()),
        "corr": float(
            torch.corrcoef(torch.stack([pred.flatten(), target.flatten()]))[0, 1].item()
        ),
    }
    return metrics, sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--data",
        default=(
            "outputs/memwam/memory_trajectory_transformer/"
            "verifier_data_refined/verifier_data.npz"
        ),
    )
    parser.add_argument(
        "--out",
        default="outputs/memwam/memory_trajectory_transformer/verifier_structured_refined",
    )
    parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    parser.add_argument("--features", default=DEFAULT_TRAINVAL_FEATURES)
    parser.add_argument("--base", default=DEFAULT_TRAINVAL_BASE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-log-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--ffn-dim", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--decoder-blocks", type=int, default=3)
    parser.add_argument("--waypoint-hidden", type=int, default=128)
    parser.add_argument("--waypoint-layers", type=int, default=1)
    parser.add_argument("--memory-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--rank-temperature", type=float, default=0.01)
    parser.add_argument("--rank-weight", type=float, default=0.5)
    parser.add_argument("--center-weight", type=float, default=1.0)
    parser.add_argument("--pairwise-weight", type=float, default=0.5)
    parser.add_argument("--pairwise-margin", type=float, default=0.003)
    parser.add_argument("--improvement-weight", type=float, default=0.2)
    parser.add_argument("--improvement-margin", type=float, default=0.003)
    parser.add_argument("--ep-weight", type=float, default=0.2)
    parser.add_argument("--nc-weight", type=float, default=0.1)
    parser.add_argument("--dac-weight", type=float, default=0.1)
    parser.add_argument("--ttc-weight", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("data", "out", "generator", "features", "base"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    # The server has a small CPU quota relative to its reported core count;
    # default torch threads thrash and make tiny-batch steps far slower.
    torch.set_num_threads(1)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    with np.load(args.data, allow_pickle=True) as data:
        tokens = data["tokens"].astype(str).tolist()
        logs = data["logs"].astype(str).tolist()
        base_phys = torch.from_numpy(data["base_phys"].astype(np.float32))
        candidates = torch.from_numpy(data["candidates"].astype(np.float32))
        mode_logits = torch.from_numpy(data["mode_logits"].astype(np.float32))
        reliability_gate = torch.from_numpy(data["reliability_gate"].astype(np.float32))
        logvar = torch.from_numpy(data["logvar"].astype(np.float32))
        option_scores = torch.from_numpy(data["option_scores"].astype(np.float32))
    num_samples = option_scores.shape[0]
    log(f"samples={num_samples} options={option_scores.shape[1]} logs={len(set(logs))}")
    started = time.time()
    generator_payload = torch.load(args.generator, map_location=device)
    generator = MemoryTrajectoryTransformer(**generator_payload["config"]).to(device)
    generator.load_state_dict(generator_payload["model_state"])
    generator.eval()
    tensors = load_trainval_tokens(features_path=args.features, base_path=args.base)
    raw_memory = compute_memory_tokens(
        generator, tokens, tensors, device, batch_size=128
    )
    del generator, tensors
    video_tokens = raw_memory["video_tokens"]
    meta_features = raw_memory["meta_features"]
    prior_tokens = raw_memory["prior_tokens"]
    reliability_stats = raw_memory["reliability_stats"]
    memory_tokens = raw_memory["memory_tokens"]
    log(
        f"memory tokens={tuple(memory_tokens.shape)} "
        f"elapsed={time.time() - started:.1f}s"
    )
    base_phys = base_phys.to(device)
    candidates = candidates.to(device)
    mode_logits = mode_logits.to(device)
    reliability_gate = reliability_gate.to(device)
    logvar = logvar.to(device)
    option_scores = option_scores.to(device)

    unique_logs = sorted(set(logs))
    rng = np.random.default_rng(int(args.seed))
    shuffled = list(unique_logs)
    rng.shuffle(shuffled)
    val_count = max(1, int(math.ceil(len(shuffled) * float(args.val_log_fraction))))
    val_logs = set(shuffled[:val_count])
    train_indices = torch.tensor(
        [index for index, log in enumerate(logs) if log not in val_logs],
        dtype=torch.long,
        device=device,
    )
    val_indices = torch.tensor(
        [index for index, log in enumerate(logs) if log in val_logs],
        dtype=torch.long,
        device=device,
    )
    log(f"train={train_indices.numel()} val={val_indices.numel()}")
    model = StructuredListwiseVerifier(
        hidden_dim=int(args.hidden_dim),
        ffn_dim=int(args.ffn_dim),
        heads=int(args.heads),
        decoder_blocks=int(args.decoder_blocks),
        waypoint_hidden=int(args.waypoint_hidden),
        waypoint_layers=int(args.waypoint_layers),
        memory_dim=int(args.memory_dim),
        dropout=float(args.dropout),
    ).to(device)
    log(
        f"verifier params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )

    def forward_batch(indices):
        return model(
            base_phys[indices],
            candidates[indices],
            mode_logits[indices],
            reliability_gate[indices],
            logvar[indices],
            video_tokens[indices],
            meta_features[indices],
            prior_tokens[indices],
            reliability_stats[indices],
            memory_tokens[indices],
        )

    batch_size = max(int(args.batch_size), 1)
    best_score = -1.0
    best_metrics = {}
    history = []
    for epoch in range(int(args.epochs)):
        model.train()
        order = train_indices[torch.randperm(train_indices.numel(), device=device)]
        total_loss = 0.0
        parts = {}
        batches = 0
        for start in range(0, order.numel(), batch_size):
            batch_idx = order[start : start + batch_size]
            outputs = forward_batch(batch_idx)
            loss_parts = structured_verifier_loss(
                outputs,
                option_scores[batch_idx],
                rank_temperature=float(args.rank_temperature),
                rank_weight=float(args.rank_weight),
                center_weight=float(args.center_weight),
                pairwise_weight=float(args.pairwise_weight),
                pairwise_margin=float(args.pairwise_margin),
                improvement_weight=float(args.improvement_weight),
                improvement_margin=float(args.improvement_margin),
                ep_weight=float(args.ep_weight),
                nc_weight=float(args.nc_weight),
                dac_weight=float(args.dac_weight),
                ttc_weight=float(args.ttc_weight),
            )
            loss = loss_parts["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            for key, value in loss_parts.items():
                if key == "loss":
                    continue
                parts[key] = parts.get(key, 0.0) + float(value.item())
            batches += 1
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_outputs = forward_batch(val_indices)
            val_pred = val_outputs["pdms"]
            val_target = option_scores[val_indices][..., 0]
            metrics, sweep = policy_sweep(val_pred, val_target)
        if metrics["policy_pdms"] > best_score:
            best_score = metrics["policy_pdms"]
            best_metrics = dict(metrics)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": model.config(),
                    "args": vars(args),
                    "epoch": epoch + 1,
                    "val_policy_pdms": best_score,
                    "margin": metrics["margin"],
                    "val_metrics": metrics,
                    "margin_sweep": sweep,
                },
                os.path.join(args.out, "verifier_best.pt"),
            )
        if (epoch + 1) % max(int(args.log_every), 1) == 0 or epoch + 1 == int(args.epochs):
            record = {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(batches, 1),
                **{f"train_{key}": value / max(batches, 1) for key, value in parts.items()},
                **metrics,
                "elapsed": time.time() - started,
            }
            history.append(record)
            log(
                f"epoch={epoch + 1} loss={record['train_loss']:.4f} "
                f"pdms_mse={record['train_pdms_mse']:.4f} "
                f"val_base={metrics['base_pdms']:.5f} "
                f"val_oracle={metrics['oracle_pdms']:.5f} "
                f"val_greedy={metrics['greedy_pdms']:.5f} "
                f"val_policy={metrics['policy_pdms']:.5f} "
                f"margin={metrics['margin']} accepted={metrics['accepted']} "
                f"mae={metrics['mae']:.4f} corr={metrics['corr']:.4f} "
                f"elapsed={time.time() - started:.0f}s"
            )
    save_json(
        os.path.join(args.out, "summary.json"),
        {
            "best_val_policy_pdms": best_score,
            "best_val_metrics": best_metrics,
            "history": history,
            "elapsed": time.time() - started,
        },
        config=vars(args),
    )
    log(f"done best_val_policy={best_score:.5f} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
