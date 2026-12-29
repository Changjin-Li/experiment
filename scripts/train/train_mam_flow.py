"""Train the memory-initialized maneuver action flow generator."""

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
from memwam.memflow.action.mam_flow import (
    MAMFlowGenerator,
    mam_flow_loss,
    sample_mam_flow,
)
from memwam.memflow.action.memory_dataset import (
    build_generator_context,
    build_retrieval_prior,
    load_aligner_with_stats,
    load_baseline_norm,
    load_packed_trainval,
    load_pdm_base_labels,
    physical_trajectory_errors,
    reorder_rows,
    scene_numeric_arrays,
)
from memwam.memflow.action.scene_memory import retrieve_topk


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def flow_batch_loss(
    model: MAMFlowGenerator,
    context: torch.Tensor,
    memory: torch.Tensor,
    prior: torch.Tensor,
    target_residual: torch.Tensor,
    *,
    velocity_weight: float,
    x0_weight: float,
    memory_dropout: float = 0.0,
    prior_dropout: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch = int(target_residual.shape[0])
    device = target_residual.device
    if float(memory_dropout) > 0.0:
        keep = (
            torch.rand(batch, 1, 1, device=device)
            >= float(memory_dropout)
        ).float()
        memory = memory * keep
    if float(prior_dropout) > 0.0:
        keep_prior = (
            torch.rand(batch, 1, device=device) >= float(prior_dropout)
        ).float()
        prior = prior * keep_prior
    timesteps = torch.rand(batch, device=device, dtype=torch.float32)
    noise = torch.randn_like(target_residual)
    state = (
        (1.0 - timesteps[:, None]) * target_residual
        + timesteps[:, None] * noise
    )
    outputs = model(
        state, timesteps, context, memory, prior
    )
    return mam_flow_loss(
        outputs,
        target_residual,
        noise,
        velocity_weight=velocity_weight,
        x0_weight=x0_weight,
    )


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
    parser.add_argument(
        "--baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--pdm_labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument(
        "--encoder_checkpoint",
        default="outputs/memflow/maneuver_memory/checkpoint_best.pt",
    )
    parser.add_argument(
        "--memory_bank",
        default="outputs/memflow/maneuver_memory/memory_bank.npz",
    )
    parser.add_argument("--out", default="outputs/memflow/mam_flow")
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--maneuver_similarity_weight", type=float, default=0.6)
    parser.add_argument("--route_similarity_weight", type=float, default=0.2)
    parser.add_argument("--interaction_similarity_weight", type=float, default=0.2)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--time_dim", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--velocity_weight", type=float, default=1.0)
    parser.add_argument("--x0_weight", type=float, default=0.5)
    parser.add_argument("--memory_dropout", type=float, default=0.2)
    parser.add_argument("--prior_dropout", type=float, default=0.1)
    parser.add_argument("--init_t0", type=float, default=0.5)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--residual_scale", type=float, default=0.6)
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
        "baseline",
        "pdm_labels",
        "encoder_checkpoint",
        "memory_bank",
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
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(item) for item in raw["logs"]]
    val_flags = np.asarray(raw["val_flags"], dtype=bool)
    aligner, stats = load_aligner_with_stats(
        args.encoder_checkpoint, device
    )
    del aligner
    maneuver_num, interaction_num = scene_numeric_arrays(raw)
    bank_payload = np.load(args.memory_bank, allow_pickle=True)
    bank_tokens = [str(token) for token in bank_payload["tokens"].tolist()]
    bank_rows = reorder_rows(bank_tokens, tokens)
    embeddings = {
        "maneuver": np.asarray(
            bank_payload["emb_maneuver"][bank_rows], dtype=np.float32
        ),
        "route": np.asarray(
            bank_payload["emb_route"][bank_rows], dtype=np.float32
        ),
        "interaction": np.asarray(
            bank_payload["emb_interaction"][bank_rows], dtype=np.float32
        ),
    }
    residual_norm = np.asarray(
        bank_payload["residual_norm"][bank_rows], dtype=np.float32
    )
    baseline = load_baseline_norm(args.baseline)
    baseline_norm = np.zeros(
        (len(tokens),) + residual_norm.shape[1:], dtype=np.float32
    )
    has_baseline = np.zeros(len(tokens), dtype=bool)
    for row, token in enumerate(tokens):
        source = baseline["index"].get(token)
        if source is None:
            continue
        baseline_norm[row] = baseline["baseline_norm"][source]
        has_baseline[row] = True
    pdm_base = load_pdm_base_labels(args.pdm_labels)
    finite_pdm = np.zeros(len(tokens), dtype=bool)
    for row, token in enumerate(tokens):
        source = pdm_base["index"].get(token)
        if source is not None and np.isfinite(
            pdm_base["metrics"]["pdms"][source]
        ):
            finite_pdm[row] = True
    usable_rows = np.flatnonzero(has_baseline & finite_pdm)
    train_mask = ~val_flags[usable_rows]
    val_mask = val_flags[usable_rows]
    log(
        f"usable rows={len(usable_rows)} train={int(train_mask.sum())} "
        f"val={int(val_mask.sum())}"
    )
    bank_indices = np.flatnonzero(~val_flags)
    query_embeddings = {
        key: embeddings[key][usable_rows]
        for key in ("maneuver", "route", "interaction")
    }
    memory_embeddings = {
        key: embeddings[key][bank_indices]
        for key in ("maneuver", "route", "interaction")
    }
    retrieval = retrieve_topk(
        query_embeddings,
        memory_embeddings,
        weights=(
            float(args.maneuver_similarity_weight),
            float(args.route_similarity_weight),
            float(args.interaction_similarity_weight),
        ),
        top_k=int(args.retrieval_top_k),
        temperature=float(args.retrieval_temperature),
        query_logs=[logs[row] for row in usable_rows],
        bank_logs=[logs[row] for row in bank_indices],
        device=str(device),
    )
    prior = build_retrieval_prior(
        retrieval,
        residual_norm[bank_indices],
        np.asarray(raw["anchor_norm"], dtype=np.float32)[usable_rows],
        baseline_norm[usable_rows],
    )
    context = build_generator_context(
        {key: values for key, values in query_embeddings.items()},
        maneuver_num[usable_rows],
        interaction_num[usable_rows],
        stats,
        np.asarray(raw["anchor_norm"], dtype=np.float32)[usable_rows],
        baseline_norm[usable_rows],
        prior["retrieval_stats"],
    )
    target_norm = np.asarray(raw["target_norm"], dtype=np.float32)[usable_rows]
    target_residual = (
        target_norm - baseline_norm[usable_rows]
    ).astype(np.float32)
    prior_norm = np.asarray(prior["prior_norm"], dtype=np.float32)
    np.savez(
        os.path.join(args.out, "trainval_generator_features.npz"),
        rows=usable_rows,
        tokens=np.asarray([tokens[row] for row in usable_rows]),
        logs=np.asarray([logs[row] for row in usable_rows]),
        val_flags=val_mask,
        context=context,
        memory_tokens=prior["memory_tokens"],
        prior_resid=prior["prior_resid"],
        prior_norm=prior_norm,
        base_norm=baseline_norm[usable_rows],
        target_norm=target_norm,
        target_residual=target_residual,
        anchor_norm=np.asarray(raw["anchor_norm"], dtype=np.float32)[usable_rows],
        retrieval_stats=prior["retrieval_stats"],
        retrieval_indices=retrieval["indices"],
        retrieval_scores=retrieval["scores"],
        retrieval_weights=retrieval["weights"],
    )
    prior_metrics = physical_trajectory_errors(prior_norm, target_norm)
    base_metrics = physical_trajectory_errors(
        baseline_norm[usable_rows], target_norm
    )
    log(
        f"prior_ade={prior_metrics['ade']:.4f} "
        f"base_ade={base_metrics['ade']:.4f}"
    )
    context_tensor = torch.from_numpy(context).to(device)
    memory_tensor = torch.from_numpy(
        prior["memory_tokens"]
    ).to(device)
    prior_tensor = torch.from_numpy(
        prior["prior_resid"].reshape(len(usable_rows), -1)
    ).to(device)
    target_tensor = torch.from_numpy(
        target_residual.reshape(len(usable_rows), -1)
    ).to(device)
    base_tensor = torch.from_numpy(
        baseline_norm[usable_rows].reshape(len(usable_rows), -1)
    ).to(device)
    train_positions = np.flatnonzero(train_mask)
    val_positions = np.flatnonzero(val_mask)
    model = MAMFlowGenerator(
        context_dim=int(context.shape[1]),
        memory_dim=int(prior["memory_tokens"].shape[-1]),
        trajectory_dim=int(target_residual.reshape(len(usable_rows), -1).shape[1]),
        d_model=int(args.d_model),
        heads=int(args.heads),
        layers=int(args.layers),
        dropout=float(args.dropout),
        time_dim=int(args.time_dim),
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
    batch_size = max(int(args.batch_size), 1)
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        rng = np.random.default_rng(int(args.seed) + epoch)
        order = rng.permutation(train_positions)
        running: dict[str, float] = {}
        batches = 0
        for offset in range(0, len(order), batch_size):
            index = torch.from_numpy(
                order[offset : offset + batch_size].astype(np.int64)
            ).to(device)
            loss, metrics = flow_batch_loss(
                model,
                context_tensor[index],
                memory_tensor[index],
                prior_tensor[index],
                target_tensor[index],
                velocity_weight=float(args.velocity_weight),
                x0_weight=float(args.x0_weight),
                memory_dropout=float(args.memory_dropout),
                prior_dropout=float(args.prior_dropout),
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
                    f"loss={running['loss'] / batches:.5f} "
                    f"velocity={running['velocity_loss'] / batches:.5f} "
                    f"x0={running['x0_loss'] / batches:.5f}"
                )
            if int(args.limit_batches) > 0 and batches >= int(args.limit_batches):
                break
        scheduler.step()
        val_loss = 0.0
        val_batches = 0
        model.eval()
        with torch.no_grad():
            for offset in range(0, len(val_positions), batch_size):
                index = torch.from_numpy(
                    val_positions[offset : offset + batch_size].astype(np.int64)
                ).to(device)
                loss, _ = flow_batch_loss(
                    model,
                    context_tensor[index],
                    memory_tensor[index],
                    prior_tensor[index],
                    target_tensor[index],
                    velocity_weight=float(args.velocity_weight),
                    x0_weight=float(args.x0_weight),
                )
                val_loss += float(loss)
                val_batches += 1
            val_index = torch.from_numpy(val_positions.astype(np.int64)).to(device)
            torch.manual_seed(int(args.seed))
            sampled = sample_mam_flow(
                model,
                context_tensor[val_index],
                memory_tensor[val_index],
                prior_tensor[val_index],
                steps=int(args.sample_steps),
                init_t0=float(args.init_t0),
                residual_scale=float(args.residual_scale),
                noise=torch.randn_like(prior_tensor[val_index]),
            )
        base_values = base_tensor[val_index].cpu().numpy()
        target_values = (
            target_tensor[val_index].cpu().numpy() + base_values
        )
        prior_values = (
            prior_tensor[val_index].cpu().numpy() + base_values
        )
        flow_values = (
            sampled["residual_flow"].cpu().numpy() + base_values
        )
        x0_values = (
            sampled["residual_x0"].cpu().numpy() + base_values
        )
        diagnostic = {
            "val_loss": val_loss / max(val_batches, 1),
            "base": physical_trajectory_errors(
                base_values, target_values
            ),
            "flow": physical_trajectory_errors(
                flow_values, target_values
            ),
            "x0": physical_trajectory_errors(x0_values, target_values),
            "prior": physical_trajectory_errors(
                prior_values, target_values
            ),
        }
        history.append({"epoch": epoch, "val": diagnostic})
        log(
            f"epoch={epoch}/{args.epochs} "
            f"val_loss={diagnostic['val_loss']:.5f} "
            f"base_ade={diagnostic['base']['ade']:.4f} "
            f"prior_ade={diagnostic['prior']['ade']:.4f} "
            f"flow_ade={diagnostic['flow']['ade']:.4f} "
            f"x0_ade={diagnostic['x0']['ade']:.4f} "
            f"elapsed={time.time() - started:.0f}s"
        )
        if int(args.limit_batches) > 0:
            break
    torch.save(
        {
            "model_config": model.config_dict(),
            "state_dict": model.state_dict(),
            "epoch": history[-1]["epoch"] if history else 0,
            "init_t0": float(args.init_t0),
            "sample_steps": int(args.sample_steps),
        },
        os.path.join(args.out, "checkpoint_last.pt"),
    )
    summary = {
        "usable_rows": int(len(usable_rows)),
        "train_rows": int(train_mask.sum()),
        "val_rows": int(val_mask.sum()),
        "prior_val": prior_metrics,
        "base_val": base_metrics,
        "model_config": model.config_dict(),
        "history": history,
        "elapsed": round(time.time() - started, 1),
    }
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    log(
        f"done val_flow_ade={history[-1]['val']['flow']['ade']:.4f} "
        f"val_x0_ade={history[-1]['val']['x0']['ade']:.4f}"
    )


if __name__ == "__main__":
    main()
