"""Train HiMeFlow end-to-end with hierarchical memory and control flow."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.action.himeflow import (
    HORIZON,
    CONTROL_DIM,
    AGENT_FEATURE_DIM,
    FUTURE_AGENT_FEATURE_DIM,
    HiMeFlow,
    decode_control_torch,
    encode_motion_values_numpy,
    future_margin_torch,
    inverse_control_numpy,
    retrieve_episode_torch,
    sample_control_residual,
)
from memwam.memflow.action.memory_dataset import (
    load_baseline_norm,
    load_packed_trainval,
    load_pdm_base_labels,
    physical_trajectory_errors,
    reorder_rows,
    scene_numeric_arrays,
)
from memwam.memflow.action_utils import (
    denormalize_action_poses,
    normalize_action_poses,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def alignment_loss(
    scene_embedding: torch.Tensor,
    control_embedding: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    scene = F.normalize(scene_embedding, dim=-1)
    control = F.normalize(control_embedding, dim=-1)
    logits = scene @ control.T / max(float(temperature), 1e-6)
    labels = torch.arange(len(scene), device=scene.device)
    return 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.T, labels)
    )


def flow_step_losses(
    model: HiMeFlow,
    scene_output: dict[str, torch.Tensor],
    memory_tokens: torch.Tensor,
    prior_residual: torch.Tensor,
    base_control: torch.Tensor,
    target_residual: torch.Tensor,
    target_pose: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    memory_dropout: float = 0.1,
    physical_weight: float = 0.5,
    risk_weight: float = 0.05,
    memory_value_weight: float = 0.5,
    usage_weight: float = 0.5,
    usage_margin: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch = int(target_residual.shape[0])
    device = target_residual.device
    if float(memory_dropout) > 0.0:
        keep = (
            torch.rand(batch, 1, 1, device=device)
            >= float(memory_dropout)
        ).float()
        memory_input = memory_tokens * keep
    else:
        memory_input = memory_tokens
    mode_target = model.encode_mode(target_residual)
    memory_summary = memory_input.mean(dim=1)
    condition = model.coarse_condition(scene_output, memory_summary)
    time_m = torch.rand(batch, device=device)
    noise_m = torch.randn_like(mode_target)
    state_m = (
        (1.0 - time_m[:, None]) * mode_target + time_m[:, None] * noise_m
    )
    velocity_m = model.coarse_flow(state_m, time_m, condition)
    coarse_loss = F.mse_loss(
        velocity_m, noise_m - mode_target
    )
    mode_pred = state_m - time_m[:, None] * velocity_m
    time_f = torch.rand(batch, device=device)
    noise_f = torch.randn_like(target_residual)
    state_f = (
        (1.0 - time_f[:, None, None]) * target_residual
        + time_f[:, None, None] * noise_f
    )
    velocity_f = model.fine_flow(
        state_f,
        time_f,
        scene_output["tokens"],
        memory_input,
        mode_pred,
    )
    fine_loss = F.mse_loss(velocity_f, noise_f - target_residual)
    prior_loss = F.smooth_l1_loss(
        prior_residual.reshape(batch, HORIZON, CONTROL_DIM),
        target_residual,
        beta=0.05,
    )
    residual_x0 = state_f - time_f[:, None, None] * velocity_f
    control_x0 = (
        base_control.reshape(batch, HORIZON, CONTROL_DIM) + residual_x0
    )
    decoded_x0 = decode_control_torch(control_x0)
    physical_loss = F.smooth_l1_loss(
        decoded_x0, target_pose, beta=0.5
    )
    usage_loss = decoded_x0.new_zeros(())
    if float(usage_weight) > 0.0:
        zero_memory = torch.zeros_like(memory_input)
        velocity_zero = model.fine_flow(
            state_f,
            time_f,
            scene_output["tokens"],
            zero_memory,
            mode_pred.detach(),
        )
        residual_zero = (
            state_f - time_f[:, None, None] * velocity_zero
        )
        control_zero = (
            base_control.reshape(batch, HORIZON, CONTROL_DIM)
            + residual_zero
        )
        decoded_zero = decode_control_torch(control_zero)
        err_real = F.smooth_l1_loss(
            decoded_x0, target_pose, reduction="none"
        ).mean(dim=(1, 2))
        err_zero = F.smooth_l1_loss(
            decoded_zero.detach(), target_pose, reduction="none"
        ).mean(dim=(1, 2))
        usage_loss = F.relu(
            float(usage_margin) + err_zero.detach() - err_real
        ).mean()
    risk = future_margin_torch(
        decoded_x0, future_agents, future_mask
    )
    total = (
        coarse_loss
        + fine_loss
        + float(memory_value_weight) * prior_loss
        + float(usage_weight) * usage_loss
        + float(physical_weight) * physical_loss
        + float(risk_weight) * risk["risk_loss"]
    )
    metrics = {
        "loss": float(total.detach()),
        "coarse_loss": float(coarse_loss.detach()),
        "fine_loss": float(fine_loss.detach()),
        "physical_loss": float(physical_loss.detach()),
        "prior_loss": float(prior_loss.detach()),
        "usage_loss": float(usage_loss.detach()),
        "risk_loss": float(risk["risk_loss"].detach()),
        "soft_min_clearance": float(
            risk["soft_min_clearance"].mean().detach()
        ),
    }
    return total, metrics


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
        "--visual_features",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument(
        "--agent_tokens",
        default="outputs/memflow/himeflow/agent_trainval.npz",
    )
    parser.add_argument("--out", default="outputs/memflow/himeflow")
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--tokenizer_layers", type=int, default=4)
    parser.add_argument("--tokenizer_heads", type=int, default=6)
    parser.add_argument("--flow_layers", type=int, default=4)
    parser.add_argument("--flow_heads", type=int, default=6)
    parser.add_argument("--schema_count", type=int, default=48)
    parser.add_argument("--mode_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--time_dim", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--queue_size", type=int, default=4096)
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--vq_weight", type=float, default=0.1)
    parser.add_argument("--align_weight", type=float, default=0.1)
    parser.add_argument("--physical_weight", type=float, default=0.5)
    parser.add_argument("--risk_weight", type=float, default=0.05)
    parser.add_argument("--memory_value_weight", type=float, default=0.5)
    parser.add_argument("--retrieval_weight", type=float, default=0.5)
    parser.add_argument("--usage_weight", type=float, default=0.5)
    parser.add_argument("--usage_margin", type=float, default=0.01)
    parser.add_argument("--retrieval_loss_tau", type=float, default=0.05)
    parser.add_argument("--memory_dropout", type=float, default=0.1)
    parser.add_argument("--init_t0", type=float, default=0.5)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--residual_scale", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit_batches", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=5)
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
        "visual_features",
        "agent_tokens",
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
    log(f"device={device}")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    started = time.time()
    raw = load_packed_trainval(
        args.packed_cache, args.candidates, args.route_bev, args.val_mask
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(log_name) for log_name in raw["logs"]]
    val_flags = np.asarray(raw["val_flags"], dtype=bool)
    route_bev = np.asarray(raw["route_bev"], dtype=np.float32)
    maneuver_num, interaction_num = scene_numeric_arrays(raw)
    del interaction_num
    # Visual feature cache aligned by token.
    visual_payload = np.load(args.visual_features, allow_pickle=True)
    visual_tokens = [
        str(token) for token in visual_payload["tokens"].tolist()
    ]
    visual_rows = reorder_rows(visual_tokens, tokens)
    visual_features = np.asarray(
        visual_payload["features"][visual_rows], dtype=np.float16
    )
    del visual_payload
    # Dynamic-agent tokens aligned by token.
    agent_payload = np.load(args.agent_tokens, allow_pickle=True)
    agent_tokens = [
        str(token) for token in agent_payload["tokens"].tolist()
    ]
    agent_rows = reorder_rows(agent_tokens, tokens)
    agent_features = np.asarray(
        agent_payload["agent_features"][agent_rows], dtype=np.float32
    )
    agent_mask = np.asarray(
        agent_payload["agent_mask"][agent_rows], dtype=bool
    )
    future_agents = np.asarray(
        agent_payload["future_agents"][agent_rows], dtype=np.float32
    )
    future_mask = np.asarray(
        agent_payload["future_mask"][agent_rows], dtype=bool
    )
    del agent_payload
    baseline = load_baseline_norm(args.baseline)
    pdm_base = load_pdm_base_labels(args.pdm_labels)
    baseline_norm = np.zeros_like(raw["target_norm"], dtype=np.float32)
    has_baseline = np.zeros(len(tokens), dtype=bool)
    finite_pdm = np.zeros(len(tokens), dtype=bool)
    for row, token in enumerate(tokens):
        source = baseline["index"].get(token)
        if source is not None:
            baseline_norm[row] = baseline["baseline_norm"][source]
            has_baseline[row] = True
        pdm_source = pdm_base["index"].get(token)
        if pdm_source is not None and np.isfinite(
            pdm_base["metrics"]["pdms"][pdm_source]
        ):
            finite_pdm[row] = True
    usable_rows = np.flatnonzero(has_baseline & finite_pdm)
    train_mask = ~val_flags[usable_rows]
    val_mask = val_flags[usable_rows]
    log(
        f"usable rows={len(usable_rows)} train={int(train_mask.sum())} "
        f"val={int(val_mask.sum())}"
    )
    target_phys = denormalize_action_poses(
        np.asarray(raw["target_norm"], dtype=np.float32)
    )
    base_phys = denormalize_action_poses(baseline_norm)
    target_control = inverse_control_numpy(target_phys)
    base_control = inverse_control_numpy(base_phys)
    target_residual = (
        target_control - base_control
    ).astype(np.float32)
    proprio = np.asarray(raw["proprio"], dtype=np.float32)
    history = np.asarray(raw["history"], dtype=np.float32)
    initial_speed = np.maximum(
        np.linalg.norm(proprio[:, :2], axis=1), 2.0
    ).astype(np.float32)
    motion_values = encode_motion_values_numpy(
        target_control, initial_speed
    )
    motion_flat = motion_values.reshape(len(tokens), -1)

    model = HiMeFlow(
        d_model=int(args.d_model),
        tokenizer_layers=int(args.tokenizer_layers),
        tokenizer_heads=int(args.tokenizer_heads),
        flow_layers=int(args.flow_layers),
        flow_heads=int(args.flow_heads),
        schema_count=int(args.schema_count),
        mode_dim=int(args.mode_dim),
        dropout=float(args.dropout),
        visual_dim=int(visual_features.shape[1]),
        time_dim=int(args.time_dim),
    ).to(device)
    log(
        f"model params={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M"
    )
    align_proj = nn.Linear(int(args.mode_dim), int(args.d_model)).to(device)
    parameters = list(model.parameters()) + list(align_proj.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )
    log_to_id = {name: index for index, name in enumerate(sorted(set(logs)))}
    log_ids = np.asarray([log_to_id[name] for name in logs], dtype=np.int64)
    train_positions = np.flatnonzero(train_mask)
    val_positions = np.flatnonzero(val_mask)
    queue_keys = torch.zeros(
        0, int(args.d_model), device=device, dtype=torch.float32
    )
    queue_values = torch.zeros(
        0, HORIZON * CONTROL_DIM, device=device, dtype=torch.float32
    )
    queue_logs = torch.zeros(0, device=device, dtype=torch.long)
    batch_size = max(int(args.batch_size), 1)
    history_log = []
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        align_proj.train()
        rng = np.random.default_rng(int(args.seed) + epoch)
        order = rng.permutation(train_positions)
        running: dict[str, float] = {}
        batches = 0
        epoch_started = time.time()
        for offset in range(0, len(order), batch_size):
            index = order[offset : offset + batch_size]
            rows = usable_rows[index]
            batch_inputs = (
                torch.from_numpy(route_bev[rows]).to(device),
                torch.from_numpy(proprio[rows]).to(device),
                torch.from_numpy(history[rows]).to(device),
                torch.from_numpy(agent_features[rows]).to(device),
                torch.from_numpy(agent_mask[rows]).to(device),
                torch.from_numpy(visual_features[rows].astype(np.float32)).to(device),
            )
            scene_output = model.encode_scene(*batch_inputs)
            base_ctrl = torch.from_numpy(
                base_control[rows].reshape(len(rows), -1)
            ).to(device)
            residual_target = (
                torch.from_numpy(
                    target_residual[rows].reshape(len(rows), -1)
                )
                .reshape(len(rows), HORIZON, CONTROL_DIM)
                .to(device)
            )
            keys_now = scene_output["memory_query"].detach()
            values_now = torch.from_numpy(
                motion_flat[rows]
            ).to(device).detach()
            logs_now = torch.from_numpy(log_ids[rows]).to(device)
            initial_speed_batch = torch.from_numpy(
                initial_speed[rows]
            ).to(device)
            bank_keys = torch.cat([queue_keys, keys_now], dim=0)
            bank_values = torch.cat([queue_values, values_now], dim=0)
            bank_logs = torch.cat([queue_logs, logs_now], dim=0)
            retrieval = retrieve_episode_torch(
                scene_output["memory_query"],
                bank_keys,
                bank_values,
                base_control=base_ctrl,
                initial_speed=initial_speed_batch,
                top_k=int(args.retrieval_top_k),
                temperature=float(args.retrieval_temperature),
                query_log_ids=logs_now,
                bank_log_ids=bank_logs,
            )
            memory_tokens = retrieval["memory_tokens"]
            prior_residual = model.memory_prior(memory_tokens)
            retrieved_motion = retrieval["retrieved_values"]
            target_motion = torch.from_numpy(
                motion_flat[rows]
            ).to(device)
            retrieval_distance = F.smooth_l1_loss(
                retrieved_motion,
                target_motion[:, None, :].expand_as(retrieved_motion),
                reduction="none",
                beta=0.05,
            ).mean(dim=-1)
            target_prob = torch.softmax(
                -retrieval_distance
                / max(float(args.retrieval_loss_tau), 1e-6),
                dim=1,
            )
            retrieval_loss = -(
                target_prob
                * torch.log(retrieval["weights"].clamp_min(1e-8))
            ).sum(dim=1).mean()
            loss, metrics = flow_step_losses(
                model,
                scene_output,
                memory_tokens,
                prior_residual,
                base_ctrl,
                residual_target,
                torch.from_numpy(target_phys[rows]).to(device),
                torch.from_numpy(future_agents[rows]).to(device),
                torch.from_numpy(future_mask[rows]).to(device),
                memory_dropout=float(args.memory_dropout),
                physical_weight=float(args.physical_weight),
                risk_weight=float(args.risk_weight),
                memory_value_weight=float(args.memory_value_weight),
                usage_weight=float(args.usage_weight),
                usage_margin=float(args.usage_margin),
            )
            vq_loss = scene_output["vq_loss"]
            mode_target = model.encode_mode(residual_target).detach()
            align_loss = alignment_loss(
                align_proj(mode_target),
                scene_output["pooled"],
                temperature=float(args.retrieval_temperature),
            )
            total = (
                loss
                + float(args.vq_weight) * vq_loss
                + float(args.align_weight) * align_loss
                + float(args.retrieval_weight) * retrieval_loss
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, float(args.grad_clip)
            )
            optimizer.step()
            metrics["vq_loss"] = float(vq_loss.detach())
            metrics["align_loss"] = float(align_loss.detach())
            metrics["retrieval_loss"] = float(retrieval_loss.detach())
            metrics["total_loss"] = float(total.detach())
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + float(value)
            batches += 1
            queue_keys = torch.cat([queue_keys, keys_now], dim=0)[
                -int(args.queue_size) :
            ]
            queue_values = torch.cat([queue_values, values_now], dim=0)[
                -int(args.queue_size) :
            ]
            queue_logs = torch.cat([queue_logs, logs_now], dim=0)[
                -int(args.queue_size) :
            ]
            if int(args.log_every) > 0 and batches % int(args.log_every) == 0:
                log(
                    f"epoch={epoch} batch={batches} "
                    f"loss={running['total_loss'] / batches:.4f} "
                    f"coarse={running['coarse_loss'] / batches:.4f} "
                    f"fine={running['fine_loss'] / batches:.4f} "
                    f"usage={running['usage_loss'] / batches:.4f} "
                    f"prior={running['prior_loss'] / batches:.4f} "
                    f"retrieval={running['retrieval_loss'] / batches:.4f} "
                    f"risk={running['risk_loss'] / batches:.4f} "
                    f"vq={running['vq_loss'] / batches:.4f}"
                )
            if int(args.limit_batches) > 0 and batches >= int(args.limit_batches):
                break
        scheduler.step()
        train_metrics = {
            key: value / max(batches, 1) for key, value in running.items()
        }
        entry = {
            "epoch": epoch,
            "train": train_metrics,
            "elapsed": round(time.time() - started, 1),
        }
        if (
            int(args.eval_every) > 0
            and (epoch % int(args.eval_every) == 0 or epoch == int(args.epochs))
        ):
            model.eval()
            with torch.no_grad():
                bank_size = min(2048, len(train_positions))
                bank_selection = train_positions[
                    np.random.default_rng(int(args.seed)).permutation(
                        len(train_positions)
                    )[:bank_size]
                ]
                bank_rows = usable_rows[bank_selection]
                bank_scene = model.encode_scene(
                    torch.from_numpy(route_bev[bank_rows]).to(device),
                    torch.from_numpy(proprio[bank_rows]).to(device),
                    torch.from_numpy(history[bank_rows]).to(device),
                    torch.from_numpy(agent_features[bank_rows]).to(device),
                    torch.from_numpy(agent_mask[bank_rows]).to(device),
                    torch.from_numpy(
                        visual_features[bank_rows].astype(np.float32)
                    ).to(device),
                )
                bank_keys = bank_scene["memory_query"]
                bank_values = torch.from_numpy(
                    motion_flat[bank_rows]
                ).to(device)
                val_rows = usable_rows[val_positions]
                val_scene = model.encode_scene(
                    torch.from_numpy(route_bev[val_rows]).to(device),
                    torch.from_numpy(proprio[val_rows]).to(device),
                    torch.from_numpy(history[val_rows]).to(device),
                    torch.from_numpy(agent_features[val_rows]).to(device),
                    torch.from_numpy(agent_mask[val_rows]).to(device),
                    torch.from_numpy(
                        visual_features[val_rows].astype(np.float32)
                    ).to(device),
                )
                val_base = torch.from_numpy(
                    base_control[val_rows].reshape(len(val_rows), -1)
                ).to(device)
                val_speed = torch.from_numpy(
                    initial_speed[val_rows]
                ).to(device)
                val_retrieval = retrieve_episode_torch(
                    val_scene["memory_query"],
                    bank_keys,
                    bank_values,
                    base_control=val_base,
                    initial_speed=val_speed,
                    top_k=int(args.retrieval_top_k),
                    temperature=float(args.retrieval_temperature),
                )
                val_memory_prior = model.memory_prior(
                    val_retrieval["memory_tokens"]
                )
                torch.manual_seed(int(args.seed))
                sampled = sample_control_residual(
                    model,
                    val_scene,
                    val_retrieval["memory_tokens"],
                    val_memory_prior,
                    val_base,
                    steps=int(args.sample_steps),
                    init_t0=float(args.init_t0),
                    residual_scale=float(args.residual_scale),
                    noise=torch.randn(
                        len(val_rows),
                        HORIZON,
                        CONTROL_DIM,
                        device=device,
                    ),
                    mode_noise=torch.randn(
                        len(val_rows),
                        int(args.mode_dim),
                        device=device,
                    ),
                )
                pred_phys = sampled["decoded_pose"].cpu().numpy()
                target_phys_val = target_phys[val_rows]
                base_phys_val = base_phys[val_rows]
                generated = physical_trajectory_errors(
                    normalize_action_poses(pred_phys), raw["target_norm"][val_rows]
                )
                base_error = physical_trajectory_errors(
                    baseline_norm[val_rows], raw["target_norm"][val_rows]
                )
                prior_norm = normalize_action_poses(
                    decode_control_torch(
                        val_base.reshape(len(val_rows), HORIZON, CONTROL_DIM)
                        + val_memory_prior.reshape(
                            len(val_rows), HORIZON, CONTROL_DIM
                        )
                    ).cpu().numpy()
                )
                prior_error = physical_trajectory_errors(
                    prior_norm, raw["target_norm"][val_rows]
                )
            entry["val"] = {
                "base_ade": base_error["ade"],
                "base_fde": base_error["fde"],
                "prior_ade": prior_error["ade"],
                "generated_ade": generated["ade"],
                "generated_fde": generated["fde"],
            }
            log(
                f"epoch={epoch} val base_ade={base_error['ade']:.4f} "
                f"prior_ade={prior_error['ade']:.4f} "
                f"generated_ade={generated['ade']:.4f} "
                f"fde={generated['fde']:.4f}"
            )
            del bank_scene, val_scene, sampled, pred_phys, target_phys_val, base_phys_val
        history_log.append(entry)
        log(
            f"epoch={epoch}/{args.epochs} "
            f"loss={train_metrics.get('total_loss', 0.0):.4f} "
            f"elapsed={time.time() - epoch_started:.1f}s "
            f"total={time.time() - started:.0f}s"
        )
        if int(args.limit_batches) > 0:
            break
    torch.save(
        {
            "model_config": model.config_dict(),
            "state_dict": model.state_dict(),
            "align_proj_state_dict": align_proj.state_dict(),
            "epoch": history_log[-1]["epoch"] if history_log else 0,
        },
        os.path.join(args.out, "checkpoint_last.pt"),
    )
    # Build the full train-only episodic memory bank with the final model.
    model.eval()
    bank_rows = usable_rows[train_mask]
    keys_chunks = []
    with torch.no_grad():
        for offset in range(0, len(bank_rows), 512):
            rows = bank_rows[offset : offset + 512]
            scene = model.encode_scene(
                torch.from_numpy(route_bev[rows]).to(device),
                torch.from_numpy(proprio[rows]).to(device),
                torch.from_numpy(history[rows]).to(device),
                torch.from_numpy(agent_features[rows]).to(device),
                torch.from_numpy(agent_mask[rows]).to(device),
                torch.from_numpy(
                    visual_features[rows].astype(np.float32)
                ).to(device),
            )
            keys_chunks.append(scene["memory_query"].cpu().numpy())
    bank_keys = np.concatenate(keys_chunks, axis=0).astype(np.float32)
    np.savez(
        os.path.join(args.out, "memory_bank.npz"),
        tokens=np.asarray([tokens[row] for row in bank_rows]),
        logs=np.asarray([logs[row] for row in bank_rows]),
        keys=bank_keys,
        values=motion_flat[bank_rows].astype(np.float32),
    )
    summary = {
        "usable_rows": int(len(usable_rows)),
        "train_rows": int(train_mask.sum()),
        "val_rows": int(val_mask.sum()),
        "model_config": model.config_dict(),
        "history": history_log,
        "elapsed": round(time.time() - started, 1),
    }
    save_json(
        os.path.join(args.out, "summary.json"),
        summary,
        config=vars(args),
    )
    log(f"done elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
