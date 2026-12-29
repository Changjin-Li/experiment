"""Train PRISM-Flow in three stages: memory, refinement and evidence critic."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.action.himeflow import (
    CONTROL_DIM,
    HORIZON,
    decode_control_torch,
    encode_motion_values_numpy,
    future_margin_torch,
    inverse_control_numpy,
    retrieve_episode_torch,
)
from memwam.memflow.action.memory_dataset import (
    load_baseline_norm,
    load_packed_trainval,
    load_pdm_base_labels,
    reorder_rows,
)
from memwam.memflow.action.prism_flow import (
    PrismFlow,
    memory_prior_step_loss,
    refinement_step_loss,
    sample_prism_correction,
)
from memwam.memflow.action_utils import denormalize_action_poses


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--stage",
        choices=("memory", "refinement", "critic"),
        default="memory",
    )
    parser.add_argument(
        "--packed_cache", default="outputs/memflow/packed_cache"
    )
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
    parser.add_argument(
        "--memory_bank", default="outputs/memflow/himeflow/memory_bank.npz"
    )
    parser.add_argument(
        "--hime_checkpoint",
        default="outputs/memflow/himeflow/checkpoint_last.pt",
    )
    parser.add_argument("--out", default="outputs/memflow/prism_flow")
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--tokenizer_layers", type=int, default=4)
    parser.add_argument("--tokenizer_heads", type=int, default=6)
    parser.add_argument("--flow_layers", type=int, default=4)
    parser.add_argument("--flow_heads", type=int, default=6)
    parser.add_argument("--schema_count", type=int, default=48)
    parser.add_argument("--mode_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--time_dim", type=int, default=32)
    parser.add_argument("--memory_decoder_dim", type=int, default=128)
    parser.add_argument("--memory_decoder_layers", type=int, default=2)
    parser.add_argument("--memory_decoder_heads", type=int, default=4)
    parser.add_argument("--prototype_count", type=int, default=64)
    parser.add_argument("--prototype_top_m", type=int, default=8)
    parser.add_argument("--prototype_temperature", type=float, default=0.1)
    parser.add_argument("--gate_hidden", type=int, default=64)
    parser.add_argument("--critic_hidden", type=int, default=128)
    parser.add_argument("--visual_dim", type=int, default=7055)
    parser.add_argument("--residual_scale", type=float, default=0.0)
    parser.add_argument("--correction_bound", type=float, default=1.5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs_memory", type=int, default=20)
    parser.add_argument("--epochs_refinement", type=int, default=30)
    parser.add_argument("--epochs_critic", type=int, default=30)
    parser.add_argument("--lr_memory", type=float, default=0.0003)
    parser.add_argument("--lr_refinement", type=float, default=0.0005)
    parser.add_argument("--lr_critic", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--memory_dropout", type=float, default=0.05)
    parser.add_argument("--episodic_weight", type=float, default=1.0)
    parser.add_argument("--prototype_weight", type=float, default=1.0)
    parser.add_argument("--prior_weight", type=float, default=2.0)
    parser.add_argument("--assignment_weight", type=float, default=0.2)
    parser.add_argument("--motion_weight", type=float, default=0.1)
    parser.add_argument("--balance_weight", type=float, default=0.02)
    parser.add_argument("--physical_memory_weight", type=float, default=0.2)
    parser.add_argument("--physical_refinement_weight", type=float, default=1.0)
    parser.add_argument("--flow_weight", type=float, default=1.0)
    parser.add_argument("--correction_weight", type=float, default=0.5)
    parser.add_argument("--usage_weight", type=float, default=0.1)
    parser.add_argument("--risk_weight", type=float, default=0.02)
    parser.add_argument("--critic_candidate", choices=("prior", "refined"), default="prior")
    parser.add_argument("--critic_gain_weight", type=float, default=1.0)
    parser.add_argument("--critic_clearance_weight", type=float, default=0.2)
    parser.add_argument("--critic_progress_weight", type=float, default=0.2)
    parser.add_argument("--critic_rank_weight", type=float, default=0.5)
    parser.add_argument("--init_t0", type=float, default=1.0)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=2)
    parser.add_argument("--limit_batches", type=int, default=0)
    return parser


def load_data(args, device: torch.device) -> dict:
    raw = load_packed_trainval(
        args.packed_cache, args.candidates, args.route_bev, args.val_mask
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(name) for name in raw["logs"]]
    val_flags = np.asarray(raw["val_flags"], dtype=bool)
    route_bev = np.asarray(raw["route_bev"], dtype=np.float32)
    visual_payload = np.load(args.visual_features, allow_pickle=True)
    visual_tokens = [
        str(token) for token in visual_payload["tokens"].tolist()
    ]
    visual_rows = reorder_rows(visual_tokens, tokens)
    visual_features = np.asarray(
        visual_payload["features"][visual_rows], dtype=np.float16
    )
    del visual_payload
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
    train_rows = usable_rows[~val_flags[usable_rows]]
    val_rows = usable_rows[val_flags[usable_rows]]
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
    ).reshape(len(tokens), -1)
    bank_payload = np.load(args.memory_bank, allow_pickle=True)
    bank_tokens = [str(token) for token in bank_payload["tokens"].tolist()]
    bank_logs = [str(name) for name in bank_payload["logs"].tolist()]
    bank_keys = torch.from_numpy(
        np.asarray(bank_payload["keys"], dtype=np.float32)
    ).to(device)
    bank_values = torch.from_numpy(
        np.asarray(bank_payload["values"], dtype=np.float32)
    ).to(device)
    all_logs = sorted(set(logs) | set(bank_logs))
    log_to_id = {name: index for index, name in enumerate(all_logs)}
    log_ids = np.asarray([log_to_id[name] for name in logs], dtype=np.int64)
    bank_log_ids = torch.from_numpy(
        np.asarray([log_to_id[name] for name in bank_logs], dtype=np.int64)
    ).to(device)
    log(
        f"usable={len(usable_rows)} train={len(train_rows)} val={len(val_rows)} "
        f"bank={len(bank_tokens)}"
    )
    return {
        "raw": raw,
        "tokens": tokens,
        "logs": logs,
        "val_flags": val_flags,
        "usable_rows": usable_rows,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "route_bev": route_bev,
        "proprio": proprio,
        "history": history,
        "visual_features": visual_features,
        "agent_features": agent_features,
        "agent_mask": agent_mask,
        "future_agents": future_agents,
        "future_mask": future_mask,
        "target_phys": target_phys,
        "base_phys": base_phys,
        "target_control": target_control,
        "base_control": base_control,
        "target_residual": target_residual,
        "initial_speed": initial_speed,
        "motion_values": motion_values,
        "bank_keys": bank_keys,
        "bank_values": bank_values,
        "log_ids": log_ids,
        "bank_log_ids": bank_log_ids,
    }


def encode_batch_with_config(
    model: PrismFlow,
    data: dict,
    rows: np.ndarray,
    device: torch.device,
    top_k: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scene = model.encode_scene(
        torch.from_numpy(data["route_bev"][rows]).to(device),
        torch.from_numpy(data["proprio"][rows]).to(device),
        torch.from_numpy(data["history"][rows]).to(device),
        torch.from_numpy(data["agent_features"][rows]).to(device),
        torch.from_numpy(data["agent_mask"][rows]).to(device),
        torch.from_numpy(
            data["visual_features"][rows].astype(np.float32)
        ).to(device),
    )
    base_ctrl = torch.from_numpy(
        data["base_control"][rows].reshape(len(rows), HORIZON * CONTROL_DIM)
    ).to(device)
    initial = torch.from_numpy(data["initial_speed"][rows]).to(device)
    retrieval = retrieve_episode_torch(
        scene["memory_query"],
        data["bank_keys"],
        data["bank_values"],
        base_control=base_ctrl,
        initial_speed=initial,
        top_k=int(top_k),
        temperature=float(temperature),
        query_log_ids=torch.from_numpy(data["log_ids"][rows]).to(device),
        bank_log_ids=data["bank_log_ids"],
    )
    memory = model.encode_memory(scene, retrieval, base_ctrl, initial)
    return scene, retrieval, memory, base_ctrl, initial


def pose_metrics(
    pose: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    xy_error = np.linalg.norm(pose[..., :2] - target[..., :2], axis=-1)
    heading = pose[..., 2] - target[..., 2]
    heading = np.abs(np.arctan2(np.sin(heading), np.cos(heading)))
    return {
        "ade": float(xy_error.mean()),
        "fde": float(xy_error[:, -1].mean()),
        "heading_mae": float(heading.mean()),
    }


def evaluate_memory(
    model: PrismFlow,
    data: dict,
    rows: np.ndarray,
    args,
    device: torch.device,
) -> dict:
    model.eval()
    predictions = {
        "base": [],
        "episodic": [],
        "prototype": [],
        "prior": [],
    }
    gate_values = []
    with torch.no_grad():
        for offset in range(0, len(rows), int(args.batch_size)):
            batch_rows = rows[offset : offset + int(args.batch_size)]
            scene, retrieval, memory, base_ctrl, initial = (
                encode_batch_with_config(
                    model,
                    data,
                    batch_rows,
                    device,
                    int(args.retrieval_top_k),
                    float(args.retrieval_temperature),
                )
            )
            base_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
            )
            predictions["base"].append(base_pose.cpu().numpy())
            for name, key in (
                ("episodic", "episodic_prior"),
                ("prototype", "prototype_prior"),
                ("prior", "prior_residual"),
            ):
                residual = memory[key].reshape(
                    len(batch_rows), HORIZON, CONTROL_DIM
                )
                pose = decode_control_torch(
                    base_ctrl.reshape(
                        len(batch_rows), HORIZON, CONTROL_DIM
                    )
                    + residual
                )
                predictions[name].append(pose.cpu().numpy())
            gate_values.append(
                memory["memory_gate"].reshape(-1).cpu().numpy()
            )
    target = data["target_phys"][rows]
    results = {
        name: pose_metrics(np.concatenate(chunks, axis=0), target)
        for name, chunks in predictions.items()
    }
    results["memory_gate_mean"] = float(
        np.concatenate(gate_values, axis=0).mean()
    )
    return results


def evaluate_refinement(
    model: PrismFlow,
    data: dict,
    rows: np.ndarray,
    args,
    device: torch.device,
) -> dict:
    model.eval()
    prior_chunks = []
    refined_chunks = []
    with torch.no_grad():
        for offset in range(0, len(rows), int(args.batch_size)):
            batch_rows = rows[offset : offset + int(args.batch_size)]
            scene, retrieval, memory, base_ctrl, initial = (
                encode_batch_with_config(
                    model,
                    data,
                    batch_rows,
                    device,
                    int(args.retrieval_top_k),
                    float(args.retrieval_temperature),
                )
            )
            prior = memory["prior_residual"].reshape(
                len(batch_rows), HORIZON, CONTROL_DIM
            )
            prior_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + prior
            )
            prior_chunks.append(prior_pose.cpu().numpy())
            residuals = []
            for sample_index in range(max(int(args.samples), 1)):
                torch.manual_seed(
                    int(args.seed) + 1009 * sample_index + offset
                )
                sampled = sample_prism_correction(
                    model,
                    scene,
                    memory,
                    base_ctrl,
                    steps=int(args.sample_steps),
                    init_t0=float(args.init_t0),
                    noise=torch.randn(
                        len(batch_rows),
                        HORIZON,
                        CONTROL_DIM,
                        device=device,
                    ),
                )
                residuals.append(sampled["residual"])
            averaged = torch.stack(residuals, dim=0).mean(dim=0)
            refined_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + averaged
            )
            refined_chunks.append(refined_pose.cpu().numpy())
    target = data["target_phys"][rows]
    return {
        "base": pose_metrics(data["base_phys"][rows], target),
        "prior": pose_metrics(np.concatenate(prior_chunks, axis=0), target),
        "refined": pose_metrics(
            np.concatenate(refined_chunks, axis=0), target
        ),
    }


def make_model(args, residual_scale: float, device: torch.device) -> PrismFlow:
    return PrismFlow(
        d_model=int(args.d_model),
        tokenizer_layers=int(args.tokenizer_layers),
        tokenizer_heads=int(args.tokenizer_heads),
        flow_layers=int(args.flow_layers),
        flow_heads=int(args.flow_heads),
        schema_count=int(args.schema_count),
        mode_dim=int(args.mode_dim),
        dropout=float(args.dropout),
        visual_dim=int(args.visual_dim),
        time_dim=int(args.time_dim),
        memory_decoder_dim=int(args.memory_decoder_dim),
        memory_decoder_layers=int(args.memory_decoder_layers),
        memory_decoder_heads=int(args.memory_decoder_heads),
        prototype_count=int(args.prototype_count),
        prototype_top_m=int(args.prototype_top_m),
        prototype_temperature=float(args.prototype_temperature),
        residual_scale=float(residual_scale),
        correction_bound=float(args.correction_bound),
        gate_hidden=int(args.gate_hidden),
        critic_hidden=int(args.critic_hidden),
    ).to(device)


def run_memory_stage(
    args,
    data: dict,
    device: torch.device,
    residual_scale: float,
) -> None:
    child_args = argparse.Namespace(**vars(args))
    child_args.visual_dim = int(data["visual_features"].shape[1])
    model = make_model(child_args, residual_scale, device)
    copied = model.load_himeflow_weights(args.hime_checkpoint, device)
    log(f"loaded himeflow tensors={copied}")
    model.prototype_memory.initialize_from_bank(
        data["bank_keys"], data["bank_values"]
    )
    frozen = (
        "scene_tokenizer",
        "schema_memory",
        "memory_query",
        "memory_value_decoder",
        "memory_context_encoder",
        "mode_encoder",
        "coarse_flow",
        "fine_flow",
    )
    for name in frozen:
        module = getattr(model, name)
        module.requires_grad_(False)
        module.eval()
    parameters = (
        list(model.prototype_memory.parameters())
        + list(model.prototype_value_decoder.parameters())
        + list(model.memory_gate.parameters())
    )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(args.lr_memory),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs_memory), 1)
    )
    train_rows = data["train_rows"]
    val_rows = data["val_rows"]
    batch_size = max(int(args.batch_size), 1)
    history_log = []
    summary = {}
    best_score = float("inf")
    for epoch in range(1, int(args.epochs_memory) + 1):
        model.train()
        for name in frozen:
            getattr(model, name).eval()
        rng = np.random.default_rng(int(args.seed) + epoch)
        order = rng.permutation(train_rows)
        running: dict[str, float] = {}
        batches = 0
        epoch_started = time.time()
        for offset in range(0, len(order), batch_size):
            rows = order[offset : offset + batch_size]
            scene, retrieval, memory, base_ctrl, initial = (
                encode_batch_with_config(
                    model,
                    data,
                    rows,
                    device,
                    int(args.retrieval_top_k),
                    float(args.retrieval_temperature),
                )
            )
            target_residual = torch.from_numpy(
                data["target_residual"][rows].reshape(
                    len(rows), HORIZON, CONTROL_DIM
                )
            ).to(device)
            target_pose = torch.from_numpy(
                data["target_phys"][rows]
            ).to(device)
            target_motion = torch.from_numpy(
                data["motion_values"][rows]
            ).to(device)
            loss, metrics = memory_prior_step_loss(
                model,
                scene,
                memory,
                base_ctrl,
                target_residual,
                target_pose,
                target_motion,
                torch.from_numpy(data["future_agents"][rows]).to(device),
                torch.from_numpy(data["future_mask"][rows]).to(device),
                episodic_weight=float(args.episodic_weight),
                prototype_weight=float(args.prototype_weight),
                prior_weight=float(args.prior_weight),
                assignment_weight=float(args.assignment_weight),
                motion_weight=float(args.motion_weight),
                balance_weight=float(args.balance_weight),
                physical_weight=float(args.physical_memory_weight),
                risk_weight=float(args.risk_weight),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, float(args.grad_clip)
            )
            optimizer.step()
            batches += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + float(value)
            if int(args.log_every) > 0 and batches % int(args.log_every) == 0:
                log(
                    f"memory epoch={epoch} batch={batches} "
                    f"loss={running['loss'] / batches:.4f} "
                    f"prior={running['prior_loss'] / batches:.4f} "
                    f"proto={running['prototype_loss'] / batches:.4f} "
                    f"assign={running['assignment_loss'] / batches:.4f} "
                    f"gate={running['memory_gate'] / batches:.4f}"
                )
            if int(args.limit_batches) > 0 and batches >= int(args.limit_batches):
                break
        scheduler.step()
        train_metrics = {
            key: value / max(batches, 1) for key, value in running.items()
        }
        log(
            f"memory epoch={epoch}/{args.epochs_memory} "
            f"loss={train_metrics.get('loss', 0.0):.4f} "
            f"elapsed={time.time() - epoch_started:.1f}s"
        )
        entry = {"epoch": epoch, "train": train_metrics}
        if (
            int(args.eval_every) > 0
            and (epoch % int(args.eval_every) == 0 or epoch == int(args.epochs_memory))
        ):
            val_metrics = evaluate_memory(model, data, val_rows, args, device)
            entry["val"] = val_metrics
            log(
                f"memory epoch={epoch} val "
                f"base_ade={val_metrics['base']['ade']:.4f} "
                f"episodic_ade={val_metrics['episodic']['ade']:.4f} "
                f"prototype_ade={val_metrics['prototype']['ade']:.4f} "
                f"prior_ade={val_metrics['prior']['ade']:.4f} "
                f"gate={val_metrics['memory_gate_mean']:.4f}"
            )
            summary = {
                "stage": "memory",
                "epoch": epoch,
                "val": val_metrics,
                "config": vars(args),
                "model_config": model.config_dict(),
                "history": history_log + [entry],
            }
            payload = {
                "model_config": model.config_dict(),
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val": val_metrics,
            }
            torch.save(
                payload, os.path.join(args.out, "checkpoint_last.pt")
            )
            score = float(val_metrics["prior"]["ade"])
            if score < best_score:
                best_score = score
                torch.save(
                    payload,
                    os.path.join(args.out, "checkpoint_best.pt"),
                )
        history_log.append(entry)
        if int(args.limit_batches) > 0:
            break
    best_path = os.path.join(args.out, "checkpoint_best.pt")
    last_path = os.path.join(args.out, "checkpoint_last.pt")
    if os.path.isfile(best_path):
        shutil.copyfile(best_path, last_path)
    elif not os.path.isfile(last_path):
        torch.save(
            {
                "model_config": model.config_dict(),
                "state_dict": model.state_dict(),
                "epoch": int(args.epochs_memory),
            },
            last_path,
        )
        summary = {
            "stage": "memory",
            "epoch": int(args.epochs_memory),
            "config": vars(args),
            "model_config": model.config_dict(),
            "history": history_log,
        }
    summary["best_prior_ade"] = (
        best_score if best_score < float("inf") else None
    )
    save_json(
        os.path.join(args.out, "summary_memory.json"), summary, config=vars(args)
    )


def run_refinement_stage(args, data: dict, device: torch.device) -> None:
    checkpoint = os.path.join(args.out, "checkpoint_best.pt")
    if not os.path.isfile(checkpoint):
        checkpoint = os.path.join(args.out, "checkpoint_last.pt")
    model = PrismFlow.load(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.refinement_flow.parameters():
        parameter.requires_grad_(True)
    parameters = list(model.refinement_flow.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(args.lr_refinement),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs_refinement), 1)
    )
    train_rows = data["train_rows"]
    val_rows = data["val_rows"]
    batch_size = max(int(args.batch_size), 1)
    history_log = []
    summary = {}
    best_metrics = None
    best_score = float("inf")
    for epoch in range(1, int(args.epochs_refinement) + 1):
        model.train()
        model.refinement_flow.train()
        frozen_modules = (
            model.scene_tokenizer,
            model.schema_memory,
            model.memory_query,
            model.memory_value_decoder,
            model.prototype_memory,
            model.prototype_value_decoder,
            model.memory_gate,
        )
        for module in frozen_modules:
            module.eval()
        rng = np.random.default_rng(int(args.seed) + epoch)
        order = rng.permutation(train_rows)
        running: dict[str, float] = {}
        batches = 0
        epoch_started = time.time()
        for offset in range(0, len(order), batch_size):
            rows = order[offset : offset + batch_size]
            with torch.no_grad():
                scene, retrieval, memory, base_ctrl, initial = (
                    encode_batch_with_config(
                        model,
                        data,
                        rows,
                        device,
                        int(args.retrieval_top_k),
                        float(args.retrieval_temperature),
                    )
                )
            target_residual = torch.from_numpy(
                data["target_residual"][rows].reshape(
                    len(rows), HORIZON, CONTROL_DIM
                )
            ).to(device)
            loss, metrics = refinement_step_loss(
                model,
                scene,
                memory,
                base_ctrl,
                target_residual,
                torch.from_numpy(data["target_phys"][rows]).to(device),
                torch.from_numpy(data["future_agents"][rows]).to(device),
                torch.from_numpy(data["future_mask"][rows]).to(device),
                memory_dropout=float(args.memory_dropout),
                flow_weight=float(args.flow_weight),
                correction_weight=float(args.correction_weight),
                physical_weight=float(args.physical_refinement_weight),
                usage_weight=float(args.usage_weight),
                risk_weight=float(args.risk_weight),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, float(args.grad_clip)
            )
            optimizer.step()
            batches += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + float(value)
            if int(args.log_every) > 0 and batches % int(args.log_every) == 0:
                log(
                    f"refine epoch={epoch} batch={batches} "
                    f"loss={running['loss'] / batches:.4f} "
                    f"flow={running['flow_loss'] / batches:.4f} "
                    f"corr={running['correction_loss'] / batches:.4f} "
                    f"phys={running['physical_loss'] / batches:.4f} "
                    f"rms={running['correction_rms'] / batches:.4f}"
                )
            if int(args.limit_batches) > 0 and batches >= int(args.limit_batches):
                break
        scheduler.step()
        train_metrics = {
            key: value / max(batches, 1) for key, value in running.items()
        }
        log(
            f"refine epoch={epoch}/{args.epochs_refinement} "
            f"loss={train_metrics.get('loss', 0.0):.4f} "
            f"elapsed={time.time() - epoch_started:.1f}s"
        )
        entry = {"epoch": epoch, "train": train_metrics}
        if (
            int(args.eval_every) > 0
            and (epoch % int(args.eval_every) == 0 or epoch == int(args.epochs_refinement))
        ):
            val_metrics = evaluate_refinement(
                model, data, val_rows, args, device
            )
            entry["val"] = val_metrics
            log(
                f"refine epoch={epoch} val "
                f"base_ade={val_metrics['base']['ade']:.4f} "
                f"prior_ade={val_metrics['prior']['ade']:.4f} "
                f"refined_ade={val_metrics['refined']['ade']:.4f}"
            )
            summary = {
                "stage": "refinement",
                "epoch": epoch,
                "val": val_metrics,
                "config": vars(args),
                "model_config": model.config_dict(),
                "history": history_log + [entry],
            }
            payload = {
                "model_config": model.config_dict(),
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val": val_metrics,
            }
            torch.save(
                payload, os.path.join(args.out, "checkpoint_last.pt")
            )
            score = float(val_metrics["refined"]["ade"])
            if score < best_score:
                best_score = score
                torch.save(
                    payload,
                    os.path.join(args.out, "checkpoint_best.pt"),
                )
            best_metrics = val_metrics
        history_log.append(entry)
        if int(args.limit_batches) > 0:
            break
    best_path = os.path.join(args.out, "checkpoint_best.pt")
    last_path = os.path.join(args.out, "checkpoint_last.pt")
    if os.path.isfile(best_path):
        shutil.copyfile(best_path, last_path)
    elif best_metrics is None:
        summary = {
            "stage": "refinement",
            "epoch": int(args.epochs_refinement),
            "config": vars(args),
            "model_config": model.config_dict(),
            "history": history_log,
        }
        torch.save(
            {
                "model_config": model.config_dict(),
                "state_dict": model.state_dict(),
                "epoch": int(args.epochs_refinement),
            },
            last_path,
        )
    summary["best_refined_ade"] = (
        best_score if best_score < float("inf") else None
    )
    save_json(
        os.path.join(args.out, "summary_refinement.json"),
        summary,
        config=vars(args),
    )


def collect_critic_data(
    model: PrismFlow,
    data: dict,
    rows: np.ndarray,
    args,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    features = []
    pooled = []
    gains = []
    clearances = []
    progresses = []
    prior_gains = []
    refined_gains = []
    with torch.no_grad():
        for offset in range(0, len(rows), int(args.batch_size)):
            batch_rows = rows[offset : offset + int(args.batch_size)]
            scene, retrieval, memory, base_ctrl, initial = (
                encode_batch_with_config(
                    model,
                    data,
                    batch_rows,
                    device,
                    int(args.retrieval_top_k),
                    float(args.retrieval_temperature),
                )
            )
            prior = memory["prior_residual"].reshape(
                len(batch_rows), HORIZON, CONTROL_DIM
            )
            residuals = []
            for sample_index in range(max(int(args.samples), 1)):
                torch.manual_seed(
                    int(args.seed) + 1009 * sample_index + offset
                )
                sampled = sample_prism_correction(
                    model,
                    scene,
                    memory,
                    base_ctrl,
                    steps=int(args.sample_steps),
                    init_t0=float(args.init_t0),
                    noise=torch.randn(
                        len(batch_rows),
                        HORIZON,
                        CONTROL_DIM,
                        device=device,
                    ),
                )
                residuals.append(sampled["residual"])
            refined = torch.stack(residuals, dim=0).mean(dim=0)
            base_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
            )
            prior_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + prior
            )
            refined_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + refined
            )
            target_pose = torch.from_numpy(
                data["target_phys"][batch_rows]
            ).to(device)
            base_error = torch.linalg.norm(
                base_pose[..., :2] - target_pose[..., :2], dim=-1
            ).mean(dim=-1)
            prior_error = torch.linalg.norm(
                prior_pose[..., :2] - target_pose[..., :2], dim=-1
            ).mean(dim=-1)
            refined_error = torch.linalg.norm(
                refined_pose[..., :2] - target_pose[..., :2], dim=-1
            ).mean(dim=-1)
            if args.critic_candidate == "refined":
                candidate_pose = refined_pose
                gain = base_error - refined_error
            else:
                candidate_pose = prior_pose
                gain = base_error - prior_error
            future_agents = torch.from_numpy(
                data["future_agents"][batch_rows]
            ).to(device)
            future_mask = torch.from_numpy(
                data["future_mask"][batch_rows]
            ).to(device)
            clearance = future_margin_torch(
                candidate_pose, future_agents, future_mask
            )["soft_min_clearance"]
            progress = candidate_pose[:, -1, 0]
            features.append(memory["evidence_features"].cpu().numpy())
            pooled.append(scene["pooled"].cpu().numpy())
            gains.append(gain.cpu().numpy())
            clearances.append(clearance.cpu().numpy())
            progresses.append(progress.cpu().numpy())
            prior_gains.append((base_error - prior_error).cpu().numpy())
            refined_gains.append(
                (base_error - refined_error).cpu().numpy()
            )
    return {
        "features": np.concatenate(features, axis=0).astype(np.float32),
        "pooled": np.concatenate(pooled, axis=0).astype(np.float32),
        "gain": np.concatenate(gains, axis=0).astype(np.float32),
        "clearance": np.concatenate(clearances, axis=0).astype(np.float32),
        "progress": np.concatenate(progresses, axis=0).astype(np.float32),
        "prior_gain": np.concatenate(prior_gains, axis=0).astype(np.float32),
        "refined_gain": np.concatenate(
            refined_gains, axis=0
        ).astype(np.float32),
    }


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    a_rank = np.argsort(np.argsort(a))
    b_rank = np.argsort(np.argsort(b))
    a_rank = a_rank.astype(np.float64)
    b_rank = b_rank.astype(np.float64)
    a_rank = (a_rank - a_rank.mean()) / (a_rank.std() + 1e-8)
    b_rank = (b_rank - b_rank.mean()) / (b_rank.std() + 1e-8)
    return float(np.mean(a_rank * b_rank))


def run_critic_stage(args, data: dict, device: torch.device) -> None:
    checkpoint = os.path.join(args.out, "checkpoint_best.pt")
    if not os.path.isfile(checkpoint):
        checkpoint = os.path.join(args.out, "checkpoint_last.pt")
    model = PrismFlow.load(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.critic.parameters():
        parameter.requires_grad_(True)
    train_cache = collect_critic_data(
        model, data, data["train_rows"], args, device
    )
    val_cache = collect_critic_data(
        model, data, data["val_rows"], args, device
    )
    log(
        f"critic data train={len(train_cache['gain'])} "
        f"val={len(val_cache['gain'])} "
        f"prior_gain_mean={float(train_cache['prior_gain'].mean()):.4f} "
        f"refined_gain_mean={float(train_cache['refined_gain'].mean()):.4f}"
    )
    train_features = torch.from_numpy(train_cache["features"]).to(device)
    train_pooled = torch.from_numpy(train_cache["pooled"]).to(device)
    train_gain = torch.from_numpy(train_cache["gain"]).to(device)
    train_clearance = torch.from_numpy(train_cache["clearance"]).to(device)
    train_progress = torch.from_numpy(train_cache["progress"]).to(device)
    model.critic.fit_normalizer(train_features)
    optimizer = torch.optim.AdamW(
        model.critic.parameters(),
        lr=float(args.lr_critic),
        weight_decay=float(args.weight_decay),
    )
    gain_scale = max(float(train_gain.std()), 1.0e-3)
    batch_size = max(int(args.batch_size), 1)
    history_log = []
    for epoch in range(1, int(args.epochs_critic) + 1):
        model.critic.train()
        rng = np.random.default_rng(int(args.seed) + epoch)
        order = rng.permutation(len(train_gain))
        running: dict[str, float] = {}
        batches = 0
        for offset in range(0, len(order), batch_size):
            index = torch.from_numpy(
                order[offset : offset + batch_size]
            ).to(device)
            scores = model.critic(
                train_features[index], train_pooled[index]
            )
            gain_loss = F.smooth_l1_loss(
                scores["gain"],
                train_gain[index] / gain_scale,
                beta=0.1,
            )
            clearance_loss = F.smooth_l1_loss(
                scores["clearance"], train_clearance[index], beta=0.5
            )
            progress_loss = F.smooth_l1_loss(
                scores["progress"],
                train_progress[index] / 10.0,
                beta=0.5,
            )
            rank_loss = train_gain.new_zeros(())
            if float(args.critic_rank_weight) > 0.0:
                target_gain = train_gain[index]
                top = torch.argsort(target_gain, descending=True)[
                    : min(128, len(index))
                ]
                bottom = torch.argsort(target_gain)[
                    : min(128, len(index))
                ]
                top_scores = scores["gain"][top]
                bottom_scores = scores["gain"][bottom]
                margin = 0.1
                rank_loss = F.relu(
                    margin
                    - top_scores[:, None]
                    + bottom_scores[None, :]
                ).mean()
            loss = (
                float(args.critic_gain_weight) * gain_loss
                + float(args.critic_clearance_weight) * clearance_loss
                + float(args.critic_progress_weight) * progress_loss
                + float(args.critic_rank_weight) * rank_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.critic.parameters(), float(args.grad_clip)
            )
            optimizer.step()
            batches += 1
            values = {
                "loss": float(loss.detach()),
                "gain_loss": float(gain_loss.detach()),
                "clearance_loss": float(clearance_loss.detach()),
                "progress_loss": float(progress_loss.detach()),
                "rank_loss": float(rank_loss.detach()),
            }
            for key, value in values.items():
                running[key] = running.get(key, 0.0) + value
            if int(args.log_every) > 0 and batches % int(args.log_every) == 0:
                log(
                    f"critic epoch={epoch} batch={batches} "
                    f"loss={running['loss'] / batches:.4f} "
                    f"gain={running['gain_loss'] / batches:.4f} "
                    f"rank={running['rank_loss'] / batches:.4f}"
                )
        train_metrics = {
            key: value / max(batches, 1) for key, value in running.items()
        }
        log(
            f"critic epoch={epoch}/{args.epochs_critic} "
            f"loss={train_metrics.get('loss', 0.0):.4f}"
        )
        entry = {"epoch": epoch, "train": train_metrics}
        if epoch == int(args.epochs_critic) or (
            int(args.eval_every) > 0 and epoch % int(args.eval_every) == 0
        ):
            model.critic.eval()
            with torch.no_grad():
                val_features = torch.from_numpy(
                    val_cache["features"]
                ).to(device)
                val_pooled = torch.from_numpy(val_cache["pooled"]).to(device)
                scores = model.critic(val_features, val_pooled)
                predicted_gain = scores["gain"].cpu().numpy()
                predicted_clearance = (
                    scores["clearance"].cpu().numpy()
                )
            val_gain = val_cache["gain"]
            corr = rank_correlation(predicted_gain, val_gain)
            top_mask = predicted_gain >= np.quantile(predicted_gain, 0.8)
            bottom_mask = predicted_gain <= np.quantile(predicted_gain, 0.2)
            entry["val"] = {
                "rank_correlation": corr,
                "top20_gain": float(val_gain[top_mask].mean()),
                "bottom20_gain": float(val_gain[bottom_mask].mean()),
                "all_gain": float(val_gain.mean()),
                "clearance_correlation": rank_correlation(
                    predicted_clearance,
                    val_cache["clearance"],
                ),
            }
            log(
                f"critic epoch={epoch} val corr={corr:.4f} "
                f"top20_gain={entry['val']['top20_gain']:.4f} "
                f"bottom20_gain={entry['val']['bottom20_gain']:.4f} "
                f"all_gain={entry['val']['all_gain']:.4f}"
            )
            torch.save(
                {
                    "model_config": model.config_dict(),
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val": entry["val"],
                },
                os.path.join(args.out, "checkpoint_last.pt"),
            )
            np.savez(
                os.path.join(args.out, "critic_val.npz"),
                predicted_gain=predicted_gain,
                predicted_clearance=predicted_clearance,
                gain=val_cache["gain"],
                clearance=val_cache["clearance"],
                progress=val_cache["progress"],
                prior_gain=val_cache["prior_gain"],
                refined_gain=val_cache["refined_gain"],
                features=val_cache["features"],
            )
            summary = {
                "stage": "critic",
                "epoch": epoch,
                "val": entry["val"],
                "config": vars(args),
                "model_config": model.config_dict(),
                "history": history_log + [entry],
            }
            save_json(
                os.path.join(args.out, "summary_critic.json"),
                summary,
                config=vars(args),
            )
        history_log.append(entry)


def main() -> None:
    parser = build_parser()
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
        "memory_bank",
        "hime_checkpoint",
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
    log(f"device={device} stage={args.stage}")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    data = load_data(args, device)
    if float(args.residual_scale) > 0.0:
        residual_scale = float(args.residual_scale)
    else:
        train_residual = data["target_residual"][data["train_rows"]]
        residual_scale = float(np.std(train_residual))
    log(f"residual_scale={residual_scale:.5f}")
    if args.stage == "memory":
        run_memory_stage(args, data, device, residual_scale)
    elif args.stage == "refinement":
        run_refinement_stage(args, data, device)
    else:
        run_critic_stage(args, data, device)
    log("done")


if __name__ == "__main__":
    main()
