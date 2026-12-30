"""Train action-prior memory conditioned SimWAM action flow planner."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.data.packed import (
    MemWAMPackedDataset,
    load_meta,
    move_batch,
    split_records_by_log,
)
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.model.memory.action_prior_injection import (
    build_action_prior_reader,
)
from memwam.model.simwam.memory_flow import (
    MemoryContextProjector,
    apply_flow_lora,
    predict_action_output_with_memory,
    rollout_action_latents_with_memory,
)
from memwam.model.simwam.memory_init import (
    build_action_condition,
    memory_action_state,
)
from memwam.model.simwam.rollout import deterministic_noise
from memwam.paths import SIMWAM_CHECKPOINT


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def log(message: str, log_file: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if log_file:
        os.makedirs(
            os.path.dirname(os.path.abspath(log_file)), exist_ok=True
        )
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/action_prior_flow.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--limit_train_batches", type=int, default=-1)
    parser.add_argument("--limit_val_batches", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["action_prior_flow"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(output_cfg["log_file"])
    if os.path.isfile(log_file):
        os.remove(log_file)
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    memory_reader, memory_saved = build_action_prior_reader(
        resolve(cfg["memory_checkpoint"]),
        resolve(cfg["memory_bank"]),
        retrieval_top_m=int(cfg.get("retrieval_top_m", 8)),
        refinement_blocks=int(cfg.get("refinement_blocks", 2)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        ap_config=dict(config.get("action_prior", {})),
        device=device,
    )
    projector = MemoryContextProjector(
        d_model=int(cfg.get("d_model", 128)),
        action_text_dim=int(cfg.get("action_text_dim", 4096)),
        hidden_dim=int(cfg.get("projector_hidden_dim", 512)),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)

    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        order = np.random.default_rng(seed).permutation(len(records))[
            :max_records
        ]
        records = [records[int(index)] for index in order]
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    dataset_kwargs = {
        "route_bev_path": resolve(data_cfg["route_bev"]),
        "agent_tokens_path": resolve(data_cfg["agent_tokens"]),
        "visual_features_path": resolve(data_cfg["visual_features"]),
        "use_route_bev": True,
        "use_agents": True,
        "use_visual": True,
        "require_targets": True,
    }
    train_dataset = MemWAMPackedDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = MemWAMPackedDataset(
        val_records, cache_dir, **dataset_kwargs
    )
    batch_size = max(int(cfg.get("batch_size", 8)), 1)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 2)),
        pin_memory=device.type == "cuda",
        drop_last=len(train_dataset) > batch_size,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=max(int(cfg.get("val_batch_size", batch_size)), 1),
        shuffle=False,
        num_workers=0,
    )

    simwam_checkpoint = resolve(cfg.get("simwam_checkpoint", ""))
    if not simwam_checkpoint:
        simwam_checkpoint = SIMWAM_CHECKPOINT
    host = SimWAMHost(
        SimWAMHostConfig(
            checkpoint=simwam_checkpoint,
            device=str(device),
            load_text_encoder=False,
        )
    ).load()
    simwam = host._model
    simwam.eval()
    for parameter in simwam.parameters():
        parameter.requires_grad_(False)
    simwam.mot.detach_video_kv_for_action = True
    patched = apply_flow_lora(
        simwam.action_expert,
        rank=int(cfg.get("lora_rank", 8)),
        alpha=float(cfg.get("lora_alpha", 16.0)),
    )
    lora_params = [
        parameter
        for parameter in simwam.action_expert.parameters()
        if parameter.requires_grad
    ]
    lora_names = [
        name
        for name, parameter in simwam.action_expert.named_parameters()
        if parameter.requires_grad
    ]
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    action_horizon = int(config["model"]["action_horizon"])

    memory_params = list(memory_reader.parameters()) + list(
        projector.parameters()
    )
    trainable_params = memory_params + lora_params
    optimizer = torch.optim.AdamW(
        [
            {
                "params": memory_params,
                "lr": float(cfg.get("memory_lr", 3e-4)),
            },
            {
                "params": lora_params,
                "lr": float(cfg.get("lora_lr", 1e-4)),
            },
        ],
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = (
        args.epochs if args.epochs >= 0 else int(cfg.get("epochs", 2))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    flow_weight = float(cfg.get("flow_weight", 1.0))
    trajectory_weight = float(cfg.get("trajectory_weight", 1.0))
    selection_weight = float(cfg.get("selection_weight", 0.05))
    critic_weight = float(cfg.get("critic_weight", 0.2))
    prior_weight = float(cfg.get("prior_weight", 1.0))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    on_prob = float(cfg.get("memory_on_prob", 0.7))
    off_prob = float(cfg.get("memory_off_prob", 0.15))
    shuffled_prob = max(1.0 - on_prob - off_prob, 0.0)
    probabilities = np.asarray([on_prob, off_prob, shuffled_prob])
    probabilities = probabilities / max(probabilities.sum(), 1e-8)
    modes = ["on", "off", "shuffled"]
    eval_modes = list(cfg.get("eval_modes", modes))
    eval_steps = int(cfg.get("eval_action_steps", 8))
    eval_prior_init = bool(cfg.get("eval_prior_init", True))
    eval_prior_sigma = float(cfg.get("prior_eval_sigma", 0.5))
    eval_prior_steps = int(cfg.get("eval_prior_steps", 4))
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    log_every = max(int(cfg.get("log_every_batches", 20)), 1)
    limit_train = (
        args.limit_train_batches
        if args.limit_train_batches >= 0
        else int(cfg.get("limit_train_batches", 0))
    )
    limit_val = (
        args.limit_val_batches
        if args.limit_val_batches >= 0
        else int(cfg.get("eval_limit_batches", 0))
    )
    log(
        f"action-prior flow train={len(train_records)} "
        f"val={len(val_records)} memory_params="
        f"{sum(p.numel() for p in memory_params)} lora_params="
        f"{sum(p.numel() for p in lora_params)} patched={patched} "
        f"device={device}",
        log_file,
    )

    def build_condition(moved: dict):
        batch_size_now = int(moved["action_target"].shape[0])
        with torch.no_grad():
            first_latents = moved["video_target"][:, :, 0:1].to(
                device=device, dtype=simwam.torch_dtype
            )
            condition = build_action_condition(
                simwam,
                first_frame_latents=first_latents,
                contexts=text_context.expand(batch_size_now, -1, -1),
                context_masks=text_mask.expand(batch_size_now, -1),
                proprios=moved["proprio"],
                action_horizon=action_horizon,
            )
        return condition

    def encode_memory(
        batch: dict, moved: dict, mode: str, shuffle: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict | None]:
        if mode == "off":
            return None, None, None
        out = memory_reader(
            route_bev=moved["route_bev"],
            agent_features=moved["agent_features"],
            agent_mask=moved["agent_mask"],
            proprio=moved["proprio"],
            context=moved["context"],
            visual_features=moved["visual_features"],
            logs=[str(value) for value in batch["log"]],
            memory_mode=mode,
            shuffle_seed=shuffle,
        )
        embeddings = projector(out["memory_tokens"])
        return embeddings, out["memory_token_mask"], out

    def evaluate() -> dict:
        memory_reader.eval()
        projector.eval()
        rollout_keys = list(eval_modes)
        if eval_prior_init:
            rollout_keys = rollout_keys + ["on_prior"]
        rollout_metrics = {
            mode: {"ade": [], "fde": [], "l1": []}
            for mode in rollout_keys
        }
        candidate_metrics = {
            "selected_ade": [],
            "oracle_ade": [],
            "prior_ade": [],
        }
        with torch.no_grad():
            for batch_index, batch in enumerate(val_loader):
                if limit_val > 0 and batch_index >= limit_val:
                    break
                moved = move_batch(batch, device)
                condition = build_condition(moved)
                target = moved["action_target"].float()
                batch_size_now = target.shape[0]
                noises = torch.stack(
                    [
                        deterministic_noise(
                            0, str(token), (action_horizon, 3), device
                        )
                        for token in batch["token"]
                    ],
                    dim=0,
                ).to(dtype=simwam.torch_dtype)
                for mode in eval_modes:
                    embeddings, mask, memory_out = encode_memory(
                        batch, moved, mode, shuffle_seed
                    )
                    latents = rollout_action_latents_with_memory(
                        simwam,
                        noises,
                        float(cfg.get("start_sigma", 1.0)),
                        eval_steps,
                        condition,
                        embeddings,
                        mask,
                    )
                    difference = latents[..., :2] - target[..., :2]
                    rollout_metrics[mode]["ade"].append(
                        float(torch.linalg.norm(difference, dim=-1).mean())
                    )
                    rollout_metrics[mode]["fde"].append(
                        float(
                            torch.linalg.norm(
                                difference[:, -1], dim=-1
                            ).mean()
                        )
                    )
                    rollout_metrics[mode]["l1"].append(
                        float(F.l1_loss(latents, target))
                    )
                    if mode == "on" and memory_out is not None:
                        candidates = memory_out["candidates"].float()
                        ade_matrix = torch.linalg.norm(
                            candidates[..., :2]
                            - target[:, None, :, :2],
                            dim=-1,
                        ).mean(dim=-1)
                        chosen = memory_out["scores"].float().argmax(dim=1)
                        index = torch.arange(
                            batch_size_now, device=device
                        )
                        candidate_metrics["selected_ade"].append(
                            float(
                                ade_matrix[index, chosen].mean()
                            )
                        )
                        candidate_metrics["oracle_ade"].append(
                            float(ade_matrix.min(dim=1).values.mean())
                        )
                        prior = memory_out["prior_trajectory"].float()
                        candidate_metrics["prior_ade"].append(
                            float(
                                torch.linalg.norm(
                                    prior[..., :2] - target[..., :2],
                                    dim=-1,
                                ).mean()
                            )
                        )
                        if eval_prior_init:
                            state = memory_action_state(
                                prior.to(device=device),
                                eval_prior_sigma,
                                noises.float(),
                            ).to(dtype=simwam.torch_dtype)
                            prior_latents = (
                                rollout_action_latents_with_memory(
                                    simwam,
                                    state,
                                    eval_prior_sigma,
                                    eval_prior_steps,
                                    condition,
                                    embeddings,
                                    mask,
                                )
                            )
                            prior_difference = (
                                prior_latents[..., :2] - target[..., :2]
                            )
                            rollout_metrics["on_prior"]["ade"].append(
                                float(
                                    torch.linalg.norm(
                                        prior_difference, dim=-1
                                    ).mean()
                                )
                            )
                            rollout_metrics["on_prior"]["fde"].append(
                                float(
                                    torch.linalg.norm(
                                        prior_difference[:, -1], dim=-1
                                    ).mean()
                                )
                            )
                            rollout_metrics["on_prior"]["l1"].append(
                                float(F.l1_loss(prior_latents, target))
                            )
        summary = {}
        for mode in rollout_keys:
            summary[mode] = {
                "ade": float(np.mean(rollout_metrics[mode]["ade"])),
                "fde": float(np.mean(rollout_metrics[mode]["fde"])),
                "l1": float(np.mean(rollout_metrics[mode]["l1"])),
            }
        if candidate_metrics["selected_ade"]:
            summary["candidate_selected_ade"] = float(
                np.mean(candidate_metrics["selected_ade"])
            )
            summary["candidate_oracle_ade"] = float(
                np.mean(candidate_metrics["oracle_ade"])
            )
            summary["prior_ade"] = float(
                np.mean(candidate_metrics["prior_ade"])
            )
        return summary

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        memory_reader.train()
        projector.train()
        running = {}
        batches = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader):
            if limit_train > 0 and batch_index >= limit_train:
                break
            moved = move_batch(batch, device)
            condition = build_condition(moved)
            mode = str(
                np.random.default_rng(
                    seed + epoch * 100000 + batch_index
                ).choice(modes, p=probabilities)
            )
            shuffle = seed + epoch * 100000 + batch_index
            optimizer.zero_grad(set_to_none=True)
            embeddings, mask, memory_out = encode_memory(
                batch, moved, mode, shuffle
            )
            action = moved["action_target"].to(
                device=device, dtype=simwam.torch_dtype
            )
            noise = torch.randn_like(action)
            timestep = simwam.train_action_scheduler.sample_training_t(
                action.shape[0], device, simwam.torch_dtype
            )
            noisy = simwam.train_action_scheduler.add_noise(
                action, noise, timestep
            )
            target_velocity = (
                simwam.train_action_scheduler.training_target(
                    action, noise, timestep
                )
            )
            prediction = predict_action_output_with_memory(
                simwam,
                noisy,
                timestep,
                condition,
                embeddings,
                mask,
            )
            token_mse = F.mse_loss(
                prediction.float(),
                target_velocity.float(),
                reduction="none",
            ).mean(dim=2)
            weight = simwam.train_action_scheduler.training_weight(
                timestep
            ).to(device=device, dtype=torch.float32)
            flow_loss = (token_mse.mean(dim=1) * weight).mean()
            loss = flow_weight * flow_loss
            values = {
                "loss": float(loss.detach()),
                "flow": float(flow_loss.detach()),
                "traj": 0.0,
                "select": 0.0,
                "critic": 0.0,
                "prior": 0.0,
                "mode": mode,
            }
            if memory_out is not None:
                target_actions = moved["action_target"].float()
                candidates = memory_out["candidates"].float()
                losses = F.l1_loss(
                    candidates,
                    target_actions[:, None].expand_as(candidates),
                    reduction="none",
                ).mean(dim=(-1, -2))
                best = losses.argmin(dim=1)
                scores = memory_out["scores"].float()
                trajectory_loss = losses.gather(
                    1, best[:, None]
                ).mean()
                selection_loss = F.cross_entropy(scores, best)
                normalized = (
                    losses - losses.mean(dim=1, keepdim=True)
                ) / losses.std(dim=1, keepdim=True).clamp_min(1e-6)
                critic_loss = F.mse_loss(
                    scores, -normalized.detach()
                )
                prior_loss = F.l1_loss(
                    memory_out["prior_trajectory"].float(),
                    target_actions,
                )
                loss = (
                    loss
                    + trajectory_weight * trajectory_loss
                    + selection_weight * selection_loss
                    + critic_weight * critic_loss
                    + prior_weight * prior_loss
                )
                values["loss"] = float(loss.detach())
                values["traj"] = float(trajectory_loss.detach())
                values["select"] = float(selection_loss.detach())
                values["critic"] = float(critic_loss.detach())
                values["prior"] = float(prior_loss.detach())
            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, grad_clip
                )
            )
            optimizer.step()
            values["grad"] = grad_norm
            for key, value in values.items():
                if key == "mode":
                    continue
                running[key] = running.get(key, 0.0) + value
            mode_counts = running.setdefault("counts", {})
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            mode_flow = running.setdefault("flow_by_mode", {})
            mode_flow[mode] = mode_flow.get(mode, 0.0) + float(
                flow_loss.detach()
            )
            batches += 1
            if batches % log_every == 0:
                log(
                    f"action-prior-flow epoch={epoch} "
                    f"batch={batches}/{len(train_loader)} "
                    f"loss={running['loss'] / batches:.5f} "
                    f"flow={running['flow'] / batches:.5f} "
                    f"traj={running['traj'] / batches:.5f} "
                    f"sel={running['select'] / batches:.5f} "
                    f"grad={running['grad'] / batches:.4f} "
                    f"mode={mode} elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        val_metrics = evaluate()
        record = {
            "epoch": epoch,
            "train": {
                key: (
                    value / max(batches, 1)
                    if key not in ("counts", "flow_by_mode")
                    else (
                        value
                        if key == "counts"
                        else {
                            name: value[name]
                            / max(value.get("count", 0) or 1, 1)
                            for name in value
                        }
                    )
                )
                for key, value in running.items()
            },
            "validation": val_metrics,
        }
        history.append(record)
        log(
            f"action-prior-flow epoch={epoch} "
            f"train={json.dumps(record['train'])} "
            f"val={json.dumps(val_metrics)} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        primary = float(
            val_metrics.get("on", {}).get("ade", float("inf"))
        )
        if primary < best_metric:
            best_metric = primary
            best_state = {
                "memory_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in memory_reader.state_dict().items()
                },
                "projector_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in projector.state_dict().items()
                },
                "lora_state_dict": {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in zip(
                        lora_names, lora_params
                    )
                },
            }
            log(
                f"saved best epoch={epoch} val_on_ade={primary:.6f}",
                log_file,
            )
    if best_state is not None:
        memory_reader.load_state_dict(
            best_state["memory_state_dict"], strict=True
        )
        projector.load_state_dict(
            best_state["projector_state_dict"], strict=True
        )
        with torch.no_grad():
            for name, parameter in zip(lora_names, lora_params):
                parameter.copy_(best_state["lora_state_dict"][name])
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "memory_state_dict": best_state["memory_state_dict"]
            if best_state is not None
            else memory_reader.state_dict(),
            "projector_state_dict": best_state["projector_state_dict"]
            if best_state is not None
            else projector.state_dict(),
            "lora_state_dict": best_state["lora_state_dict"]
            if best_state is not None
            else {
                name: parameter.detach().cpu()
                for name, parameter in zip(lora_names, lora_params)
            },
            "config": cfg,
            "model_config": dict(config["model"]),
            "memory_config": memory_saved,
        },
        checkpoint_file,
    )
    summary = {
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "trainable_memory_params": int(
            sum(p.numel() for p in memory_params)
        ),
        "trainable_lora_params": int(
            sum(p.numel() for p in lora_params)
        ),
        "best_val_on_ade": best_metric,
        "history": history,
        "final_validation": history[-1]["validation"] if history else {},
    }
    summary_file = resolve(output_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(
        f"saved checkpoint={checkpoint_file} "
        f"best_val_on_ade={best_metric:.6f}",
        log_file,
    )


if __name__ == "__main__":
    main()
