"""Planner-centric training and diagnostics for the action-memory interface.

Trains the ActionMemoryTower and per-layer memory adapters on a frozen
SimWAM action expert using oracle future memory, then runs a full held-out
validation with off / oracle-both / oracle-state / oracle-action / shuffled
modes to verify whether the new planner-native interface can turn memory into
action-flow improvement.
"""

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

from memwam.adapt.action_memory import (
    action_memory_parameters,
    action_memory_state_dict,
    apply_action_memory,
    build_action_memory_payload,
)
from memwam.data.episodic_memory import EpisodicMemoryBank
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
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.action_flow import (
    predict_action_output,
    rollout_action_latents,
)
from memwam.model.simwam.safety import (
    interaction_safety_terms,
    reference_safety_penalty,
)
from memwam.paths import SIMWAM_CHECKPOINT
from memwam.voi.diagnostics import paired_summary
from scripts.train.train_world_action_memory import (
    build_dataset_kwargs,
    collision_rate,
    encode_scene,
    load_encoders,
    log,
    resolve,
    stack_deterministic_noise,
    trajectory_metrics,
)


def oracle_memory_for(
    scene_keys: torch.Tensor,
    target_regs: torch.Tensor,
    target_agents: torch.Tensor,
    target_mask: torch.Tensor,
    action_target: torch.Tensor,
    *,
    static_tokens: int,
    d_model: int,
    state_mask: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    batch = int(target_regs.shape[0])
    device = target_regs.device
    memory = {
        "registers": target_regs.float().unsqueeze(1),
        "static_tokens": torch.zeros(
            batch,
            1,
            int(static_tokens),
            int(d_model),
            device=device,
            dtype=torch.float32,
        ),
        "agents": target_agents.float().unsqueeze(1),
        "future_mask": target_mask.bool().unsqueeze(1),
        "actions": action_target.float().unsqueeze(1),
        "keys": F.normalize(
            scene_keys.float(), dim=-1
        ).unsqueeze(1),
    }
    if state_mask is not None:
        memory["state_mask"] = state_mask.bool()
    if action_mask is not None:
        memory["action_mask"] = action_mask.bool()
    return memory


def shuffled_indices(batch: int, device: torch.device) -> torch.Tensor:
    if batch <= 1:
        return torch.arange(batch, device=device)
    return torch.roll(
        torch.arange(batch, device=device), shifts=1, dims=0
    )


def permute_memory(
    memory: dict[str, torch.Tensor] | None,
    perm: torch.Tensor,
) -> dict[str, torch.Tensor] | None:
    if memory is None:
        return None
    output = {}
    for key, value in memory.items():
        if (
            torch.is_tensor(value)
            and value.ndim > 0
            and int(value.shape[0]) == int(perm.numel())
        ):
            output[key] = value[perm]
        else:
            output[key] = value
    return output


def replace_memory_item(
    memory: dict[str, torch.Tensor],
    source_memory: dict[str, torch.Tensor],
    item_index: int,
    perm: torch.Tensor,
) -> dict[str, torch.Tensor]:
    output = {}
    batch = int(perm.numel())
    for key, value in memory.items():
        source = source_memory.get(key)
        if (
            torch.is_tensor(value)
            and torch.is_tensor(source)
            and value.shape == source.shape
            and value.ndim >= 2
            and int(value.shape[0]) == batch
            and int(value.shape[1]) > item_index
        ):
            updated = value.clone()
            updated[:, item_index] = source[perm, item_index]
            output[key] = updated
        else:
            output[key] = value
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/memwam/action_memory_oracle.yaml",
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--limit_train_batches", type=int, default=-1)
    parser.add_argument("--limit_val_batches", type=int, default=-1)
    parser.add_argument("--skip_eval", action="store_true")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["train"])
    training_stage = str(
        cfg.get("action_memory_stage", "joint")
    ).lower()
    memory_cfg = dict(config["action_memory"])
    output_cfg = dict(cfg["output"])
    diag_cfg = dict(config.get("diagnostics", {}))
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
    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    dataset_kwargs = build_dataset_kwargs(data_cfg)
    train_dataset = MemWAMPackedDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = MemWAMPackedDataset(
        val_records, cache_dir, **dataset_kwargs
    )
    batch_size = max(int(cfg.get("batch_size", 16)), 1)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 2)),
        pin_memory=device.type == "cuda",
        drop_last=len(train_dataset) > batch_size,
    )
    val_batch_size = max(int(cfg.get("val_batch_size", 8)), 1)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=0,
    )
    scene_encoder, _ = load_encoders(config, device)
    oracle_memory_enabled = bool(cfg.get("oracle_memory", True))
    bank = None
    target_registers_array = None
    if oracle_memory_enabled:
        target_registers_array = np.load(
            resolve(config["bank"]["target_registers"]), mmap_mode="r"
        )
    else:
        bank = EpisodicMemoryBank(
            resolve(config["bank"]["path"]),
            device,
            scene_key_dim=int(scene_encoder.key_dim),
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
    simwam.mot.detach_video_kv_for_action = False
    memory_params = apply_action_memory(simwam, memory_cfg)
    if not memory_params:
        raise RuntimeError("action_memory is disabled or failed to attach")
    for parameter in memory_params:
        parameter.requires_grad_(True)
    tower = simwam.action_memory_tower
    frozen_gate_params = 0
    if training_stage == "stage1":
        for name, parameter in tower.named_parameters():
            if name.startswith(
                ("gate_head.", "scene_match_query.", "gate_attn.")
            ):
                parameter.requires_grad_(False)
                frozen_gate_params += parameter.numel()
        memory_params = [
            parameter
            for parameter in memory_params
            if parameter.requires_grad
        ]
    adapters = [
        block.memory_adapter
        for block in simwam.action_expert.blocks
        if hasattr(block, "memory_adapter")
    ]
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    action_horizon = int(config["model"]["action_horizon"])
    action_dim = int(config["model"]["action_dim"])
    static_tokens = int(
        config.get("world_model", {}).get("static_tokens", 8)
    )
    world_d_model = int(
        config.get("world_model", {}).get("d_model", 128)
    )
    action_steps = int(
        diag_cfg.get("action_steps", cfg.get("eval_action_steps", 8))
    )
    start_sigma = float(cfg.get("start_sigma", 1.0))
    collision_tau = float(cfg.get("collision_softmin_tau", 0.15))
    collision_radius = float(cfg.get("collision_ego_radius", 1.0))
    collision_extent = float(
        cfg.get("collision_agent_extent_scale", 0.5)
    )

    def target_registers_for(packed_rows: np.ndarray) -> torch.Tensor:
        if target_registers_array is None:
            raise RuntimeError(
                "target_registers_array is only available for oracle memory"
            )
        array = np.asarray(
            target_registers_array[packed_rows], dtype=np.float32
        )
        return torch.from_numpy(array).to(device)

    def retrieve_bank_memory(
        scene_out: dict,
        logs: list[str],
        *,
        mode: str,
        top_m: int,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if bank is None:
            raise RuntimeError("episodic memory bank is not loaded")
        indices = bank.retrieve(
            scene_out["keys"],
            mode=mode,
            top_m=top_m,
            query_logs=logs if mode == "on" else None,
            generator=generator,
        )
        if indices is None:
            return None
        return bank.gather(indices)

    def build_condition(moved: dict):
        batch_now = int(moved["action_target"].shape[0])
        with torch.no_grad():
            first_latents = moved["video_target"][:, :, 0:1].to(
                device=device,
                dtype=simwam.torch_dtype,
            )
            condition = build_action_condition(
                simwam,
                first_frame_latents=first_latents,
                contexts=text_context.expand(batch_now, -1, -1),
                context_masks=text_mask.expand(batch_now, -1),
                proprios=moved["proprio"],
                action_horizon=action_horizon,
            )
        return condition

    epochs = (
        int(cfg.get("action_memory_epochs", 1))
        if args.epochs < 0
        else args.epochs
    )
    limit_train = args.limit_train_batches
    limit_val = args.limit_val_batches
    log_every = max(int(cfg.get("log_every_batches", 20)), 1)
    gate_weight = float(cfg.get("action_memory_gate_weight", 0.01))
    gate_tau = float(cfg.get("action_memory_gate_tau", 0.01))
    gate_every = max(int(cfg.get("action_memory_gate_every", 4)), 1)
    contrast_weight = float(
        cfg.get("action_memory_contrast_weight", 0.5)
    )
    shuffled_neutral_weight = float(
        cfg.get("action_memory_shuffled_neutral_weight", 1.0)
    )
    gate_samples = max(
        int(cfg.get("action_memory_gate_samples", 2)), 1
    )
    gate_pair_weight = float(
        cfg.get("action_memory_gate_pair_weight", 0.1)
    )
    item_pair_weight = float(
        cfg.get("action_memory_item_pair_weight", 0.1)
    )
    gate_l1_weight = float(
        cfg.get("action_memory_gate_l1_weight", 0.001)
    )
    gate_entropy_weight = float(
        cfg.get("action_memory_gate_entropy_weight", 0.0005)
    )
    x0_weight = float(cfg.get("action_memory_x0_weight", 0.5))
    safety_weight = float(
        cfg.get("action_memory_safety_weight", 2.0)
    )
    safety_every = max(
        int(cfg.get("action_memory_safety_every", 2)), 1
    )
    safety_margin = float(cfg.get("safety_margin", 0.5))
    safety_barrier_tau = float(
        cfg.get("safety_barrier_tau", 0.3)
    )
    if training_stage == "stage1":
        x0_weight = 0.0
        safety_weight = 0.0
        gate_weight = 0.0
        gate_pair_weight = 0.0
        item_pair_weight = 0.0
        gate_l1_weight = 0.0
        gate_entropy_weight = 0.0
    optimizer = torch.optim.AdamW(
        memory_params,
        lr=float(cfg.get("action_memory_lr", 1e-4)),
        weight_decay=float(
            cfg.get("action_memory_weight_decay", 1e-4)
        ),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    log(
        f"action-memory planner train={len(train_records)} "
        f"val={len(val_records)} tower_params="
        f"{sum(p.numel() for p in tower.parameters())} "
        f"adapter_layers={len(adapters)} adapter_params="
        f"{sum(p.numel() for adapter in adapters for p in adapter.parameters())} "
        f"oracle_memory={oracle_memory_enabled} "
        f"stage={training_stage} "
        f"frozen_gate_params={frozen_gate_params} "
        f"trainable_params={sum(p.numel() for p in memory_params)} "
        f"device={device} epochs={epochs}",
        log_file,
    )
    history = []
    for epoch in range(epochs):
        simwam.eval()
        tower.train()
        for adapter in adapters:
            adapter.train()
        running = {
            "loss": 0.0,
            "flow": 0.0,
            "base_flow": 0.0,
            "shuffled_flow": 0.0,
            "contrast": 0.0,
            "shuf_anchor": 0.0,
            "x0": 0.0,
            "safety": 0.0,
            "low_safety": 0.0,
            "gate": 0.0,
            "gate_target": 0.0,
            "gate_loss": 0.0,
            "gate_pair": 0.0,
            "item_pair": 0.0,
            "grad": 0.0,
        }
        batches = 0
        gate_batches = 0
        started = time.time()
        for index, batch in enumerate(train_loader):
            if limit_train >= 0 and index >= limit_train:
                break
            moved = move_batch(batch, device)
            condition = build_condition(moved)
            scene_out = encode_scene(scene_encoder, moved)
            action_target = moved["action_target"].float()
            if oracle_memory_enabled:
                target_regs = target_registers_for(
                    batch["packed_index"].numpy()
                )
                target_agents = moved["future_agents"].float()
                target_mask = moved["future_mask"].bool()
                memory_on = oracle_memory_for(
                    scene_out["keys"],
                    target_regs,
                    target_agents,
                    target_mask,
                    action_target,
                    static_tokens=static_tokens,
                    d_model=world_d_model,
                )
            else:
                logs = [str(name) for name in batch["log"]]
                memory_on = retrieve_bank_memory(
                    scene_out,
                    logs,
                    mode="on",
                    top_m=int(memory_cfg.get("memory_top_m", 4)),
                )
            action = moved["action_target"].to(
                device=device, dtype=simwam.torch_dtype
            )
            noise = torch.randn_like(action)
            timestep = (
                simwam.train_action_scheduler.sample_training_t(
                    action.shape[0],
                    device,
                    simwam.torch_dtype,
                )
            )
            noisy = simwam.train_action_scheduler.add_noise(
                action, noise, timestep
            )
            target_velocity = (
                simwam.train_action_scheduler.training_target(
                    action, noise, timestep
                )
            )
            weight = simwam.train_action_scheduler.training_weight(
                timestep
            ).to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            payload_on = build_action_memory_payload(
                simwam, scene_out["pooled"], memory_on
            )
            prediction = predict_action_output(
                simwam,
                noisy,
                timestep,
                condition,
                memory_payload=payload_on,
            )
            token_mse = F.mse_loss(
                prediction.float(),
                target_velocity.float(),
                reduction="none",
            ).mean(dim=2)
            flow_vec = token_mse.mean(dim=1) * weight
            flow_loss = flow_vec.mean()
            perm = shuffled_indices(int(action.shape[0]), device)
            shuffled_memory = permute_memory(memory_on, perm)
            shuffled_payload = build_action_memory_payload(
                simwam, scene_out["pooled"], shuffled_memory
            )
            shuffled_prediction = predict_action_output(
                simwam,
                noisy,
                timestep,
                condition,
                memory_payload=shuffled_payload,
            )
            shuffled_vec = (
                F.mse_loss(
                    shuffled_prediction.float(),
                    target_velocity.float(),
                    reduction="none",
                )
                .mean(dim=2)
                .mean(dim=1)
                * weight
            )
            shuffled_neutral_loss = torch.zeros((), device=device)
            if training_stage == "stage1":
                with torch.no_grad():
                    off_prediction_stage1 = predict_action_output(
                        simwam,
                        noisy,
                        timestep,
                        condition,
                        memory_payload=None,
                    )
                    off_vec_stage1 = (
                        F.mse_loss(
                            off_prediction_stage1.float(),
                            target_velocity.float(),
                            reduction="none",
                        )
                        .mean(dim=2)
                        .mean(dim=1)
                        * weight
                    )
                contrast_loss = F.softplus(
                    flow_vec - shuffled_vec.detach()
                ).mean()
                shuffled_neutral_loss = F.relu(
                    off_vec_stage1.detach() - shuffled_vec
                ).mean()
            else:
                contrast_loss = -F.logsigmoid(
                    shuffled_vec - flow_vec
                ).mean()
            sigma = (
                timestep.float()
                / float(
                    simwam.train_action_scheduler.num_train_timesteps
                )
            ).view(-1, 1, 1)
            x0_hat = noisy.float() - sigma * prediction.float()
            x0_loss = (
                (x0_hat - action_target.float())
                .pow(2)
                .mean(dim=(1, 2))
                .mean()
            )
            future_agents = moved["future_agents"].float()
            future_mask_eval = moved["future_mask"].bool()
            ref_clearance = interaction_safety_terms(
                action_target.float(),
                future_agents,
                future_mask_eval,
                margin=safety_margin,
                softmin_tau=collision_tau,
                barrier_tau=safety_barrier_tau,
                ego_radius=collision_radius,
                agent_extent_scale=collision_extent,
            )["softmin_clearance"]
            cand_clearance = interaction_safety_terms(
                x0_hat,
                future_agents,
                future_mask_eval,
                margin=safety_margin,
                softmin_tau=collision_tau,
                barrier_tau=safety_barrier_tau,
                ego_radius=collision_radius,
                agent_extent_scale=collision_extent,
            )["softmin_clearance"]
            safety_penalty = reference_safety_penalty(
                ref_clearance,
                cand_clearance,
                margin=safety_margin,
                tau=safety_barrier_tau,
            )
            safety_loss = (
                safety_penalty
                * (1.0 - sigma.view(-1))
                .clamp_min(0.0)
                .pow(2)
            ).mean()
            low_safety_loss = torch.zeros((), device=device)
            if training_stage != "stage1" and index % safety_every == 0:
                noise_low = torch.randn_like(action)
                timestep_low = (
                    simwam.train_action_scheduler.sample_training_t(
                        action.shape[0],
                        device,
                        simwam.torch_dtype,
                    )
                    * 0.25
                )
                noisy_low = simwam.train_action_scheduler.add_noise(
                    action, noise_low, timestep_low
                )
                prediction_low = predict_action_output(
                    simwam,
                    noisy_low,
                    timestep_low,
                    condition,
                    memory_payload=payload_on,
                )
                sigma_low = (
                    timestep_low.float()
                    / float(
                        simwam.train_action_scheduler.num_train_timesteps
                    )
                ).view(-1, 1, 1)
                x0_low = (
                    noisy_low.float()
                    - sigma_low * prediction_low.float()
                )
                cand_clearance_low = interaction_safety_terms(
                    x0_low,
                    future_agents,
                    future_mask_eval,
                    margin=safety_margin,
                    softmin_tau=collision_tau,
                    barrier_tau=safety_barrier_tau,
                    ego_radius=collision_radius,
                    agent_extent_scale=collision_extent,
                )["softmin_clearance"]
                safety_penalty_low = reference_safety_penalty(
                    ref_clearance,
                    cand_clearance_low,
                    margin=safety_margin,
                    tau=safety_barrier_tau,
                )
                low_safety_loss = (
                    safety_penalty_low
                    * (1.0 - sigma_low.view(-1)).clamp_min(0.0)
                ).mean()
            total = (
                flow_loss
                + contrast_weight * contrast_loss
                + x0_weight * x0_loss
                + safety_weight * (safety_loss + low_safety_loss)
            )
            if training_stage == "stage1":
                total = total + (
                    shuffled_neutral_weight * shuffled_neutral_loss
                )
            gate_loss = torch.zeros((), device=device)
            gate_pair_loss = torch.zeros((), device=device)
            item_pair_loss = torch.zeros((), device=device)
            gate_target_mean = torch.zeros((), device=device)
            base_flow_mean = torch.zeros((), device=device)
            if training_stage != "stage1" and index % gate_every == 0:
                with torch.no_grad():
                    off_prediction = predict_action_output(
                        simwam,
                        noisy,
                        timestep,
                        condition,
                        memory_payload=None,
                    )
                    off_vec = (
                        F.mse_loss(
                            off_prediction.float(),
                            target_velocity.float(),
                            reduction="none",
                        )
                        .mean(dim=2)
                        .mean(dim=1)
                        * weight
                    )
                    off_avg = off_vec.detach().clone()
                    matched_avg = flow_vec.detach().clone()
                    shuffled_avg = shuffled_vec.detach().clone()
                    for _ in range(gate_samples - 1):
                        noise_k = torch.randn_like(action)
                        timestep_k = (
                            simwam.train_action_scheduler.sample_training_t(
                                action.shape[0],
                                device,
                                simwam.torch_dtype,
                            )
                        )
                        noisy_k = (
                            simwam.train_action_scheduler.add_noise(
                                action, noise_k, timestep_k
                            )
                        )
                        target_velocity_k = (
                            simwam.train_action_scheduler.training_target(
                                action, noise_k, timestep_k
                            )
                        )
                        weight_k = (
                            simwam.train_action_scheduler.training_weight(
                                timestep_k
                            ).to(device=device, dtype=torch.float32)
                        )
                        for payload_k, accumulator in (
                            (payload_on, "matched"),
                            (shuffled_payload, "shuffled"),
                            (None, "off"),
                        ):
                            pred_k = predict_action_output(
                                simwam,
                                noisy_k,
                                timestep_k,
                                condition,
                                memory_payload=payload_k,
                            )
                            vec_k = (
                                F.mse_loss(
                                    pred_k.float(),
                                    target_velocity_k.float(),
                                    reduction="none",
                                )
                                .mean(dim=2)
                                .mean(dim=1)
                                * weight_k
                            )
                            if accumulator == "matched":
                                matched_avg = matched_avg + vec_k
                            elif accumulator == "shuffled":
                                shuffled_avg = shuffled_avg + vec_k
                            else:
                                off_avg = off_avg + vec_k
                    matched_avg = matched_avg / float(gate_samples)
                    shuffled_avg = shuffled_avg / float(gate_samples)
                    off_avg = off_avg / float(gate_samples)
                    memory_count = (
                        int(memory_on["registers"].shape[1])
                        if "registers" in memory_on
                        else 1
                    )
                    item_index = index % max(memory_count, 1)
                    corrupted_memory = replace_memory_item(
                        memory_on, memory_on, item_index, perm
                    )
                    corrupted_payload = build_action_memory_payload(
                        simwam,
                        scene_out["pooled"],
                        corrupted_memory,
                    )
                    corrupted_prediction = predict_action_output(
                        simwam,
                        noisy,
                        timestep,
                        condition,
                        memory_payload=corrupted_payload,
                    )
                    corrupted_vec = (
                        F.mse_loss(
                            corrupted_prediction.float(),
                            target_velocity.float(),
                            reduction="none",
                        )
                        .mean(dim=2)
                        .mean(dim=1)
                        * weight
                    )
                mask = payload_on["token_mask"].float()
                gate_mean = (
                    (payload_on["gate"].float() * mask).sum(dim=1)
                    / mask.sum(dim=1).clamp_min(1.0)
                ).clamp(1e-6, 1.0 - 1e-6)
                denom_off = off_avg.clamp_min(1e-6)
                denom_shuffled = shuffled_avg.clamp_min(1e-6)
                matched = matched_avg
                advantage_off = (denom_off - matched) / denom_off
                advantage_shuffled = (
                    denom_shuffled - matched
                ) / denom_shuffled
                smooth_advantage = 0.5 * (
                    advantage_off + advantage_shuffled
                )
                gate_target = torch.sigmoid(
                    smooth_advantage / gate_tau
                ).detach()
                gate_loss = F.binary_cross_entropy(
                    gate_mean, gate_target
                )
                mask_shuffled = shuffled_payload["token_mask"].float()
                gate_logit_on = (
                    payload_on["gate_logits"].float() * mask
                ).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                gate_logit_shuffled = (
                    (
                        shuffled_payload["gate_logits"].float()
                        * mask_shuffled
                    ).sum(dim=1)
                    / mask_shuffled.sum(dim=1).clamp_min(1.0)
                ).detach()
                rel_shuffled = (
                    shuffled_avg - matched_avg.detach()
                ) / shuffled_avg.clamp_min(1e-6)
                pair_push = torch.tanh(rel_shuffled / gate_tau)
                gate_pair_loss = -F.logsigmoid(
                    (gate_logit_on - gate_logit_shuffled)
                    * pair_push
                ).mean()
                item_gate_on = (
                    payload_on["gate_logits"][:, item_index].float()
                )
                item_gate_corrupted = (
                    corrupted_payload["gate_logits"][
                        :, item_index
                    ]
                    .float()
                    .detach()
                )
                rel_item = (
                    corrupted_vec - flow_vec.detach()
                ) / corrupted_vec.clamp_min(1e-6)
                item_push = torch.tanh(rel_item / gate_tau)
                item_pair_loss = -F.logsigmoid(
                    (item_gate_on - item_gate_corrupted)
                    * item_push
                ).mean()
                gate_tokens = payload_on["gate"].float().clamp(
                    1e-6, 1.0 - 1e-6
                )
                gate_entropy_tokens = -(
                    gate_tokens * gate_tokens.log()
                    + (1.0 - gate_tokens)
                    * (1.0 - gate_tokens).log()
                )
                gate_valid_count = mask.sum(dim=1).clamp_min(1.0)
                gate_l1 = (
                    (gate_tokens * mask).sum(dim=1)
                    / gate_valid_count
                ).mean()
                gate_entropy = (
                    (gate_entropy_tokens * mask).sum(dim=1)
                    / gate_valid_count
                ).mean()
                total = (
                    total
                    + gate_weight * gate_loss
                    + gate_pair_weight * gate_pair_loss
                    + item_pair_weight * item_pair_loss
                    + gate_l1_weight * gate_l1
                    + gate_entropy_weight * gate_entropy
                )
                gate_target_mean = gate_target.mean()
                base_flow_mean = off_avg.mean()
                running["base_flow"] += float(
                    base_flow_mean.detach()
                )
                running["gate_target"] += float(
                    gate_target_mean.detach()
                )
                running["gate_loss"] += float(gate_loss.detach())
                running["gate_pair"] += float(
                    gate_pair_loss.detach()
                )
                running["item_pair"] += float(
                    item_pair_loss.detach()
                )
                gate_batches += 1
            total.backward()
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    memory_params, float(cfg.get("grad_clip", 1.0))
                )
            )
            optimizer.step()
            running["loss"] += float(total.detach())
            running["flow"] += float(flow_loss.detach())
            running["shuffled_flow"] += float(shuffled_vec.mean().detach())
            running["contrast"] += float(contrast_loss.detach())
            running["shuf_anchor"] += float(
                shuffled_neutral_loss.detach()
            )
            running["x0"] += float(x0_loss.detach())
            running["safety"] += float(safety_loss.detach())
            running["low_safety"] += float(low_safety_loss.detach())
            running["gate"] += float(
                payload_on["gate"].detach().float().mean()
            )
            running["grad"] += grad
            batches += 1
            if batches % log_every == 0:
                log(
                    f"action-memory epoch={epoch} batch={batches} "
                    f"loss={running['loss'] / batches:.5f} "
                    f"flow={running['flow'] / batches:.6f} "
                    f"shuf_flow="
                    f"{running['shuffled_flow'] / batches:.6f} "
                    f"off_flow="
                    f"{running['base_flow'] / max(gate_batches, 1):.6f} "
                    f"contrast={running['contrast'] / batches:.4f} "
                    f"anchor="
                    f"{running['shuf_anchor'] / batches:.4f} "
                    f"x0={running['x0'] / batches:.4f} "
                    f"safe={running['safety'] / batches:.4f} "
                    f"lsafe="
                    f"{running['low_safety'] / batches:.4f} "
                    f"gate={running['gate'] / batches:.3f} "
                    f"g_t="
                    f"{running['gate_target'] / max(gate_batches, 1):.3f} "
                    f"g_l="
                    f"{running['gate_loss'] / max(gate_batches, 1):.4f} "
                    f"g_p="
                    f"{running['gate_pair'] / max(gate_batches, 1):.4f} "
                    f"i_p="
                    f"{running['item_pair'] / max(gate_batches, 1):.4f} "
                    f"grad={running['grad'] / batches:.4f} "
                    f"elapsed={time.time() - started:.0f}s",
                    log_file,
                )
        scheduler.step()
        train_summary = {
            key: value / max(batches, 1)
            for key, value in running.items()
        }
        train_summary["base_flow"] = (
            running["base_flow"] / max(gate_batches, 1)
        )
        train_summary["gate_target"] = (
            running["gate_target"] / max(gate_batches, 1)
        )
        train_summary["gate_loss"] = (
            running["gate_loss"] / max(gate_batches, 1)
        )
        train_summary["gate_pair"] = (
            running["gate_pair"] / max(gate_batches, 1)
        )
        train_summary["item_pair"] = (
            running["item_pair"] / max(gate_batches, 1)
        )
        history.append({"epoch": epoch, "train": train_summary})
        log(
            f"action-memory epoch={epoch} train="
            f"{json.dumps(train_summary)} "
            f"seconds={time.time() - started:.0f}",
            log_file,
        )
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)),
        exist_ok=True,
    )
    torch.save(
        {
            "action_memory_state_dict": action_memory_state_dict(simwam),
            "action_memory_config": memory_cfg,
            "model_config": dict(config["model"]),
            "config": cfg,
            "action_memory_tokens": int(tower.num_tokens),
        },
        checkpoint_file,
    )
    summary = {
        "checkpoint": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "action_memory_config": memory_cfg,
        "history": history,
    }
    summary_file = resolve(output_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)),
        exist_ok=True,
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    if args.skip_eval:
        return
    eval_log_file = resolve(
        diag_cfg.get(
            "log_file",
            "outputs/memwam_model/logs/eval_action_memory_oracle.log",
        )
    )
    if os.path.isfile(eval_log_file):
        os.remove(eval_log_file)
    eval_modes = list(
        diag_cfg.get(
            "modes",
            [
                "off",
                "oracle_both",
                "oracle_state",
                "oracle_action",
                "shuffled",
            ],
        )
    )
    accum = {
        mode: {
            "ade": [],
            "fde": [],
            "collision": [],
            "gate": [],
        }
        for mode in eval_modes
    }
    simwam.eval()
    tower.eval()
    for adapter in adapters:
        adapter.eval()
    processed = 0
    eval_started = time.time()
    with torch.no_grad():
        for batch_index, batch in enumerate(val_loader):
            if limit_val >= 0 and batch_index >= limit_val:
                break
            moved = move_batch(batch, device)
            tokens = [str(token) for token in batch["token"]]
            condition = build_condition(moved)
            scene_out = encode_scene(scene_encoder, moved)
            action_target = moved["action_target"].float()
            action_noise = stack_deterministic_noise(
                tokens,
                (action_horizon, action_dim),
                device,
                seed=0,
            ).to(dtype=simwam.torch_dtype)
            batch_now = int(action_target.shape[0])
            if oracle_memory_enabled:
                target_regs = target_registers_for(
                    batch["packed_index"].numpy()
                )
                target_agents = moved["future_agents"].float()
                target_mask = moved["future_mask"].bool()
                ones = torch.ones(
                    batch_now, 1, device=device, dtype=torch.bool
                )
                zeros = torch.zeros(
                    batch_now, 1, device=device, dtype=torch.bool
                )
                memories = {
                    "oracle_both": (
                        oracle_memory_for(
                            scene_out["keys"],
                            target_regs,
                            target_agents,
                            target_mask,
                            action_target,
                            static_tokens=static_tokens,
                            d_model=world_d_model,
                        ),
                        None,
                    ),
                    "oracle_state": (
                        oracle_memory_for(
                            scene_out["keys"],
                            target_regs,
                            target_agents,
                            target_mask,
                            action_target,
                            static_tokens=static_tokens,
                            d_model=world_d_model,
                            state_mask=ones,
                            action_mask=zeros,
                        ),
                        None,
                    ),
                    "oracle_action": (
                        oracle_memory_for(
                            scene_out["keys"],
                            target_regs,
                            target_agents,
                            target_mask,
                            action_target,
                            static_tokens=static_tokens,
                            d_model=world_d_model,
                            state_mask=zeros,
                            action_mask=ones,
                        ),
                        None,
                    ),
                }
                perm = shuffled_indices(batch_now, device)
                memories["shuffled"] = (
                    oracle_memory_for(
                        scene_out["keys"][perm],
                        target_regs[perm],
                        target_agents[perm],
                        target_mask[perm],
                        action_target[perm],
                        static_tokens=static_tokens,
                        d_model=world_d_model,
                    ),
                    None,
                )
            else:
                logs = [str(name) for name in batch["log"]]
                top_m = int(memory_cfg.get("memory_top_m", 4))
                memory_on = retrieve_bank_memory(
                    scene_out,
                    logs,
                    mode="on",
                    top_m=top_m,
                )
                memory_shuffled = permute_memory(
                    memory_on,
                    shuffled_indices(batch_now, device),
                )
                memories = {
                    "on": (memory_on, None),
                    "shuffled": (memory_shuffled, None),
                }
            for mode in eval_modes:
                if mode == "off":
                    payload = None
                elif mode == "fallback":
                    payload = None
                else:
                    memory, force_gate = memories[mode]
                    payload = build_action_memory_payload(
                        simwam,
                        scene_out["pooled"],
                        memory,
                        force_gate=force_gate,
                    )
                actions = rollout_action_latents(
                    simwam,
                    action_noise,
                    start_sigma,
                    action_steps,
                    condition,
                    memory_payload=payload,
                )
                ade, fde = trajectory_metrics(
                    actions.float(), action_target
                )
                collision = collision_rate(
                    actions,
                    moved,
                    softmin_tau=collision_tau,
                    ego_radius=collision_radius,
                    agent_extent_scale=collision_extent,
                )
                accum[mode]["ade"].extend(ade.cpu().tolist())
                accum[mode]["fde"].extend(fde.cpu().tolist())
                accum[mode]["collision"].extend(
                    collision.cpu().tolist()
                )
                if payload is not None:
                    accum[mode]["gate"].extend(
                        payload["gate"]
                        .detach()
                        .float()
                        .mean(dim=1)
                        .cpu()
                        .tolist()
                    )
            processed += batch_now
            if processed % 64 == 0 or processed == len(val_records):
                log(
                    f"action-memory eval processed={processed}/"
                    f"{len(val_records)} "
                    f"elapsed={time.time() - eval_started:.0f}s",
                    eval_log_file,
                )
    arrays = {
        mode: {
            key: np.asarray(values, dtype=np.float64)
            for key, values in entry.items()
            if values
        }
        for mode, entry in accum.items()
    }
    off = arrays["off"]
    eval_summary = {
        "checkpoint": checkpoint_file,
        "tokens": processed,
        "action_steps": action_steps,
        "modes": {},
    }
    for mode in eval_modes:
        entry = arrays[mode]
        mode_summary = {
            "ade": float(entry["ade"].mean()) if "ade" in entry else None,
            "fde": float(entry["fde"].mean()) if "fde" in entry else None,
            "collision": (
                float(entry["collision"].mean())
                if "collision" in entry
                else None
            ),
        }
        if "gate" in entry and entry["gate"].size:
            mode_summary["gate_mean"] = float(entry["gate"].mean())
        if mode != "off":
            for metric in ("ade", "fde", "collision"):
                mode_summary[f"{metric}_vs_off"] = paired_summary(
                    off[metric],
                    entry[metric],
                    lower_is_better=True,
                )
        eval_summary["modes"][mode] = mode_summary
    eval_log_file = resolve(
        diag_cfg.get(
            "log_file",
            "outputs/memwam_model/logs/eval_action_memory_oracle.log",
        )
    )
    log(
        f"action-memory eval summary={json.dumps(eval_summary)}",
        eval_log_file,
    )
    eval_summary_file = resolve(
        diag_cfg.get(
            "summary_file",
            "outputs/memwam_model/summaries/eval_action_memory_oracle.json",
        )
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(eval_summary_file)),
        exist_ok=True,
    )
    with open(eval_summary_file, "w", encoding="utf-8") as handle:
        json.dump(eval_summary, handle, indent=2)


if __name__ == "__main__":
    main()
