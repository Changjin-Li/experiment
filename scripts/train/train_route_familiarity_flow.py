"""Train the route-familiarity memory reader against frozen SimWAM flow."""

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

from memwam.data.action_utils import denormalize_action_poses_torch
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
from memwam.model.memory.route_familiarity import RouteFamiliarityReader
from memwam.model.simwam.memory_flow import (
    MemoryKVCacheProjector,
    attach_memory_kv,
    predict_memory_action_output,
    rollout_memory_action_latents,
)
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.rollout import deterministic_noise
from memwam.model.simwam.safety import (
    interaction_safety_metrics,
    interaction_safety_terms,
    reference_safety_penalty,
)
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


def load_reader_bank(path: str) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    with np.load(path, allow_pickle=True) as payload:
        data = {key: np.asarray(payload[key]) for key in payload.files}
    bank = {
        "bank_keys": data["keys"],
        "bank_traj": data["traj"],
        "bank_frenet": data["frenet"],
        "bank_static": data["static"],
        "bank_route_points": data["route_points"],
        "bank_route_speeds": data["route_speeds"],
        "bank_log_ids": data["log_ids"],
    }
    log_names = [str(name) for name in data["log_names"].tolist()]
    log_to_id = {name: index for index, name in enumerate(log_names)}
    return bank, log_to_id


def build_reader_config(
    config: dict, bank_meta: dict[str, int] | None = None
) -> dict:
    model_dims = dict(config["model"])
    reader_cfg = dict(config["reader"])
    return {
        "d_model": int(reader_cfg.get("d_model", 128)),
        "heads": int(reader_cfg.get("heads", 4)),
        "dropout": float(reader_cfg.get("dropout", 0.05)),
        "key_dim": int(reader_cfg.get("key_dim", 128)),
        "retrieval_top_m": int(reader_cfg.get("retrieval_top_m", 8)),
        "retrieval_temperature": float(
            reader_cfg.get("retrieval_temperature", 0.07)
        ),
        "route_points": int(model_dims.get("route_points", 81)),
        "route_stride": int(reader_cfg.get("route_stride", 3)),
        "route_bev_channels": int(
            model_dims.get("route_in_channels", 8)
        ),
        "route_bev_patch": int(model_dims.get("route_patch_size", 8)),
        "agent_dim": int(model_dims.get("agent_dim", 11)),
        "max_agents": int(model_dims.get("max_agents", 8)),
        "proprio_dim": int(model_dims.get("proprio_dim", 8)),
        "context_dim": int(model_dims.get("context_dim", 9)),
        "visual_dim": int(model_dims.get("visual_dim", 7055)),
        "use_visual": bool(
            config.get("route_memory", {}).get("use_visual", True)
        ),
        "scene_blocks": int(reader_cfg.get("scene_blocks", 2)),
        "visit_blocks": int(reader_cfg.get("visit_blocks", 1)),
        "action_horizon": int(model_dims["action_horizon"]),
        "action_dim": int(model_dims["action_dim"]),
        "token_gate_bias": float(reader_cfg.get("token_gate_bias", 2.0)),
    }


def build_kv_projector(config: dict, simwam):
    reader_cfg = dict(config["reader"])
    d_model = int(reader_cfg.get("d_model", 128))
    return MemoryKVCacheProjector(
        d_model=d_model,
        num_layers=int(simwam.mot.num_layers),
        attn_dim=int(simwam.mot.num_heads)
        * int(simwam.mot.attn_head_dim),
        head_dim=int(simwam.mot.attn_head_dim),
        dropout=float(reader_cfg.get("kv_dropout", 0.0)),
        rank=int(reader_cfg.get("kv_rank", 8)),
        key_scale_init=float(reader_cfg.get("kv_key_scale_init", 1.0)),
        value_scale_init=float(
            reader_cfg.get("kv_value_scale_init", 1.0)
        ),
    )


def dataset_kwargs(data_cfg: dict) -> dict:
    return {
        "route_bev_path": resolve(data_cfg["route_bev"]),
        "agent_tokens_path": resolve(data_cfg["agent_tokens"]),
        "visual_features_path": resolve(data_cfg["visual_features"]),
        "route_centerline_path": resolve(data_cfg["route_centerline"]),
        "route_keys_path": resolve(data_cfg["route_keys"]),
        "use_route_bev": True,
        "use_agents": True,
        "use_visual": True,
        "require_targets": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/route_familiarity_flow.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--limit_train_batches", type=int, default=-1)
    parser.add_argument("--limit_val_batches", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["flow"])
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

    bank, log_to_id = load_reader_bank(
        resolve(config["route_memory"]["bank_file"])
    )
    reader_kwargs = build_reader_config(config)
    reader = RouteFamiliarityReader(
        bank=bank, **reader_kwargs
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
    kwargs = dataset_kwargs(data_cfg)
    train_dataset = MemWAMPackedDataset(
        train_records, cache_dir, **kwargs
    )
    val_dataset = MemWAMPackedDataset(val_records, cache_dir, **kwargs)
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
    simwam.mot.detach_video_kv_for_action = False

    kv_projector = build_kv_projector(config, simwam).to(device)
    reader_params = [
        parameter
        for parameter in reader.parameters()
        if parameter.requires_grad
    ]
    kv_params = [
        parameter
        for parameter in kv_projector.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": reader_params,
                "lr": float(cfg.get("memory_lr", 2e-4)),
            },
            {
                "params": kv_params,
                "lr": float(cfg.get("kv_lr", 3e-4)),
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
    strategy_weight = float(cfg.get("strategy_weight", 0.05))
    safety_weight = float(cfg.get("safety_weight", 1.0))
    safety_margin = float(cfg.get("safety_margin", 0.5))
    safety_tau = float(cfg.get("safety_softmin_tau", 0.15))
    safety_barrier_tau = float(cfg.get("safety_barrier_tau", 0.3))
    safety_ego_radius = float(cfg.get("safety_ego_radius", 1.0))
    safety_extent_scale = float(
        cfg.get("safety_agent_extent_scale", 0.5)
    )
    reference_weight = float(cfg.get("safety_reference_weight", 1.0))
    reference_tolerance = float(
        cfg.get("safety_reference_tolerance", 0.0)
    )
    safety_sigma_power = float(cfg.get("safety_sigma_power", 1.0))
    strategy_safety_weight = float(
        cfg.get("strategy_safety_weight", 0.0)
    )
    selection_safety_weight = float(
        cfg.get("selection_safety_weight", 0.0)
    )
    grad_clip = float(cfg.get("grad_clip", 1.0))
    on_prob = float(cfg.get("memory_on_prob", 0.8))
    off_prob = float(cfg.get("memory_off_prob", 0.1))
    shuffled_prob = max(1.0 - on_prob - off_prob, 0.0)
    probabilities = np.asarray([on_prob, off_prob, shuffled_prob],
                               dtype=np.float64)
    probabilities = probabilities / max(probabilities.sum(), 1e-8)
    modes = ["on", "off", "shuffled"]
    eval_modes = list(cfg.get("eval_modes", modes))
    eval_steps = int(cfg.get("eval_action_steps", 8))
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
    action_horizon = int(config["model"]["action_horizon"])
    action_dim = int(config["model"]["action_dim"])
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    log(
        f"route-familiarity flow train={len(train_records)} "
        f"val={len(val_records)} bank={bank['bank_keys'].shape[0]} "
        f"reader_params={sum(p.numel() for p in reader_params)} "
        f"kv_params={sum(p.numel() for p in kv_params)} device={device}",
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

    def log_ids_from_batch(batch: dict) -> torch.Tensor:
        return torch.tensor(
            [
                log_to_id.get(str(log_name), -1)
                for log_name in batch["log"]
            ],
            device=device,
            dtype=torch.long,
        )

    def encode_memory(
        batch: dict,
        moved: dict,
        mode: str,
        shuffle: int,
    ) -> tuple[dict | None, torch.Tensor | None, torch.Tensor | None]:
        if mode == "off":
            return None, None, None
        memory_out = reader(
            route_points=moved["route_points"],
            route_speeds=moved["route_speeds"],
            route_bev=moved["route_bev"],
            agent_features=moved["agent_features"],
            agent_mask=moved["agent_mask"],
            proprio=moved["proprio"],
            context=moved["context"],
            visual_features=moved.get("visual_features"),
            route_key=moved["route_key"],
            log_ids=log_ids_from_batch(batch),
            memory_mode=mode,
            shuffle_seed=shuffle,
        )
        memory_tokens = memory_out["familiarity_memory_tokens"]
        memory_mask = memory_out["familiarity_token_mask"]
        return memory_out, memory_tokens, memory_mask

    def attach_condition(condition, mode, memory_out, memory_tokens, memory_mask):
        if memory_out is None:
            return condition
        kv_cache = kv_projector(
            memory_tokens,
            memory_mask,
            dtype=simwam.torch_dtype,
            token_gate=memory_out["familiarity_gate"],
        )
        return attach_memory_kv(condition, kv_cache)

    def evaluate() -> dict:
        reader.eval()
        kv_projector.eval()
        per_mode_ade = {mode: [] for mode in eval_modes}
        per_mode_fde = {mode: [] for mode in eval_modes}
        per_mode_l1 = {mode: [] for mode in eval_modes}
        familiarity_values = []
        gate_values = {mode: [] for mode in eval_modes}
        similarity_values = {mode: [] for mode in eval_modes}
        collision_values = {mode: [] for mode in eval_modes}
        violation_values = {mode: [] for mode in eval_modes}
        clearance_values = {mode: [] for mode in eval_modes}
        with torch.no_grad():
            for batch_index, batch in enumerate(val_loader):
                if limit_val > 0 and batch_index >= limit_val:
                    break
                moved = move_batch(batch, device)
                condition = build_condition(moved)
                target = moved["action_target"].float()
                if "familiarity" in moved:
                    familiarity_values.append(
                        moved["familiarity"].float().cpu()
                    )
                else:
                    familiarity_values.append(
                        torch.zeros(target.shape[0])
                    )
                noises = torch.stack(
                    [
                        deterministic_noise(
                            0, str(token), (action_horizon, action_dim), device
                        )
                        for token in batch["token"]
                    ],
                    dim=0,
                ).to(dtype=simwam.torch_dtype)
                for mode in eval_modes:
                    memory_out, memory_tokens, memory_mask = encode_memory(
                        batch, moved, mode, shuffle_seed
                    )
                    mode_condition = attach_condition(
                        condition,
                        mode,
                        memory_out,
                        memory_tokens,
                        memory_mask,
                    )
                    latents = rollout_memory_action_latents(
                        simwam,
                        noises,
                        float(cfg.get("start_sigma", 1.0)),
                        eval_steps,
                        mode_condition,
                    )
                    difference = latents[..., :2] - target[..., :2]
                    per_mode_ade[mode].append(
                        torch.linalg.norm(difference, dim=-1)
                        .mean(dim=-1)
                        .cpu()
                    )
                    per_mode_fde[mode].append(
                        torch.linalg.norm(
                            difference[:, -1], dim=-1
                        ).cpu()
                    )
                    per_mode_l1[mode].append(
                        F.l1_loss(
                            latents, target, reduction="none"
                        )
                        .mean(dim=(1, 2))
                        .cpu()
                    )
                    if "future_agents" in moved:
                        physical = denormalize_action_poses_torch(
                            latents.float()
                        )
                        safety_metrics = interaction_safety_metrics(
                            physical,
                            moved["future_agents"],
                            moved["future_mask"],
                            softmin_tau=safety_tau,
                            ego_radius=safety_ego_radius,
                            agent_extent_scale=safety_extent_scale,
                        )
                        violation = torch.relu(
                            safety_margin
                            - safety_metrics["softmin_clearance"]
                        )
                        collision_values[mode].append(
                            safety_metrics["collision_mask"]
                            .float()
                            .cpu()
                        )
                        violation_values[mode].append(violation.cpu())
                        clearance_values[mode].append(
                            safety_metrics["min_clearance"].cpu()
                        )
                    if memory_out is not None:
                        gate_values[mode].append(
                            memory_out["familiarity_gate_mean"]
                            .float()
                            .cpu()
                        )
                        similarity_values[mode].append(
                            memory_out["familiarity"].float().cpu()
                        )
        familiarity = torch.cat(familiarity_values)
        median = float(familiarity.median())
        familiar_mask = familiarity > median
        summary = {"familiarity_median": median}
        for mode in eval_modes:
            ade = torch.cat(per_mode_ade[mode]).numpy()
            fde = torch.cat(per_mode_fde[mode]).numpy()
            l1 = torch.cat(per_mode_l1[mode]).numpy()
            summary[mode] = {
                "ade": float(ade.mean()),
                "fde": float(fde.mean()),
                "l1": float(l1.mean()),
            }
            mask = familiar_mask.numpy()
            if mask.any() and (~mask).any():
                summary[mode]["familiar_ade"] = float(ade[mask].mean())
                summary[mode]["novel_ade"] = float(ade[~mask].mean())
            if violation_values[mode]:
                summary[mode]["mean_violation"] = float(
                    torch.cat(violation_values[mode]).mean()
                )
                summary[mode]["collision_rate"] = float(
                    torch.cat(collision_values[mode]).mean()
                )
                summary[mode]["mean_min_clearance"] = float(
                    torch.cat(clearance_values[mode]).mean()
                )
            if gate_values[mode]:
                summary[mode]["familiarity_gate_mean"] = float(
                    torch.cat(gate_values[mode]).mean()
                )
                summary[mode]["retrieval_cosine"] = float(
                    torch.cat(similarity_values[mode]).mean()
                )
        for mode in eval_modes:
            if mode == "on":
                continue
            if (
                "familiar_ade" in summary["on"]
                and "familiar_ade" in summary[mode]
            ):
                summary[f"{mode}_delta_familiar"] = (
                    summary["on"]["familiar_ade"]
                    - summary[mode]["familiar_ade"]
                )
                summary[f"{mode}_delta_novel"] = (
                    summary["on"]["novel_ade"]
                    - summary[mode]["novel_ade"]
                )
        return summary

    def group_grad_norm(parameters: list[torch.Tensor]) -> float:
        total = 0.0
        for parameter in parameters:
            if parameter.grad is not None:
                total += float(parameter.grad.detach().float().norm() ** 2)
        return total**0.5

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        reader.train()
        kv_projector.train()
        running = {
            "loss": 0.0,
            "flow": 0.0,
            "strategy": 0.0,
            "strategy_safety": 0.0,
            "safety": 0.0,
            "safety_abs": 0.0,
            "safety_cf": 0.0,
            "fam_gate": 0.0,
            "key_scale": 0.0,
            "value_scale": 0.0,
            "grad": 0.0,
            "grad_reader": 0.0,
            "grad_kv": 0.0,
        }
        flow_by_mode = {mode: 0.0 for mode in modes}
        mode_counts = {mode: 0 for mode in modes}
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
            if mode == "shuffled":
                with torch.no_grad():
                    memory_out, memory_tokens, memory_mask = encode_memory(
                        batch, moved, mode, shuffle
                    )
                    mode_condition = attach_condition(
                        condition,
                        mode,
                        memory_out,
                        memory_tokens,
                        memory_mask,
                    )
            else:
                memory_out, memory_tokens, memory_mask = encode_memory(
                    batch, moved, mode, shuffle
                )
                mode_condition = attach_condition(
                    condition, mode, memory_out, memory_tokens, memory_mask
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
            prediction = predict_memory_action_output(
                simwam, noisy, timestep, mode_condition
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
            strategy_loss = torch.zeros((), device=device)
            strategy_safety_loss = torch.zeros((), device=device)
            safety_loss = torch.zeros((), device=device)
            safety_abs = torch.zeros((), device=device)
            safety_cf = torch.zeros((), device=device)
            fam_gate_value = 0.0
            if memory_out is not None:
                fam_gate_value = float(
                    memory_out["familiarity_gate_mean"].detach().mean()
                )
            if memory_out is not None and mode == "on":
                strategy_loss = F.l1_loss(
                    memory_out["strategy_prediction"].float(),
                    moved["action_target"].float(),
                )
                loss = loss + strategy_weight * strategy_loss
            safety_active = (
                memory_out is not None
                and mode == "on"
                and "future_agents" in moved
                and (safety_weight > 0.0 or strategy_safety_weight > 0.0)
            )
            reference_terms = None
            if safety_active:
                with torch.no_grad():
                    reference_terms = interaction_safety_terms(
                        moved["action_target"].float(),
                        moved["future_agents"],
                        moved["future_mask"],
                        margin=safety_margin,
                        softmin_tau=safety_tau,
                        barrier_tau=safety_barrier_tau,
                        ego_radius=safety_ego_radius,
                        agent_extent_scale=safety_extent_scale,
                    )
            if (
                safety_active
                and strategy_safety_weight > 0.0
            ):
                strategy_terms = interaction_safety_terms(
                    memory_out["strategy_prediction"].float(),
                    moved["future_agents"],
                    moved["future_mask"],
                    margin=safety_margin,
                    softmin_tau=safety_tau,
                    barrier_tau=safety_barrier_tau,
                    ego_radius=safety_ego_radius,
                    agent_extent_scale=safety_extent_scale,
                )
                strategy_reference = reference_safety_penalty(
                    reference_terms["softmin_clearance"],
                    strategy_terms["softmin_clearance"],
                    margin=safety_margin,
                    tau=safety_barrier_tau,
                    tolerance=reference_tolerance,
                )
                strategy_safety_loss = (
                    strategy_terms["absolute"].mean()
                    + reference_weight * strategy_reference.mean()
                )
                loss = loss + strategy_safety_weight * strategy_safety_loss
            if safety_active and safety_weight > 0.0:
                sigma_frac = (
                    timestep.float()
                    / float(simwam.train_action_scheduler.num_train_timesteps)
                ).clamp(0.0, 1.0)
                sigma_view = sigma_frac.reshape(
                    -1, *([1] * (noisy.ndim - 1))
                )
                x0_on = noisy.float() - sigma_view * prediction.float()
                terms_on = interaction_safety_terms(
                    x0_on,
                    moved["future_agents"],
                    moved["future_mask"],
                    margin=safety_margin,
                    softmin_tau=safety_tau,
                    barrier_tau=safety_barrier_tau,
                    ego_radius=safety_ego_radius,
                    agent_extent_scale=safety_extent_scale,
                )
                reference_penalty = reference_safety_penalty(
                    reference_terms["softmin_clearance"],
                    terms_on["softmin_clearance"],
                    margin=safety_margin,
                    tau=safety_barrier_tau,
                    tolerance=reference_tolerance,
                )
                sample_weight = (
                    (1.0 - sigma_frac).clamp_min(0.0)
                    ** safety_sigma_power
                )
                safety_abs = (
                    sample_weight * terms_on["absolute"]
                ).mean()
                safety_cf = (
                    sample_weight * reference_penalty
                ).mean()
                safety_loss = (
                    safety_abs + reference_weight * safety_cf
                )
                loss = loss + safety_weight * safety_loss
            if loss.requires_grad:
                loss.backward()
                reader_grad = group_grad_norm(reader_params)
                kv_grad = group_grad_norm(kv_params)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        reader_params + kv_params,
                        grad_clip,
                    )
                )
                optimizer.step()
            else:
                reader_grad = 0.0
                kv_grad = 0.0
                grad_norm = 0.0
            running["loss"] += float(loss.detach())
            running["flow"] += float(flow_loss.detach())
            running["strategy"] += float(strategy_loss.detach())
            running["strategy_safety"] += float(
                strategy_safety_loss.detach()
            )
            running["safety"] += float(safety_loss.detach())
            running["safety_abs"] += float(safety_abs.detach())
            running["safety_cf"] += float(safety_cf.detach())
            running["fam_gate"] += fam_gate_value
            running["key_scale"] += float(
                kv_projector.key_scale.detach().float().mean()
            )
            running["value_scale"] += float(
                kv_projector.value_scale.detach().float().mean()
            )
            running["grad"] += grad_norm
            running["grad_reader"] += reader_grad
            running["grad_kv"] += kv_grad
            flow_by_mode[mode] += float(flow_loss.detach())
            mode_counts[mode] += 1
            batches += 1
            if batches % log_every == 0:
                log(
                    f"route-familiarity epoch={epoch} "
                    f"batch={batches}/{len(train_loader)} "
                    f"loss={running['loss'] / batches:.5f} "
                    f"flow={running['flow'] / batches:.5f} "
                    f"strategy={running['strategy'] / batches:.5f} "
                    f"strategy_safety="
                    f"{running['strategy_safety'] / batches:.5f} "
                    f"safety={running['safety'] / batches:.5f} "
                    f"safety_abs={running['safety_abs'] / batches:.5f} "
                    f"safety_cf={running['safety_cf'] / batches:.5f} "
                    f"fam_gate={running['fam_gate'] / batches:.3f} "
                    f"key_scale={running['key_scale'] / batches:.3f} "
                    f"value_scale={running['value_scale'] / batches:.3f} "
                    f"grad={running['grad'] / batches:.4f} "
                    f"g_reader={running['grad_reader'] / batches:.4f} "
                    f"g_kv={running['grad_kv'] / batches:.4f} "
                    f"mode={mode} elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        val_metrics = evaluate()
        train_summary = {
            key: value / max(batches, 1)
            for key, value in running.items()
        }
        train_summary["mode_counts"] = mode_counts
        train_summary["mode_flow"] = {
            mode: flow_by_mode[mode] / max(mode_counts[mode], 1)
            for mode in modes
        }
        record = {
            "epoch": epoch,
            "train": train_summary,
            "validation": val_metrics,
        }
        history.append(record)
        log(
            f"route-familiarity epoch={epoch} "
            f"train={json.dumps(train_summary)} "
            f"val={json.dumps(val_metrics)} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        on_metrics = val_metrics.get("on", {})
        primary = float(
            on_metrics.get("ade", float("inf"))
            + selection_safety_weight
            * on_metrics.get("mean_violation", 0.0)
        )
        if primary < best_metric:
            best_metric = primary
            best_state = {
                "reader_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in reader.state_dict().items()
                },
                "kv_projector_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in kv_projector.state_dict().items()
                },
            }
            log(
                f"saved best epoch={epoch} selection={primary:.6f} "
                f"val_on_ade={on_metrics.get('ade', float('nan')):.6f}",
                log_file,
            )
    if best_state is not None:
        reader.load_state_dict(
            best_state["reader_state_dict"], strict=True
        )
        kv_projector.load_state_dict(
            best_state["kv_projector_state_dict"], strict=True
        )
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "reader_state_dict": best_state["reader_state_dict"]
            if best_state is not None
            else reader.state_dict(),
            "kv_projector_state_dict": best_state[
                "kv_projector_state_dict"
            ]
            if best_state is not None
            else kv_projector.state_dict(),
            "reader_config": reader_kwargs,
            "config": cfg,
            "model_config": dict(config["model"]),
            "route_memory_config": dict(config["route_memory"]),
        },
        checkpoint_file,
    )
    summary = {
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "trainable_reader_params": int(
            sum(p.numel() for p in reader_params)
        ),
        "trainable_kv_params": int(sum(p.numel() for p in kv_params)),
        "selection_safety_weight": selection_safety_weight,
        "best_selection_metric": best_metric,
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
        f"best_selection_metric={best_metric:.6f}",
        log_file,
    )


if __name__ == "__main__":
    main()
