"""Conditional memory redundancy and decision-value gating diagnostics.

Evaluates a scene-only future predictor against memory-conditioned world
predictions, compares planner behavior under off/on/oracle memory, and reports
paired per-scene statistics, world-complementarity strata and the learned
gate coverage frontier.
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

from memwam.adapt.action_adapter import load_action_lora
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
from memwam.intervention.pairing import select_intervention_memory
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.action_flow import rollout_action_latents
from memwam.model.simwam.world_context import attach_context_tokens
from memwam.paths import SIMWAM_CHECKPOINT
from memwam.voi.diagnostics import (
    coverage_frontier,
    paired_summary,
    stratified_paired_summary,
)
from scripts.train.train_world_action_memory import (
    build_dataset_kwargs,
    collision_rate,
    encode_scene,
    load_encoders,
    load_world_bundle,
    log,
    resolve,
    retrieve_memory,
    stack_deterministic_noise,
    trajectory_metrics,
    world_forward,
)


def _per_sample_action_mse(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    return (
        prediction.float() - target.float()
    ).pow(2).mean(dim=(1, 2))


def _build_oracle_memory(
    target_regs: torch.Tensor,
    target_agents: torch.Tensor,
    target_mask: torch.Tensor,
    action_target: torch.Tensor,
    scene_keys: torch.Tensor,
    *,
    static_tokens: int,
    d_model: int,
) -> dict[str, torch.Tensor]:
    batch = int(target_regs.shape[0])
    device = target_regs.device
    return {
        "registers": target_regs.unsqueeze(1),
        "static_tokens": torch.zeros(
            batch,
            1,
            static_tokens,
            d_model,
            device=device,
        ),
        "agents": target_agents.unsqueeze(1),
        "future_mask": target_mask.unsqueeze(1),
        "actions": action_target.unsqueeze(1),
        "keys": F.normalize(scene_keys.float(), dim=-1).unsqueeze(1),
    }


def _oracle_bridge(
    bridge,
    target_regs: torch.Tensor,
    scene_out: dict,
    world_out: dict,
    scene_registers: torch.Tensor,
    memory: dict | None,
    retr_similarity: torch.Tensor,
    memory_agreement: torch.Tensor,
):
    return bridge(
        world_registers=target_regs,
        scene_summary=scene_out["pooled"],
        planning_tokens=world_out.get("planning_tokens"),
        scene_registers=scene_registers,
        retrieval_similarity=retr_similarity,
        memory_agreement=memory_agreement,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/world_action_memory.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--bins", type=int, default=0)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["train"])
    output_cfg = dict(cfg["output"])
    diag_cfg = dict(config.get("diagnostics", {}))
    log_file = resolve(
        diag_cfg.get(
            "log_file",
            "outputs/memwam_model/logs/eval_memory_complementarity.log",
        )
    )
    if os.path.isfile(log_file):
        os.remove(log_file)
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    checkpoint_path = resolve(
        args.checkpoint
        or diag_cfg.get("checkpoint")
        or output_cfg["checkpoint_file"]
    )
    payload = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if payload.get("encoders"):
        config["encoders"] = dict(payload["encoders"])
    if payload.get("bank"):
        config["bank"] = dict(payload["bank"])
    scene_encoder, _ = load_encoders(config, device)
    bank = EpisodicMemoryBank(
        resolve(config["bank"]["path"]),
        device,
        scene_key_dim=int(scene_encoder.key_dim),
    )
    target_registers_array = np.load(
        resolve(config["bank"]["target_registers"]), mmap_mode="r"
    )
    world_model, bridge, _, scene_prior, intervention_head = (
        load_world_bundle(payload, config, device)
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
    load_action_lora(
        simwam, payload, config.get("action_adapter", {})
    )
    for parameter in simwam.parameters():
        parameter.requires_grad_(False)
    simwam.mot.detach_video_kv_for_action = False
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    _, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    limit = (
        args.limit if args.limit >= 0 else int(diag_cfg.get("limit", 0))
    )
    if limit > 0:
        val_records = val_records[:limit]
    batch_size = max(
        int(
            args.batch_size
            or diag_cfg.get("batch_size")
            or cfg.get("val_batch_size", 8)
        ),
        1,
    )
    dataset = MemWAMPackedDataset(
        val_records,
        cache_dir,
        **build_dataset_kwargs(data_cfg),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    top_m = int(config["world_model"].get("memory_top_m", 4))
    action_horizon = int(config["model"]["action_horizon"])
    action_dim = int(config["model"]["action_dim"])
    start_sigma = float(cfg.get("start_sigma", 1.0))
    action_steps = (
        args.steps
        if args.steps > 0
        else int(
            diag_cfg.get(
                "action_steps", cfg.get("eval_action_steps", 8)
            )
        )
    )
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    collision_tau = float(cfg.get("collision_softmin_tau", 0.15))
    collision_radius = float(cfg.get("collision_ego_radius", 1.0))
    collision_extent = float(
        cfg.get("collision_agent_extent_scale", 0.5)
    )
    hard_candidates = int(cfg.get("hard_negative_candidates", 16))
    intervention_candidates = int(
        cfg.get("intervention_candidate_pool", 16)
    )
    intervention_action_weight = float(
        cfg.get("intervention_action_discrepancy_weight", 1.0)
    )
    intervention_agent_weight = float(
        cfg.get("intervention_agent_discrepancy_weight", 0.5)
    )
    bins = max(
        int(args.bins or diag_cfg.get("quantile_bins", 4)), 1
    )
    coverages = [
        float(value)
        for value in diag_cfg.get(
            "gate_coverages", [1.0, 0.75, 0.5, 0.25, 0.0]
        )
    ]
    result = {
        "token": [],
        "scene_world_loss": [],
        "on_world_loss": [],
        "wrong_world_loss": [],
        "scene_reg_mse": [],
        "on_reg_mse": [],
        "scene_reg_cos": [],
        "on_reg_cos": [],
        "scene_agent_nrmse": [],
        "on_agent_nrmse": [],
        "scene_action_mse": [],
        "on_action_mse": [],
        "gate_on": [],
        "gate_wrong": [],
        "value_gate_on": [],
        "value_gate_wrong": [],
        "reliability_gate_on": [],
        "value_logit_on": [],
        "off_ade": [],
        "off_fde": [],
        "off_collision": [],
        "on_ade": [],
        "on_fde": [],
        "on_collision": [],
        "oracle_memory_ade": [],
        "oracle_memory_fde": [],
        "oracle_memory_collision": [],
        "oracle_registers_ade": [],
        "oracle_registers_fde": [],
        "oracle_registers_collision": [],
        "oracle_memory_gated_ade": [],
        "oracle_memory_gated_fde": [],
        "oracle_memory_gated_collision": [],
        "oracle_registers_gated_ade": [],
        "oracle_registers_gated_fde": [],
        "oracle_registers_gated_collision": [],
        "action_scene_loss": [],
        "action_mem_loss": [],
        "action_alt_loss": [],
        "action_wrong_loss": [],
        "action_scene_mse": [],
        "action_mem_mse": [],
        "action_alt_mse": [],
        "action_wrong_mse": [],
    }
    processed = 0
    started = time.time()
    with torch.no_grad():
        for batch in loader:
            moved = move_batch(batch, device)
            tokens = [str(token) for token in batch["token"]]
            logs = [str(name) for name in batch["log"]]
            rows = len(tokens)
            first_latents = moved["video_target"][:, :, 0:1].to(
                device=device, dtype=simwam.torch_dtype
            )
            condition = build_action_condition(
                simwam,
                first_frame_latents=first_latents,
                contexts=text_context.expand(rows, -1, -1),
                context_masks=text_mask.expand(rows, -1),
                proprios=moved["proprio"],
                action_horizon=action_horizon,
            )
            scene_out = encode_scene(scene_encoder, moved)
            scene_prior_out = scene_prior(
                scene_tokens=scene_out["tokens"],
                scene_mask=scene_out["token_mask"],
                current_agents=moved["agent_features"],
                current_agent_mask=moved["agent_mask"],
            )
            scene_registers = scene_prior_out[
                "predicted_registers"
            ].detach()
            target_regs = torch.from_numpy(
                np.asarray(
                    target_registers_array[batch["packed_index"].numpy()],
                    dtype=np.float32,
                )
            ).to(device)
            target_agents = moved["future_agents"].float()
            target_mask = moved["future_mask"].bool()
            action_target = moved["action_target"].float()
            action_noise = stack_deterministic_noise(
                tokens,
                (action_horizon, action_dim),
                device,
                seed=0,
            ).to(dtype=simwam.torch_dtype)
            scene_world_vec, scene_metrics = scene_prior.world_loss(
                scene_prior_out,
                target_regs,
                target_agents,
                target_mask,
                action_target=action_target,
                action_weight=0.0,
                per_sample=True,
            )
            indices, memory = retrieve_memory(
                bank,
                scene_out["keys"],
                mode="on",
                top_m=top_m,
                query_logs=logs,
            )
            if indices is not None:
                wrong_indices = bank.hard_negative_indices(
                    scene_out["keys"],
                    target_regs,
                    top_m=top_m,
                    query_logs=logs,
                    exclude_indices=indices,
                    candidate_pool=hard_candidates,
                )
                wrong_memory = bank.gather(wrong_indices)
            else:
                wrong_memory = None
            out_on, bridge_on = world_forward(
                world_model,
                bridge,
                scene_out,
                moved,
                memory,
                scene_registers=scene_registers,
            )
            on_world_vec, on_metrics = world_model.world_loss(
                out_on,
                target_regs,
                target_agents,
                target_mask,
                per_sample=True,
            )
            out_wrong, bridge_wrong = world_forward(
                world_model,
                bridge,
                scene_out,
                moved,
                wrong_memory,
                scene_registers=scene_registers,
            )
            wrong_world_vec, _ = world_model.world_loss(
                out_wrong,
                target_regs,
                target_agents,
                target_mask,
                per_sample=True,
            )
            alt_indices = select_intervention_memory(
                bank,
                scene_out["keys"],
                target_regs,
                action_target,
                top_m=top_m,
                query_logs=logs,
                exclude_indices=indices,
                candidate_pool=intervention_candidates,
                action_discrepancy_weight=intervention_action_weight,
                target_agents=target_agents,
                target_mask=target_mask,
                agent_discrepancy_weight=intervention_agent_weight,
            )
            alt_memory = bank.gather(alt_indices)
            alt_actions = alt_memory["actions"][:, 0].float()
            out_alt, _ = world_forward(
                world_model,
                bridge,
                scene_out,
                moved,
                alt_memory,
                scene_registers=scene_registers,
            )

            def action_branch(memory_tokens, action):
                branch_out = intervention_head(
                    scene_tokens=scene_out["tokens"],
                    scene_mask=scene_out["token_mask"],
                    action_tokens=action,
                    memory_tokens=memory_tokens,
                )
                total, metrics = (
                    intervention_head.outcome_loss(
                        branch_out,
                        target_regs,
                        action_target=action,
                        action_weight=0.0,
                        per_sample=True,
                    )
                )
                return total, metrics["register_mse"]

            action_scene_loss, action_scene_mse = action_branch(
                None, action_target
            )
            action_mem_loss, action_mem_mse = action_branch(
                out_on["memory_tokens"], action_target
            )
            action_alt_loss, action_alt_mse = action_branch(
                out_on["memory_tokens"], alt_actions
            )
            action_wrong_loss, action_wrong_mse = action_branch(
                out_alt["memory_tokens"], action_target
            )
            for name, value in (
                ("action_scene_loss", action_scene_loss),
                ("action_mem_loss", action_mem_loss),
                ("action_alt_loss", action_alt_loss),
                ("action_wrong_loss", action_wrong_loss),
                ("action_scene_mse", action_scene_mse),
                ("action_mem_mse", action_mem_mse),
                ("action_alt_mse", action_alt_mse),
                ("action_wrong_mse", action_wrong_mse),
            ):
                result[name].extend(
                    value.detach().cpu().reshape(-1).tolist()
                )
            result["token"].extend(tokens)
            result["scene_world_loss"].extend(
                scene_world_vec.detach().cpu().tolist()
            )
            result["on_world_loss"].extend(
                on_world_vec.detach().cpu().tolist()
            )
            result["wrong_world_loss"].extend(
                wrong_world_vec.detach().cpu().tolist()
            )
            for name, source in (
                ("scene_reg_mse", scene_metrics["register_mse"]),
                ("on_reg_mse", on_metrics["register_mse"]),
                ("scene_reg_cos", scene_metrics["register_cos"]),
                ("on_reg_cos", on_metrics["register_cos"]),
                ("scene_agent_nrmse", scene_metrics["agent_nrmse"]),
                ("on_agent_nrmse", on_metrics["agent_nrmse"]),
                ("scene_action_mse", scene_metrics["action_mse"]),
            ):
                result[name].extend(
                    source.detach().cpu().reshape(-1).tolist()
                )
            result["on_action_mse"].extend(
                _per_sample_action_mse(
                    out_on["predicted_action"], action_target
                )
                .detach()
                .cpu()
                .tolist()
            )
            result["gate_on"].extend(
                bridge_on["gate"].detach().cpu().reshape(-1).tolist()
            )
            result["gate_wrong"].extend(
                bridge_wrong["gate"]
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            )
            result["value_logit_on"].extend(
                bridge_on["value_logit"]
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            )
            result["value_gate_on"].extend(
                bridge_on.get("value_gate", bridge_on["gate"])
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            )
            result["value_gate_wrong"].extend(
                bridge_wrong.get("value_gate", bridge_wrong["gate"])
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            )
            result["reliability_gate_on"].extend(
                bridge_on.get("reliability_gate", bridge_on["gate"])
                .detach()
                .cpu()
                .reshape(-1)
                .tolist()
            )

            def record_planner(prefix: str, mode_condition) -> None:
                actions = rollout_action_latents(
                    simwam,
                    action_noise,
                    start_sigma,
                    action_steps,
                    mode_condition,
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
                result[f"{prefix}_ade"].extend(ade.cpu().tolist())
                result[f"{prefix}_fde"].extend(fde.cpu().tolist())
                result[f"{prefix}_collision"].extend(
                    collision.cpu().tolist()
                )

            record_planner("off", condition)
            on_condition = attach_context_tokens(
                condition,
                bridge_on["ungated_context_tokens"],
                bridge_on["context_mask"],
                context_gate=bridge_on["gate"],
            )
            record_planner("on", on_condition)

            retrieval_similarity = (
                F.cosine_similarity(
                    scene_out["keys"].float().unsqueeze(1),
                    memory["keys"].float(),
                    dim=-1,
                )
                if memory is not None
                else torch.zeros(
                    (rows, top_m), device=device
                )
            )
            memory_agreement = F.cosine_similarity(
                out_on["predicted_registers"].float().flatten(1),
                out_on["memory_registers"].float().flatten(1),
                dim=-1,
            ).unsqueeze(-1)
            oracle_memory = _build_oracle_memory(
                target_regs,
                target_agents,
                target_mask,
                action_target,
                scene_out["keys"],
                static_tokens=int(world_model.static_tokens),
                d_model=int(world_model.d_model),
            )
            out_oracle_memory, bridge_oracle_memory = world_forward(
                world_model,
                bridge,
                scene_out,
                moved,
                oracle_memory,
                scene_registers=scene_registers,
            )
            oracle_memory_condition = attach_context_tokens(
                condition,
                bridge_oracle_memory.get(
                    "ungated_context_tokens",
                    bridge_oracle_memory["context_tokens"],
                ),
                bridge_oracle_memory["context_mask"],
            )
            record_planner(
                "oracle_memory", oracle_memory_condition
            )
            bridge_oracle_regs = _oracle_bridge(
                bridge,
                target_regs,
                scene_out,
                out_on,
                scene_registers,
                memory,
                retrieval_similarity,
                memory_agreement,
            )
            oracle_regs_condition = attach_context_tokens(
                condition,
                bridge_oracle_regs.get(
                    "ungated_context_tokens",
                    bridge_oracle_regs["context_tokens"],
                ),
                bridge_oracle_regs["context_mask"],
            )
            record_planner("oracle_registers", oracle_regs_condition)
            oracle_memory_gated_condition = attach_context_tokens(
                condition,
                bridge_oracle_memory["ungated_context_tokens"],
                bridge_oracle_memory["context_mask"],
                context_gate=bridge_oracle_memory["gate"],
            )
            record_planner(
                "oracle_memory_gated", oracle_memory_gated_condition
            )
            oracle_regs_gated_condition = attach_context_tokens(
                condition,
                bridge_oracle_regs["ungated_context_tokens"],
                bridge_oracle_regs["context_mask"],
                context_gate=bridge_oracle_regs["gate"],
            )
            record_planner(
                "oracle_registers_gated",
                oracle_regs_gated_condition,
            )

            processed += rows
            elapsed = time.time() - started
            log(
                f"complementarity processed={processed}/{len(val_records)} "
                f"elapsed={elapsed:.0f}s",
                log_file,
            )
    arrays = {
        key: np.asarray(values, dtype=np.float64)
        for key, values in result.items()
        if key != "token"
    }
    scene_world = arrays["scene_world_loss"]
    on_world = arrays["on_world_loss"]
    world_gain = scene_world - on_world
    world_rel_gain = world_gain / np.maximum(scene_world, 1e-6)
    action_gain = (
        arrays["action_scene_loss"] - arrays["action_mem_loss"]
    )
    action_mse_gain = (
        arrays["action_scene_mse"] - arrays["action_mem_mse"]
    )
    planner_metrics = {}
    for mode in (
        "off",
        "on",
        "oracle_memory",
        "oracle_registers",
        "oracle_memory_gated",
        "oracle_registers_gated",
    ):
        entry = {}
        for metric in ("ade", "fde", "collision"):
            values = arrays[f"{mode}_{metric}"]
            entry[metric] = float(values.mean())
            if mode != "off":
                entry[f"{metric}_vs_off"] = paired_summary(
                    arrays[f"off_{metric}"],
                    values,
                    lower_is_better=True,
                )
        planner_metrics[mode] = entry
    summary = {
        "checkpoint": checkpoint_path,
        "tokens": processed,
        "action_steps": action_steps,
        "world_redundancy": {
            "scene_world_loss_mean": float(scene_world.mean()),
            "on_world_loss_mean": float(on_world.mean()),
            "wrong_world_loss_mean": float(
                arrays["wrong_world_loss"].mean()
            ),
            "world_gain_mean": float(world_gain.mean()),
            "world_rel_gain_mean": float(world_rel_gain.mean()),
            "world_gain_positive_fraction": float(
                np.mean(world_gain > 0.0)
            ),
            "world_rel_gain_positive_fraction": float(
                np.mean(world_rel_gain > 0.0)
            ),
            "gate_world_rel_gain_corr": (
                float(np.corrcoef(arrays["gate_on"], world_rel_gain)[0, 1])
                if np.std(arrays["gate_on"]) > 1e-12
                and np.std(world_rel_gain) > 1e-12
                else 0.0
            ),
            "wrong_world_rel_gain_mean": float(
                np.mean(
                    (scene_world - arrays["wrong_world_loss"])
                    / np.maximum(scene_world, 1e-6)
                )
            ),
            "scene_reg_mse_mean": float(
                arrays["scene_reg_mse"].mean()
            ),
            "on_reg_mse_mean": float(arrays["on_reg_mse"].mean()),
            "scene_reg_cos_mean": float(
                arrays["scene_reg_cos"].mean()
            ),
            "on_reg_cos_mean": float(arrays["on_reg_cos"].mean()),
            "scene_agent_nrmse_mean": float(
                arrays["scene_agent_nrmse"].mean()
            ),
            "on_agent_nrmse_mean": float(
                arrays["on_agent_nrmse"].mean()
            ),
            "scene_action_mse_mean": float(
                arrays["scene_action_mse"].mean()
            ),
            "on_action_mse_mean": float(
                arrays["on_action_mse"].mean()
            ),
            "gate_on_mean": float(arrays["gate_on"].mean()),
            "gate_wrong_mean": float(
                arrays["gate_wrong"].mean()
            ),
            "value_gate_on_mean": float(
                arrays["value_gate_on"].mean()
            ),
            "value_gate_wrong_mean": float(
                arrays["value_gate_wrong"].mean()
            ),
            "reliability_gate_on_mean": float(
                arrays["reliability_gate_on"].mean()
            ),
        },
        "action_intervention": {
            "scene_action_loss_mean": float(
                arrays["action_scene_loss"].mean()
            ),
            "memory_action_loss_mean": float(
                arrays["action_mem_loss"].mean()
            ),
            "alt_action_loss_mean": float(
                arrays["action_alt_loss"].mean()
            ),
            "wrong_memory_loss_mean": float(
                arrays["action_wrong_loss"].mean()
            ),
            "action_loss_gain_mean": float(action_gain.mean()),
            "action_loss_positive_fraction": float(
                np.mean(action_gain > 0.0)
            ),
            "scene_action_mse_mean": float(
                arrays["action_scene_mse"].mean()
            ),
            "memory_action_mse_mean": float(
                arrays["action_mem_mse"].mean()
            ),
            "alt_action_mse_mean": float(
                arrays["action_alt_mse"].mean()
            ),
            "wrong_memory_mse_mean": float(
                arrays["action_wrong_mse"].mean()
            ),
            "action_mse_gain_mean": float(action_mse_gain.mean()),
            "action_mse_positive_fraction": float(
                np.mean(action_mse_gain > 0.0)
            ),
            "gate_action_mse_gain_corr": (
                float(
                    np.corrcoef(
                        arrays["gate_on"], action_mse_gain
                    )[0, 1]
                )
                if np.std(arrays["gate_on"]) > 1e-12
                and np.std(action_mse_gain) > 1e-12
                else 0.0
            ),
        },
        "planner_modes": planner_metrics,
        "stratified": {
            "by_world_complementarity_ade": stratified_paired_summary(
                world_gain,
                arrays["off_ade"],
                arrays["on_ade"],
                bins=bins,
                lower_is_better=True,
            ),
            "by_action_complementarity_ade": stratified_paired_summary(
                action_mse_gain,
                arrays["off_ade"],
                arrays["on_ade"],
                bins=bins,
                lower_is_better=True,
            ),
            "by_world_complementarity_fde": stratified_paired_summary(
                world_gain,
                arrays["off_fde"],
                arrays["on_fde"],
                bins=bins,
                lower_is_better=True,
            ),
            "by_scene_uncertainty_ade": stratified_paired_summary(
                scene_world,
                arrays["off_ade"],
                arrays["on_ade"],
                bins=bins,
                lower_is_better=True,
            ),
            "by_gate_score_ade": stratified_paired_summary(
                arrays["gate_on"],
                arrays["off_ade"],
                arrays["on_ade"],
                bins=bins,
                lower_is_better=True,
            ),
        },
        "coverage_frontier": {
            "gate_ade": coverage_frontier(
                arrays["gate_on"],
                arrays["off_ade"],
                arrays["on_ade"],
                coverages=coverages,
                lower_is_better=True,
            ),
            "gate_fde": coverage_frontier(
                arrays["gate_on"],
                arrays["off_fde"],
                arrays["on_fde"],
                coverages=coverages,
                lower_is_better=True,
            ),
            "gate_collision": coverage_frontier(
                arrays["gate_on"],
                arrays["off_collision"],
                arrays["on_collision"],
                coverages=coverages,
                lower_is_better=True,
            ),
            "world_gain_ade_oracle_analysis": coverage_frontier(
                world_gain,
                arrays["off_ade"],
                arrays["on_ade"],
                coverages=coverages,
                lower_is_better=True,
            ),
        },
    }
    log(
        f"world_redundancy={json.dumps(summary['world_redundancy'])}",
        log_file,
    )
    log(
        f"action_intervention={json.dumps(summary['action_intervention'])}",
        log_file,
    )
    log(
        f"planner_modes={json.dumps(summary['planner_modes'])}",
        log_file,
    )
    log(
        f"coverage_frontier={json.dumps(summary['coverage_frontier'])}",
        log_file,
    )
    log(
        f"stratified={json.dumps(summary['stratified'])}",
        log_file,
    )
    summary_file = resolve(
        args.out
        or diag_cfg.get(
            "summary_file",
            "outputs/memwam_model/summaries/eval_memory_complementarity.json",
        )
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"saved {summary_file}", log_file)


if __name__ == "__main__":
    main()
