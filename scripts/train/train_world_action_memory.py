"""Train MemWAM episodic world model, bridge and Gaussian-mixture action prior."""

from __future__ import annotations

import argparse
import json
import math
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

from memwam.adapt.action_adapter import (
    apply_action_lora,
    disable_action_lora,
    lora_state_dict,
)
from memwam.data.action_utils import denormalize_action_poses_torch
from memwam.data.episodic_memory import EpisodicMemoryBank
from memwam.intervention.action_intervention import ActionInterventionHead
from memwam.intervention.pairing import select_intervention_memory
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
from memwam.model.memory.action_prior import SceneActionPrior
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.action_flow import (
    predict_action_output,
    rollout_action_latents,
)
from memwam.model.simwam.rollout import deterministic_noise
from memwam.model.simwam.safety import (
    interaction_safety_metrics,
    interaction_safety_terms,
    reference_safety_penalty,
)
from memwam.model.simwam.world_context import (
    WorldContextBridge,
    WorldImagination,
    attach_context_tokens,
)
from memwam.paths import SIMWAM_CHECKPOINT
from memwam.voi.scene_prior import ScenePriorPredictor
from scripts.train.train_episodic_encoders import (
    build_future_encoder,
    build_scene_encoder,
    log,
    resolve,
    scene_inputs,
)


def build_dataset_kwargs(data_cfg: dict) -> dict:
    return {
        "route_bev_path": resolve(data_cfg["route_bev"]),
        "agent_tokens_path": resolve(data_cfg["agent_tokens"]),
        "visual_features_path": resolve(data_cfg["visual_features"]),
        "use_route_bev": True,
        "use_agents": True,
        "use_visual": True,
        "require_targets": True,
        "include_memory_latent": False,
        "include_video_target": True,
        "video_first_frame_only": True,
    }


def load_encoders(config: dict, device: torch.device):
    screen = dict(config["encoders"])
    scene_payload = torch.load(
        resolve(screen["scene_checkpoint"]),
        map_location=device,
        weights_only=False,
    )
    future_payload = torch.load(
        resolve(screen["future_checkpoint"]),
        map_location=device,
        weights_only=False,
    )
    scene_encoder = build_scene_encoder(
        {"model": scene_payload["model_config"]},
        dict(scene_payload["config"]),
    ).to(device)
    scene_encoder.load_state_dict(scene_payload["state_dict"], strict=True)
    future_encoder = build_future_encoder(
        {"model": future_payload["model_config"]},
        dict(future_payload["config"]),
    ).to(device)
    future_encoder.load_state_dict(
        future_payload["state_dict"], strict=True
    )
    for module in (scene_encoder, future_encoder):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return scene_encoder, future_encoder


def build_world_model(config: dict, cfg: dict) -> WorldImagination:
    dims = dict(config["model"])
    return WorldImagination(
        d_model=int(cfg.get("d_model", 128)),
        key_dim=int(cfg.get("key_dim", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        blocks=int(cfg.get("blocks", 2)),
        register_tokens=int(cfg.get("register_tokens", 16)),
        static_tokens=int(cfg.get("static_tokens", 8)),
        planning_tokens=int(cfg.get("planning_tokens", 8)),
        action_horizon=int(
            cfg.get("action_horizon", dims.get("action_horizon", 8))
        ),
        action_dim=int(cfg.get("action_dim", dims.get("action_dim", 3))),
        memory_top_m=int(cfg.get("memory_top_m", 4)),
        fallback_tokens=int(cfg.get("fallback_tokens", 4)),
        group_blocks=int(cfg.get("group_blocks", 1)),
        decode_blocks=int(cfg.get("decode_blocks", 1)),
        current_agent_dim=int(cfg.get("current_agent_dim", 11)),
        current_agent_slots=int(cfg.get("current_agent_slots", 8)),
        agent_steps=int(cfg.get("agent_steps", 8)),
        agent_slots=int(cfg.get("agent_slots", 4)),
        agent_feat=int(cfg.get("agent_feat", 6)),
        agent_target_mean=cfg.get("agent_target_mean"),
        agent_target_std=cfg.get("agent_target_std"),
    )


def build_bridge(config: dict, cfg: dict) -> WorldContextBridge:
    del config
    return WorldContextBridge(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        blocks=int(cfg.get("context_blocks", 1)),
        context_dim=int(cfg.get("context_dim", 4096)),
        hidden_dim=int(cfg.get("context_hidden", 512)),
        initial_scale=float(cfg.get("context_scale_init", 1.0)),
        memory_top_m=int(cfg.get("memory_top_m", 4)),
        gate_hidden=int(cfg.get("gate_hidden", 256)),
        gate_init_bias=float(cfg.get("gate_init_bias", 1.0)),
        use_value_gate=bool(cfg.get("use_value_gate", False)),
        voi_temperature=float(cfg.get("voi_temperature", 0.05)),
        value_gate_init_bias=float(
            cfg.get("value_gate_init_bias", 2.0)
        ),
        value_gate_dropout=float(cfg.get("value_gate_dropout", 0.0)),
    )


def build_intervention_head(
    config: dict, cfg: dict | None = None
) -> ActionInterventionHead:
    dims = dict(config["model"])
    wm = dict(config.get("world_model", {}))
    icfg = dict(cfg or {})
    return ActionInterventionHead(
        d_model=int(icfg.get("d_model", wm.get("d_model", 128))),
        heads=int(icfg.get("heads", wm.get("heads", 4))),
        dropout=float(icfg.get("dropout", wm.get("dropout", 0.05))),
        blocks=int(icfg.get("blocks", wm.get("blocks", 2))),
        register_tokens=int(
            icfg.get("register_tokens", wm.get("register_tokens", 16))
        ),
        planning_tokens=int(
            icfg.get("planning_tokens", wm.get("planning_tokens", 8))
        ),
        action_horizon=int(
            icfg.get("action_horizon", dims.get("action_horizon", 8))
        ),
        action_dim=int(
            icfg.get("action_dim", dims.get("action_dim", 3))
        ),
        agent_steps=int(
            icfg.get("agent_steps", wm.get("agent_steps", 8))
        ),
        agent_slots=int(
            icfg.get("agent_slots", wm.get("agent_slots", 4))
        ),
        agent_feat=int(
            icfg.get("agent_feat", wm.get("agent_feat", 6))
        ),
        agent_target_mean=icfg.get(
            "agent_target_mean", wm.get("agent_target_mean")
        ),
        agent_target_std=icfg.get(
            "agent_target_std", wm.get("agent_target_std")
        ),
    )


def intervention_objective(
    head: ActionInterventionHead,
    scene_tokens: torch.Tensor,
    scene_mask: torch.Tensor,
    target_regs: torch.Tensor,
    action_target: torch.Tensor,
    target_agents: torch.Tensor,
    target_mask: torch.Tensor,
    out_on: dict,
    out_alt: dict,
    alt_actions: torch.Tensor,
    *,
    scene_weight: float,
    cf_weight: float,
    cf_tau: float,
    action_weight: float,
    agent_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict]:
    """Action-intervention objective with detached counterfactual baselines."""
    positive = head(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        action_tokens=action_target,
        memory_tokens=out_on["memory_tokens"],
    )
    pos_total, pos_metrics = head.outcome_loss(
        positive,
        target_regs,
        action_target=action_target,
        action_weight=action_weight,
        target_agents=target_agents,
        target_mask=target_mask,
        agent_weight=agent_weight,
    )
    scene_only = head(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        action_tokens=action_target,
        memory_tokens=None,
    )
    scene_total, scene_metrics = head.outcome_loss(
        scene_only,
        target_regs,
        action_weight=0.0,
        target_agents=target_agents,
        target_mask=target_mask,
        agent_weight=0.0,
    )
    alternate = head(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        action_tokens=alt_actions,
        memory_tokens=out_on["memory_tokens"],
    )
    alt_total, alt_metrics = head.outcome_loss(
        alternate,
        target_regs,
        action_weight=0.0,
    )
    wrong_memory = head(
        scene_tokens=scene_tokens,
        scene_mask=scene_mask,
        action_tokens=action_target,
        memory_tokens=out_alt["memory_tokens"],
    )
    wrong_total, wrong_metrics = head.outcome_loss(
        wrong_memory,
        target_regs,
        action_weight=0.0,
    )
    pos_cmp, pos_cmp_metrics = head.outcome_loss(
        positive,
        target_regs,
        action_weight=0.0,
        target_agents=target_agents,
        target_mask=target_mask,
        agent_weight=agent_weight,
    )
    scene_cmp, _ = head.outcome_loss(
        scene_only,
        target_regs,
        action_weight=0.0,
        target_agents=target_agents,
        target_mask=target_mask,
        agent_weight=agent_weight,
    )
    alt_cmp, _ = head.outcome_loss(
        alternate,
        target_regs,
        action_weight=0.0,
        target_agents=target_agents,
        target_mask=target_mask,
        agent_weight=agent_weight,
    )
    wrong_cmp, _ = head.outcome_loss(
        wrong_memory,
        target_regs,
        action_weight=0.0,
        target_agents=target_agents,
        target_mask=target_mask,
        agent_weight=agent_weight,
    )
    preference = (
        -F.logsigmoid(
            (scene_cmp.detach() - pos_cmp) / cf_tau
        )
        - F.logsigmoid((alt_cmp.detach() - pos_cmp) / cf_tau)
        - F.logsigmoid(
            (wrong_cmp.detach() - pos_cmp) / cf_tau
        )
    )
    total = (
        pos_total
        + float(scene_weight) * scene_total
        + float(cf_weight) / 3.0 * preference
    )
    _, pos_ps = head.outcome_loss(
        positive,
        target_regs,
        action_weight=0.0,
        per_sample=True,
    )
    _, scene_ps = head.outcome_loss(
        scene_only,
        target_regs,
        action_weight=0.0,
        per_sample=True,
    )
    _, alt_ps = head.outcome_loss(
        alternate,
        target_regs,
        action_weight=0.0,
        per_sample=True,
    )
    _, wrong_ps = head.outcome_loss(
        wrong_memory,
        target_regs,
        action_weight=0.0,
        per_sample=True,
    )
    metrics = {
        "pos": pos_total.detach(),
        "scene": scene_total.detach(),
        "alt": alt_total.detach(),
        "wrong": wrong_total.detach(),
        "reg_mse": pos_metrics["register_mse"],
        "scene_reg_mse": scene_metrics["register_mse"],
        "alt_reg_mse": alt_metrics["register_mse"],
        "wrong_reg_mse": wrong_metrics["register_mse"],
        "pos_mse_vec": pos_ps["register_mse"].detach(),
        "scene_mse_vec": scene_ps["register_mse"].detach(),
        "alt_mse_vec": alt_ps["register_mse"].detach(),
        "wrong_mse_vec": wrong_ps["register_mse"].detach(),
    }
    if "agent_nrmse" in pos_cmp_metrics:
        metrics["agent_nrmse"] = pos_cmp_metrics["agent_nrmse"]
    if "action_mse" in pos_metrics:
        metrics["action_mse"] = pos_metrics["action_mse"]
    if "agent_nrmse" in pos_metrics:
        metrics["agent_nrmse"] = pos_metrics["agent_nrmse"]
    return total, metrics, positive


def build_scene_prior(
    config: dict, cfg: dict | None = None
) -> ScenePriorPredictor:
    dims = dict(config["model"])
    wm = dict(config.get("world_model", {}))
    scfg = dict(cfg or {})
    return ScenePriorPredictor(
        d_model=int(scfg.get("d_model", wm.get("d_model", 128))),
        heads=int(scfg.get("heads", wm.get("heads", 4))),
        dropout=float(scfg.get("dropout", wm.get("dropout", 0.05))),
        blocks=int(scfg.get("blocks", wm.get("blocks", 2))),
        register_tokens=int(
            scfg.get("register_tokens", wm.get("register_tokens", 16))
        ),
        planning_tokens=int(
            scfg.get("planning_tokens", wm.get("planning_tokens", 8))
        ),
        action_horizon=int(
            scfg.get(
                "action_horizon",
                dims.get("action_horizon", 8),
            )
        ),
        action_dim=int(
            scfg.get("action_dim", dims.get("action_dim", 3))
        ),
        current_agent_dim=int(
            scfg.get(
                "current_agent_dim",
                wm.get("current_agent_dim", 11),
            )
        ),
        current_agent_slots=int(
            scfg.get(
                "current_agent_slots",
                wm.get("current_agent_slots", 8),
            )
        ),
        agent_steps=int(
            scfg.get("agent_steps", wm.get("agent_steps", 8))
        ),
        agent_slots=int(
            scfg.get("agent_slots", wm.get("agent_slots", 4))
        ),
        agent_feat=int(
            scfg.get("agent_feat", wm.get("agent_feat", 6))
        ),
        agent_target_mean=scfg.get(
            "agent_target_mean", wm.get("agent_target_mean")
        ),
        agent_target_std=scfg.get(
            "agent_target_std", wm.get("agent_target_std")
        ),
    )


def build_action_prior(config: dict, cfg: dict) -> SceneActionPrior:
    dims = dict(config["model"])
    return SceneActionPrior(
        d_model=int(cfg.get("d_model", 256)),
        heads=int(cfg.get("heads", 8)),
        dropout=float(cfg.get("dropout", 0.05)),
        blocks=int(cfg.get("blocks", 4)),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        condition_dim=int(cfg.get("condition_dim", 128)),
        frequency_dim=int(cfg.get("frequency_dim", 128)),
        schedule_shift=float(cfg.get("schedule_shift", 5.0)),
        num_train_timesteps=int(cfg.get("num_train_timesteps", 1000)),
        component_hidden=int(cfg.get("component_hidden", 256)),
        source_std=float(cfg.get("source_std", 0.35)),
        mixture_weight=float(cfg.get("mixture_weight", 0.1)),
        winner_temperature=float(cfg.get("winner_temperature", 0.05)),
    )


def load_world_bundle(
    payload: dict, config: dict, device: torch.device
) -> tuple[
    WorldImagination,
    WorldContextBridge,
    SceneActionPrior,
    ScenePriorPredictor,
    ActionInterventionHead,
]:
    model_config = {
        "model": dict(payload.get("model_config") or config["model"])
    }
    wm_cfg = dict(
        payload.get("world_model_config") or config["world_model"]
    )
    prior_cfg = dict(
        payload.get("action_prior_config") or config["action_prior"]
    )
    scene_prior_cfg = dict(
        payload.get("scene_prior_config")
        or config.get("scene_prior")
        or {}
    )
    intervention_cfg = dict(
        payload.get("intervention_config")
        or config.get("intervention")
        or {}
    )
    world_model = build_world_model(model_config, wm_cfg).to(device)
    world_model.load_state_dict(payload["world_state_dict"], strict=True)
    bridge = build_bridge(model_config, wm_cfg).to(device)
    bridge.load_state_dict(payload["bridge_state_dict"], strict=True)
    prior = build_action_prior(model_config, prior_cfg).to(device)
    prior.load_state_dict(payload["prior_state_dict"], strict=True)
    prior_config = dict(model_config)
    prior_config["world_model"] = wm_cfg
    scene_prior = build_scene_prior(
        prior_config, scene_prior_cfg
    ).to(device)
    if "scene_prior_state_dict" in payload:
        scene_prior.load_state_dict(
            payload["scene_prior_state_dict"], strict=True
        )
    intervention_head = build_intervention_head(
        prior_config, intervention_cfg
    ).to(device)
    if "intervention_state_dict" in payload:
        intervention_head.load_state_dict(
            payload["intervention_state_dict"], strict=True
        )
    for module in (
        world_model,
        bridge,
        prior,
        scene_prior,
        intervention_head,
    ):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return (
        world_model,
        bridge,
        prior,
        scene_prior,
        intervention_head,
    )


def encode_scene(scene_encoder, moved: dict) -> dict:
    with torch.no_grad():
        return scene_encoder(**scene_inputs(moved))


def retrieve_memory(
    bank: EpisodicMemoryBank,
    keys: torch.Tensor,
    *,
    mode: str,
    top_m: int,
    query_logs: list[str] | None = None,
    generator: torch.Generator | None = None,
):
    indices = bank.retrieve(
        keys,
        mode=mode,
        top_m=top_m,
        query_logs=query_logs,
        generator=generator,
    )
    if indices is None:
        return None, None
    return indices, bank.gather(indices)


def world_forward(
    world_model: WorldImagination,
    bridge: WorldContextBridge,
    scene_out: dict,
    moved: dict,
    memory: dict | None,
    scene_registers: torch.Tensor | None = None,
) -> tuple[dict, dict]:
    world_out = world_model(
        scene_tokens=scene_out["tokens"],
        scene_mask=scene_out["token_mask"],
        current_agents=moved["agent_features"],
        current_agent_mask=moved["agent_mask"],
        memory=memory,
    )
    batch = int(world_out["predicted_registers"].shape[0])
    if memory is not None:
        retrieval_similarity = F.cosine_similarity(
            scene_out["keys"].float().unsqueeze(1),
            memory["keys"].float(),
            dim=-1,
        )
    else:
        retrieval_similarity = torch.zeros(
            (batch, bridge.memory_top_m),
            device=world_out["predicted_registers"].device,
        )
    memory_agreement = F.cosine_similarity(
        world_out["predicted_registers"].float().flatten(1),
        world_out["memory_registers"].float().flatten(1),
        dim=-1,
    ).unsqueeze(-1)
    bridge_out = bridge(
        world_registers=world_out["predicted_registers"],
        scene_summary=scene_out["pooled"],
        planning_tokens=world_out.get("planning_tokens"),
        scene_registers=scene_registers,
        retrieval_similarity=retrieval_similarity,
        memory_agreement=memory_agreement,
    )
    return world_out, bridge_out


def prior_condition_tokens(
    scene_out: dict, world_out: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    scene_tokens = scene_out["tokens"].float()
    registers = world_out["predicted_registers"].float()
    planning = world_out.get("planning_tokens")
    summary = scene_out["pooled"].float().unsqueeze(1)
    token_parts = [scene_tokens, registers]
    extra = registers.shape[1] + 1
    if planning is not None:
        token_parts.append(planning.float())
        extra = extra + planning.shape[1]
    token_parts.append(summary)
    tokens = torch.cat(token_parts, dim=1)
    batch = scene_tokens.shape[0]
    tail = torch.ones(
        (batch, extra),
        device=tokens.device,
        dtype=torch.bool,
    )
    mask = torch.cat([scene_out["token_mask"].bool(), tail], dim=1)
    return tokens, mask


def context_for_training(
    bridge_out: dict, gate_active: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return memory context tokens, mask and gate for logit-bias injection.

    The gate is applied as an additive attention-logit bias when the tokens are
    attached, so a closed gate removes their softmax mass instead of only
    scaling their values. During gate warm-up only the detached reliability
    gate is used, matching the legacy warm-up behavior.
    """
    tokens = bridge_out["ungated_context_tokens"]
    mask = bridge_out["context_mask"]
    if gate_active:
        gate = bridge_out["gate"]
    else:
        gate = bridge_out["reliability_gate"].detach()
    return tokens, mask, gate


def exemplar_actions(
    memory: dict | None,
    batch: int,
    horizon: int,
    action_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if memory is None:
        return torch.zeros(
            batch, 0, horizon, action_dim, device=device
        )
    return memory["actions"].float()


def stack_deterministic_noise(
    tokens: list[str],
    shape: tuple[int, ...],
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    return torch.stack(
        [
            deterministic_noise(int(seed), token, shape, device)
            for token in tokens
        ],
        dim=0,
    )


def trajectory_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    diff = prediction[..., :2] - target[..., :2]
    ade = torch.linalg.norm(diff, dim=-1).mean(dim=-1)
    fde = torch.linalg.norm(diff[:, -1], dim=-1)
    return ade, fde


def world_agent_metrics(
    world_model: WorldImagination,
    prediction: torch.Tensor,
    target_agents: torch.Tensor,
    target_mask: torch.Tensor,
    reference_agents: torch.Tensor | None = None,
) -> dict[str, float]:
    mask = target_mask.bool().unsqueeze(-1).float()
    denominator = mask.sum().clamp_min(1.0) * float(
        prediction.shape[-1]
    )
    normalized_target = world_model.normalize_agents(target_agents)
    normalized_error = (
        (prediction.float() - normalized_target).pow(2) * mask
    ).sum() / denominator
    raw_prediction = world_model.denormalize_agents(prediction)
    raw_error = (
        (raw_prediction - target_agents.float()).pow(2) * mask
    ).sum() / denominator
    result = {
        "agent_nrmse": float(normalized_error.sqrt()),
        "agent_rmse": float(raw_error.sqrt()),
    }
    if reference_agents is not None:
        reference_error = (
            (reference_agents.float() - target_agents.float()).pow(2)
            * mask
        ).sum() / denominator
        result["reference_rmse"] = float(reference_error.sqrt())
    return result


def collision_rate(
    normalized_pose: torch.Tensor,
    moved: dict,
    *,
    softmin_tau: float,
    ego_radius: float,
    agent_extent_scale: float,
) -> torch.Tensor:
    if "future_agents" not in moved:
        return torch.zeros(normalized_pose.shape[0])
    physical = denormalize_action_poses_torch(normalized_pose.float())
    metrics = interaction_safety_metrics(
        physical,
        moved["future_agents"],
        moved["future_mask"],
        softmin_tau=softmin_tau,
        ego_radius=ego_radius,
        agent_extent_scale=agent_extent_scale,
    )
    return metrics["collision_mask"].float().cpu()


def grad_norm(parameters: list[torch.Tensor]) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().norm() ** 2)
    return total**0.5


def parameters_list(*modules: torch.nn.Module) -> list[torch.Tensor]:
    return [
        parameter
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/world_action_memory.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--warmup_epochs", type=int, default=-1)
    parser.add_argument("--joint_epochs", type=int, default=-1)
    parser.add_argument("--limit_train_batches", type=int, default=-1)
    parser.add_argument("--limit_val_batches", type=int, default=-1)
    parser.add_argument(
        "--skip_warmup", action="store_true"
    )
    parser.add_argument("--resume", default="")
    parser.add_argument("--prior_epochs", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    bank_cfg = dict(config["bank"])
    wm_cfg = dict(config["world_model"])
    prior_cfg = dict(config["action_prior"])
    cfg = dict(config["train"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(output_cfg["log_file"])
    if os.path.isfile(log_file) and not args.resume:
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
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=max(int(cfg.get("val_batch_size", 8)), 1),
        shuffle=False,
        num_workers=0,
    )
    scene_encoder, future_encoder = load_encoders(config, device)
    bank = EpisodicMemoryBank(
        resolve(bank_cfg["path"]),
        device,
        scene_key_dim=int(scene_encoder.key_dim),
    )
    target_registers_array = np.load(
        resolve(bank_cfg["target_registers"]), mmap_mode="r"
    )
    world_model = build_world_model(config, wm_cfg).to(device)
    bridge = build_bridge(config, wm_cfg).to(device)
    prior = build_action_prior(config, prior_cfg).to(device)
    scene_prior_cfg = dict(config.get("scene_prior", {}))
    scene_prior = build_scene_prior(config, scene_prior_cfg).to(device)
    intervention_cfg = dict(config.get("intervention", {}))
    intervention_head = build_intervention_head(
        config, intervention_cfg
    ).to(device)
    if args.resume:
        resume_payload = torch.load(
            resolve(args.resume),
            map_location=device,
            weights_only=False,
        )
        world_model.load_state_dict(
            resume_payload["world_state_dict"], strict=True
        )
        bridge.load_state_dict(
            resume_payload["bridge_state_dict"], strict=True
        )
        prior.load_state_dict(
            resume_payload["prior_state_dict"], strict=True
        )
        if "scene_prior_state_dict" in resume_payload:
            scene_prior.load_state_dict(
                resume_payload["scene_prior_state_dict"], strict=True
            )
        if "intervention_state_dict" in resume_payload:
            intervention_head.load_state_dict(
                resume_payload["intervention_state_dict"],
                strict=True,
            )
        log(f"resumed from {resolve(args.resume)}", log_file)
    world_params = parameters_list(world_model)
    bridge_params = parameters_list(bridge)
    prior_params = parameters_list(prior)
    scene_prior_params = parameters_list(scene_prior)
    intervention_params = parameters_list(intervention_head)
    top_m = int(wm_cfg.get("memory_top_m", 4))
    action_horizon = int(config["model"]["action_horizon"])
    action_dim = int(config["model"]["action_dim"])
    cf_tau = float(cfg.get("cf_temperature", 0.2))
    memory_only_weight = float(cfg.get("memory_only_weight", 0.5))
    world_cf_weight = float(cfg.get("world_cf_weight", 0.5))
    action_loss_weight = float(cfg.get("action_loss_weight", 0.5))
    action_future_weight = float(
        cfg.get("action_future_weight", 0.2)
    )
    scene_prior_weight = float(cfg.get("scene_prior_weight", 1.0))
    scene_prior_action_weight = float(
        cfg.get("scene_prior_action_weight", 0.5)
    )
    scene_prior_lr = float(
        cfg.get("scene_prior_lr", cfg.get("world_lr", 3e-4))
    )
    intervention_weight = float(cfg.get("intervention_weight", 0.5))
    intervention_cf_weight = float(
        cfg.get("intervention_cf_weight", 0.5)
    )
    intervention_scene_weight = float(
        cfg.get("intervention_scene_weight", 0.5)
    )
    intervention_action_weight = float(
        cfg.get("intervention_action_weight", 0.5)
    )
    intervention_lr = float(
        cfg.get("intervention_lr", cfg.get("world_lr", 3e-4))
    )
    intervention_candidate_pool = int(
        cfg.get("intervention_candidate_pool", 16)
    )
    intervention_action_discrepancy_weight = float(
        cfg.get("intervention_action_discrepancy_weight", 1.0)
    )
    intervention_agent_discrepancy_weight = float(
        cfg.get("intervention_agent_discrepancy_weight", 0.5)
    )
    intervention_agent_weight = float(
        cfg.get("intervention_agent_weight", 0.5)
    )
    world_distill_weight = float(cfg.get("world_distill_weight", 0.3))
    planning_distill_weight = float(
        cfg.get("planning_distill_weight", 0.2)
    )
    voi_enabled = bool(wm_cfg.get("use_value_gate", False))
    voi_temperature = float(wm_cfg.get("voi_temperature", 0.05))
    voi_loss_weight = float(
        cfg.get("voi_loss_weight", cfg.get("gate_loss_weight", 0.5))
    )
    voi_rank_weight = float(cfg.get("voi_rank_weight", 0.5))
    voi_action_weight = float(cfg.get("voi_action_weight", 1.0))
    voi_safety_weight = float(cfg.get("voi_safety_weight", 1.0))
    voi_entropy_weight = float(cfg.get("voi_entropy_weight", 0.01))
    voi_gate_l1_weight = float(cfg.get("voi_gate_l1_weight", 0.01))
    voi_world_weight = float(cfg.get("voi_world_weight", 1.0))
    voi_flow_weight = float(cfg.get("voi_flow_weight", 1.0))
    use_hard_negatives = bool(
        cfg.get("use_hard_negatives", voi_enabled)
    )
    hard_negative_candidates = int(
        cfg.get("hard_negative_candidates", 16)
    )
    voi_gate_warmup_batches = int(
        cfg.get("voi_gate_warmup_batches", 0)
    )
    grad_clip = float(cfg.get("grad_clip", 1.0))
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
    log_every = max(int(cfg.get("log_every_batches", 20)), 1)

    def target_registers_for(packed_rows: np.ndarray) -> torch.Tensor:
        array = np.asarray(
            target_registers_array[packed_rows], dtype=np.float32
        )
        return torch.from_numpy(array).to(device)

    oracle_memory_enabled = bool(cfg.get("oracle_memory", False))

    def oracle_memory_for(
        scene_out: dict,
        target_regs: torch.Tensor,
        target_agents: torch.Tensor,
        target_mask: torch.Tensor,
        action_target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_now = int(target_regs.shape[0])
        return {
            "registers": target_regs.float().unsqueeze(1),
            "static_tokens": torch.zeros(
                batch_now,
                1,
                int(world_model.static_tokens),
                int(world_model.d_model),
                device=device,
                dtype=torch.float32,
            ),
            "agents": target_agents.float().unsqueeze(1),
            "future_mask": target_mask.bool().unsqueeze(1),
            "actions": action_target.float().unsqueeze(1),
            "keys": F.normalize(
                scene_out["keys"].float(), dim=-1
            ).unsqueeze(1),
        }

    log(
        f"memwam train={len(train_records)} val={len(val_records)} "
        f"bank={len(bank)} world_params={sum(p.numel() for p in world_params)} "
        f"bridge_params={sum(p.numel() for p in bridge_params)} "
        f"prior_params={sum(p.numel() for p in prior_params)} "
        f"scene_prior_params={sum(p.numel() for p in scene_prior_params)} "
        f"intervention_params={sum(p.numel() for p in intervention_params)} "
        f"value_gate={voi_enabled} oracle_memory={oracle_memory_enabled} "
        f"device={device}",
        log_file,
    )

    warmup_epochs = (
        int(cfg.get("warmup_epochs", 2))
        if args.warmup_epochs < 0
        else args.warmup_epochs
    )
    if args.skip_warmup:
        warmup_epochs = 0
    warmup_history = []
    if warmup_epochs > 0:
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": world_params,
                    "lr": float(cfg.get("world_lr", 3e-4)),
                },
                {
                    "params": scene_prior_params,
                    "lr": scene_prior_lr,
                },
                {
                    "params": intervention_params,
                    "lr": intervention_lr,
                },
            ],
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(warmup_epochs, 1)
        )
        for epoch in range(warmup_epochs):
            world_model.train()
            scene_prior.train()
            intervention_head.train()
            running = {
                "loss": 0.0,
                "world": 0.0,
                "register_mse": 0.0,
                "register_cos": 0.0,
                "agent_nrmse": 0.0,
                "memory_mse": 0.0,
                "cf_gap": 0.0,
                "scene": 0.0,
                "inter": 0.0,
                "action_pre": 0.0,
            }
            batches = 0
            started = time.time()
            for index, batch in enumerate(train_loader):
                if limit_train > 0 and index >= limit_train:
                    break
                moved = move_batch(batch, device)
                scene_out = encode_scene(scene_encoder, moved)
                indices, memory = retrieve_memory(
                    bank,
                    scene_out["keys"],
                    mode="on",
                    top_m=top_m,
                    query_logs=[str(name) for name in batch["log"]],
                )
                generator = torch.Generator(device=device)
                generator.manual_seed(
                    seed + epoch * 100000 + index
                )
                target_regs = target_registers_for(
                    batch["packed_index"].numpy()
                )
                target_agents = moved["future_agents"].float()
                target_mask = moved["future_mask"].bool()
                if oracle_memory_enabled:
                    memory = oracle_memory_for(
                        scene_out,
                        target_regs,
                        target_agents,
                        target_mask,
                        moved["action_target"],
                    )
                wrong_indices = torch.randint(
                    0,
                    len(bank),
                    indices.shape,
                    device=device,
                    generator=generator,
                )
                wrong_memory = bank.gather(wrong_indices)
                optimizer.zero_grad(set_to_none=True)
                scene_prior_out = scene_prior(
                    scene_tokens=scene_out["tokens"],
                    scene_mask=scene_out["token_mask"],
                    current_agents=moved["agent_features"],
                    current_agent_mask=moved["agent_mask"],
                )
                scene_prior_loss, _ = scene_prior.world_loss(
                    scene_prior_out,
                    target_regs,
                    target_agents,
                    target_mask,
                    action_target=moved["action_target"],
                    action_weight=scene_prior_action_weight,
                )
                out_on = world_model(
                    scene_tokens=scene_out["tokens"],
                    scene_mask=scene_out["token_mask"],
                    current_agents=moved["agent_features"],
                    current_agent_mask=moved["agent_mask"],
                    memory=memory,
                )
                loss_on, metrics = world_model.world_loss(
                    out_on, target_regs, target_agents, target_mask
                )
                memory_loss = F.mse_loss(
                    out_on["memory_registers"].float(), target_regs.float()
                )
                out_wrong = world_model(
                    scene_tokens=scene_out["tokens"],
                    scene_mask=scene_out["token_mask"],
                    current_agents=moved["agent_features"],
                    current_agent_mask=moved["agent_mask"],
                    memory=wrong_memory,
                )
                loss_wrong, _ = world_model.world_loss(
                    out_wrong, target_regs, target_agents, target_mask
                )
                planning_action_loss = F.mse_loss(
                    out_on["predicted_action"].float(),
                    moved["action_target"].float(),
                )
                inter_loss, inter_metrics, teacher_out = (
                    intervention_objective(
                        intervention_head,
                        scene_out["tokens"],
                        scene_out["token_mask"],
                        target_regs,
                        moved["action_target"].float(),
                        target_agents,
                        target_mask,
                        out_on,
                        out_wrong,
                        wrong_memory["actions"][:, 0].float(),
                        scene_weight=intervention_scene_weight,
                        cf_weight=intervention_cf_weight,
                        cf_tau=cf_tau,
                        action_weight=intervention_action_weight,
                        agent_weight=intervention_agent_weight,
                    )
                )
                distill_loss = (
                    world_distill_weight
                    * F.mse_loss(
                        out_on["predicted_registers"].float(),
                        teacher_out["predicted_registers"].detach().float(),
                    )
                    + planning_distill_weight
                    * F.mse_loss(
                        out_on["planning_tokens"].float(),
                        teacher_out["planning_tokens"].detach().float(),
                    )
                )
                cf = -F.logsigmoid((loss_wrong - loss_on) / cf_tau)
                total = (
                    loss_on
                    + memory_only_weight * memory_loss
                    + world_cf_weight * cf
                    + action_loss_weight * planning_action_loss
                    + scene_prior_weight * scene_prior_loss
                    + intervention_weight * inter_loss
                    + distill_loss
                )
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    world_params
                    + scene_prior_params
                    + intervention_params,
                    grad_clip,
                )
                optimizer.step()
                running["loss"] += float(total.detach())
                running["world"] += float(loss_on.detach())
                running["register_mse"] += float(
                    metrics["register_mse"]
                )
                running["register_cos"] += float(
                    metrics["register_cos"]
                )
                running["agent_nrmse"] += float(
                    metrics["agent_nrmse"]
                )
                running["memory_mse"] += float(memory_loss.detach())
                running["action_pre"] += float(
                    planning_action_loss.detach()
                )
                running["scene"] += float(scene_prior_loss.detach())
                running["inter"] += float(inter_loss.detach())
                running["cf_gap"] += float(
                    (loss_wrong - loss_on).detach()
                )
                batches += 1
                if batches % log_every == 0:
                    log(
                        f"warmup epoch={epoch} batch={batches} "
                        f"loss={running['loss'] / batches:.4f} "
                        f"world={running['world'] / batches:.4f} "
                        f"reg={running['register_mse'] / batches:.4f} "
                        f"cos={running['register_cos'] / batches:.4f} "
                        f"agent_nrmse={running['agent_nrmse'] / batches:.4f} "
                        f"mem={running['memory_mse'] / batches:.4f} "
                        f"scene={running['scene'] / batches:.4f} "
                        f"inter={running['inter'] / batches:.4f} "
                        f"cf_gap={running['cf_gap'] / batches:.4f} "
                        f"elapsed={time.time() - started:.0f}s",
                        log_file,
                    )
            scheduler.step()
            train_summary = {
                key: value / max(batches, 1)
                for key, value in running.items()
            }
            world_model.eval()
            val = {
                "on": {"register_mse": [], "register_cos": [], "agent_nrmse": []},
                "shuffled": {
                    "register_mse": [],
                    "register_cos": [],
                    "agent_nrmse": [],
                },
                "fallback": {
                    "register_mse": [],
                    "register_cos": [],
                    "agent_nrmse": [],
                },
            }
            with torch.no_grad():
                for index, batch in enumerate(val_loader):
                    if limit_val > 0 and index >= limit_val:
                        break
                    moved = move_batch(batch, device)
                    scene_out = encode_scene(scene_encoder, moved)
                    tokens = [str(token) for token in batch["token"]]
                    target_regs = target_registers_for(
                        batch["packed_index"].numpy()
                    )
                    target_agents = moved["future_agents"].float()
                    target_mask = moved["future_mask"].bool()
                    for mode in val:
                        gen = torch.Generator(device=device)
                        gen.manual_seed(
                            int(cfg.get("shuffle_seed", 1234))
                        )
                        if oracle_memory_enabled and mode == "on":
                            memory = oracle_memory_for(
                                scene_out,
                                target_regs,
                                target_agents,
                                target_mask,
                                moved["action_target"],
                            )
                        else:
                            _, memory = retrieve_memory(
                                bank,
                                scene_out["keys"],
                                mode=mode,
                                top_m=top_m,
                                generator=gen,
                            )
                        out = world_model(
                            scene_tokens=scene_out["tokens"],
                            scene_mask=scene_out["token_mask"],
                            current_agents=moved["agent_features"],
                            current_agent_mask=moved["agent_mask"],
                            memory=memory,
                        )
                        _, metrics = world_model.world_loss(
                            out, target_regs, target_agents, target_mask
                        )
                        val[mode]["register_mse"].append(
                            float(metrics["register_mse"])
                        )
                        val[mode]["register_cos"].append(
                            float(metrics["register_cos"])
                        )
                        val[mode]["agent_nrmse"].append(
                            float(metrics["agent_nrmse"])
                        )
            val_summary = {
                mode: {
                    key: float(np.mean(values))
                    for key, values in entry.items()
                    if values
                }
                for mode, entry in val.items()
            }
            warmup_history.append(
                {
                    "epoch": epoch,
                    "train": train_summary,
                    "validation": val_summary,
                }
            )
            log(
                f"warmup epoch={epoch} train={json.dumps(train_summary)} "
                f"val={json.dumps(val_summary)} "
                f"seconds={time.time() - started:.0f}",
                log_file,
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
    action_adapter_cfg = dict(config.get("action_adapter", {}))
    lora_enabled = bool(action_adapter_cfg.get("enabled", False))
    lora_lr = float(cfg.get("lora_lr", 1e-4))
    lora_base_flow_weight = float(
        cfg.get("lora_base_flow_weight", 1.0)
    )
    lora_anchor_weight = float(cfg.get("lora_anchor_weight", 0.5))
    lora_norm_weight = float(cfg.get("lora_norm_weight", 0.001))
    lora_params = []
    if lora_enabled:
        lora_params = apply_action_lora(simwam, action_adapter_cfg)
        log(
            f"action lora enabled params={sum(p.numel() for p in lora_params)}",
            log_file,
        )
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]

    def build_condition(moved: dict):
        batch_now = int(moved["action_target"].shape[0])
        with torch.no_grad():
            first_latents = moved["video_target"][:, :, 0:1].to(
                device=device, dtype=simwam.torch_dtype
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

    prior_noise_seed = int(cfg.get("prior_noise_seed", 7))
    prior_selection_seed = int(cfg.get("prior_selection_seed", 31))
    eval_steps = int(cfg.get("eval_action_steps", 8))
    eval_prior_steps = int(cfg.get("eval_prior_steps", 8))
    eval_modes = list(cfg.get("eval_modes", ["on", "shuffled", "off"]))
    start_sigma = float(cfg.get("start_sigma", 1.0))
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    collision_tau = float(cfg.get("collision_softmin_tau", 0.15))
    collision_radius = float(cfg.get("collision_ego_radius", 1.0))
    collision_extent = float(
        cfg.get("collision_agent_extent_scale", 0.5)
    )

    def evaluate() -> dict:
        world_model.eval()
        bridge.eval()
        prior.eval()
        scene_prior.eval()
        intervention_head.eval()
        accum = {
            mode: {
                "register_mse": [],
                "register_cos": [],
                "agent_nrmse": [],
                "agent_rmse": [],
                "memory_mse": [],
                "gate": [],
                "prior_ade": [],
                "prior_fde": [],
                "prior_collision": [],
                "planner_ade": [],
                "planner_fde": [],
                "planner_collision": [],
            }
            for mode in eval_modes
        }
        with torch.no_grad():
            for index, batch in enumerate(val_loader):
                if limit_val > 0 and index >= limit_val:
                    break
                moved = move_batch(batch, device)
                tokens = [str(token) for token in batch["token"]]
                rows = int(len(tokens))
                condition = build_condition(moved)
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
                target_regs = target_registers_for(
                    batch["packed_index"].numpy()
                )
                target_agents = moved["future_agents"].float()
                target_mask = moved["future_mask"].bool()
                action_target = moved["action_target"].float()
                action_noise = stack_deterministic_noise(
                    tokens,
                    (action_horizon, action_dim),
                    device,
                    seed=0,
                ).to(dtype=simwam.torch_dtype)
                prior_noise = stack_deterministic_noise(
                    tokens,
                    (action_horizon, action_dim),
                    device,
                    seed=prior_noise_seed,
                )
                selection_noise = stack_deterministic_noise(
                    tokens,
                    (top_m + 1,),
                    device,
                    seed=prior_selection_seed,
                )
                selection_noise = 0.5 * (
                    1.0
                    + torch.erf(
                        selection_noise / math.sqrt(2.0)
                    )
                )
                for mode in eval_modes:
                    entry = accum[mode]
                    if mode == "off":
                        actions = rollout_action_latents(
                            simwam,
                            action_noise,
                            start_sigma,
                            eval_steps,
                            condition,
                        )
                        ade, fde = trajectory_metrics(
                            actions.float(), action_target
                        )
                        entry["planner_ade"].append(ade.cpu())
                        entry["planner_fde"].append(fde.cpu())
                        entry["planner_collision"].append(
                            collision_rate(
                                actions,
                                moved,
                                softmin_tau=collision_tau,
                                ego_radius=collision_radius,
                                agent_extent_scale=collision_extent,
                            )
                        )
                        continue
                    if oracle_memory_enabled and mode == "on":
                        memory = oracle_memory_for(
                            scene_out,
                            target_regs,
                            target_agents,
                            target_mask,
                            action_target,
                        )
                    else:
                        generator = torch.Generator(device=device)
                        generator.manual_seed(shuffle_seed)
                        _, memory = retrieve_memory(
                            bank,
                            scene_out["keys"],
                            mode=mode,
                            top_m=top_m,
                            generator=generator,
                        )
                    out, bridge_out = world_forward(
                        world_model,
                        bridge,
                        scene_out,
                        moved,
                        memory,
                        scene_registers=scene_registers,
                    )
                    _, metrics = world_model.world_loss(
                        out,
                        target_regs,
                        target_agents,
                        target_mask,
                    )
                    memory_loss = F.mse_loss(
                        out["memory_registers"].float(),
                        target_regs.float(),
                    )
                    reference = (
                        memory["agents"][:, 0]
                        if memory is not None
                        else None
                    )
                    agent_metrics = world_agent_metrics(
                        world_model,
                        out["predicted_agents"],
                        target_agents,
                        target_mask,
                        reference_agents=reference,
                    )
                    entry["register_mse"].append(
                        torch.full(
                            (rows,), float(metrics["register_mse"])
                        )
                    )
                    entry["register_cos"].append(
                        torch.full(
                            (rows,), float(metrics["register_cos"])
                        )
                    )
                    entry["agent_nrmse"].append(
                        torch.full(
                            (rows,),
                            float(agent_metrics["agent_nrmse"]),
                        )
                    )
                    entry["agent_rmse"].append(
                        torch.full(
                            (rows,), float(agent_metrics["agent_rmse"])
                        )
                    )
                    entry["memory_mse"].append(
                        torch.full(
                            (rows,), float(memory_loss.detach())
                        )
                    )
                    entry["gate"].append(
                        torch.full(
                            (rows,),
                            float(
                                bridge_out["gate"].detach().float().mean()
                            ),
                        )
                    )
                    cond_tokens, cond_mask = prior_condition_tokens(
                        scene_out, out
                    )
                    exemplar = exemplar_actions(
                        memory,
                        rows,
                        action_horizon,
                        action_dim,
                        device,
                    )
                    mode_selection = selection_noise[
                        :, : exemplar.shape[1] + 1
                    ]
                    prior_action, _ = prior.sample(
                        cond_tokens,
                        cond_mask,
                        exemplar,
                        noise=prior_noise,
                        steps=eval_prior_steps,
                        selection_noise=mode_selection,
                    )
                    prior_ade, prior_fde = trajectory_metrics(
                        prior_action, action_target
                    )
                    entry["prior_ade"].append(prior_ade.cpu())
                    entry["prior_fde"].append(prior_fde.cpu())
                    entry["prior_collision"].append(
                        collision_rate(
                            prior_action,
                            moved,
                            softmin_tau=collision_tau,
                            ego_radius=collision_radius,
                            agent_extent_scale=collision_extent,
                        )
                    )
                    world_condition = attach_context_tokens(
                        condition,
                        bridge_out["ungated_context_tokens"],
                        bridge_out["context_mask"],
                        context_gate=bridge_out["gate"],
                    )
                    actions = rollout_action_latents(
                        simwam,
                        action_noise,
                        start_sigma,
                        eval_steps,
                        world_condition,
                    )
                    ade, fde = trajectory_metrics(
                        actions.float(), action_target
                    )
                    entry["planner_ade"].append(ade.cpu())
                    entry["planner_fde"].append(fde.cpu())
                    entry["planner_collision"].append(
                        collision_rate(
                            actions,
                            moved,
                            softmin_tau=collision_tau,
                            ego_radius=collision_radius,
                            agent_extent_scale=collision_extent,
                        )
                    )
        summary = {}
        for mode in eval_modes:
            entry = {}
            for key, values in accum[mode].items():
                if values:
                    entry[key] = float(torch.cat(values).mean())
            summary[mode] = entry
        return summary

    joint_epochs = (
        int(cfg.get("joint_epochs", 2))
        if args.joint_epochs < 0
        else args.joint_epochs
    )
    optimizer = torch.optim.AdamW(
        [
            {
                "params": world_params,
                "lr": float(cfg.get("world_lr", 3e-4)),
            },
            {
                "params": bridge_params,
                "lr": float(cfg.get("bridge_lr", 1e-3)),
            },
            {
                "params": prior_params,
                "lr": float(cfg.get("prior_lr", 6e-4)),
            },
            {
                "params": scene_prior_params,
                "lr": scene_prior_lr,
            },
            {
                "params": intervention_params,
                "lr": intervention_lr,
            },
        ]
        + (
            [{"params": lora_params, "lr": lora_lr}]
            if lora_params
            else []
        ),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(joint_epochs, 1)
    )
    flow_weight = float(cfg.get("flow_weight", 1.0))
    planner_cf_weight = float(cfg.get("planner_cf_weight", 0.5))
    planner_cf_every = max(int(cfg.get("planner_cf_every", 2)), 1)
    world_loss_weight = float(cfg.get("world_loss_weight", 0.2))
    prior_weight = float(cfg.get("prior_weight", 1.0))
    prior_cf_weight = float(cfg.get("prior_cf_weight", 0.5))
    safety_weight = float(cfg.get("safety_weight", 0.0))
    safety_margin = float(cfg.get("safety_margin", 0.25))
    safety_softmin_tau = float(cfg.get("safety_softmin_tau", 0.15))
    safety_barrier_tau = float(cfg.get("safety_barrier_tau", 0.25))
    safety_ego_radius = float(cfg.get("safety_ego_radius", 1.0))
    safety_extent_scale = float(
        cfg.get("safety_agent_extent_scale", 0.5)
    )
    safety_reference_weight = float(
        cfg.get("safety_reference_weight", 1.0)
    )
    safety_reference_tolerance = float(
        cfg.get("safety_reference_tolerance", 0.0)
    )
    safety_sigma_power = float(cfg.get("safety_sigma_power", 1.0))
    gate_loss_weight = float(cfg.get("gate_loss_weight", 0.5))
    gate_tau = float(cfg.get("gate_tau", 0.05))
    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(joint_epochs):
        world_model.train()
        bridge.train()
        prior.train()
        scene_prior.train()
        intervention_head.train()
        running = {
            "loss": 0.0,
            "flow": 0.0,
            "flow_cf": 0.0,
            "base_flow": 0.0,
            "lora_anchor": 0.0,
            "lora_norm": 0.0,
            "world": 0.0,
            "mem": 0.0,
            "world_cf": 0.0,
            "prior": 0.0,
            "prior_cf": 0.0,
            "safety": 0.0,
            "scene": 0.0,
            "inter": 0.0,
            "inter_scene": 0.0,
            "inter_alt": 0.0,
            "inter_wrong": 0.0,
            "inter_pos": 0.0,
            "gate": 0.0,
            "gate_wrong": 0.0,
            "gate_loss": 0.0,
            "u_world": 0.0,
            "u_flow": 0.0,
            "gate_target": 0.0,
            "action_pre": 0.0,
            "action_future": 0.0,
            "grad_world": 0.0,
            "grad_bridge": 0.0,
            "grad_prior": 0.0,
            "grad_scene": 0.0,
            "grad_inter": 0.0,
            "grad_lora": 0.0,
        }
        batches = 0
        started = time.time()
        for index, batch in enumerate(train_loader):
            if limit_train > 0 and index >= limit_train:
                break
            gate_active = (
                (epoch > 0) or (batches >= voi_gate_warmup_batches)
            )
            moved = move_batch(batch, device)
            condition = build_condition(moved)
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
            logs = [str(name) for name in batch["log"]]
            indices, memory = retrieve_memory(
                bank,
                scene_out["keys"],
                mode="on",
                top_m=top_m,
                query_logs=logs,
            )
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + epoch * 100000 + index)
            target_regs = target_registers_for(
                batch["packed_index"].numpy()
            )
            target_agents = moved["future_agents"].float()
            target_mask = moved["future_mask"].bool()
            if oracle_memory_enabled:
                memory = oracle_memory_for(
                    scene_out,
                    target_regs,
                    target_agents,
                    target_mask,
                    moved["action_target"],
                )
            wrong_indices = torch.randint(
                0,
                len(bank),
                indices.shape,
                device=device,
                generator=generator,
            )
            wrong_memory = bank.gather(wrong_indices)
            if use_hard_negatives:
                gate_wrong_indices = select_intervention_memory(
                    bank,
                    scene_out["keys"],
                    target_regs,
                    moved["action_target"].float(),
                    top_m=top_m,
                    query_logs=logs,
                    exclude_indices=indices,
                    candidate_pool=intervention_candidate_pool,
                    action_discrepancy_weight=(
                        intervention_action_discrepancy_weight
                    ),
                    target_agents=target_agents,
                    target_mask=target_mask,
                    agent_discrepancy_weight=(
                        intervention_agent_discrepancy_weight
                    ),
                )
                gate_wrong_memory = bank.gather(gate_wrong_indices)
            else:
                gate_wrong_memory = wrong_memory
            rows = int(len(logs))
            optimizer.zero_grad(set_to_none=True)
            scene_prior_loss, _ = scene_prior.world_loss(
                scene_prior_out,
                target_regs,
                target_agents,
                target_mask,
                action_target=moved["action_target"],
                action_weight=scene_prior_action_weight,
            )
            out_on, bridge_on = world_forward(
                world_model,
                bridge,
                scene_out,
                moved,
                memory,
                scene_registers=scene_registers,
            )
            out_wrong, bridge_wrong = world_forward(
                world_model,
                bridge,
                scene_out,
                moved,
                wrong_memory,
                scene_registers=scene_registers,
            )
            if gate_wrong_memory is not wrong_memory:
                out_gate_wrong, bridge_gate_wrong = world_forward(
                    world_model,
                    bridge,
                    scene_out,
                    moved,
                    gate_wrong_memory,
                    scene_registers=scene_registers,
                )
            else:
                out_gate_wrong = out_wrong
                bridge_gate_wrong = bridge_wrong
            alt_actions = gate_wrong_memory["actions"][:, 0].float()
            if voi_enabled:
                world_vec_on, _ = world_model.world_loss(
                    out_on,
                    target_regs,
                    target_agents,
                    target_mask,
                    per_sample=True,
                )
                world_vec_wrong, _ = world_model.world_loss(
                    out_wrong,
                    target_regs,
                    target_agents,
                    target_mask,
                    per_sample=True,
                )
                world_vec_gate_wrong, _ = world_model.world_loss(
                    out_gate_wrong,
                    target_regs,
                    target_agents,
                    target_mask,
                    per_sample=True,
                )
                world_loss_on = world_vec_on.mean()
                world_loss_wrong = world_vec_wrong.mean()
            else:
                world_vec_on = None
                world_vec_wrong = None
                world_vec_gate_wrong = None
                world_loss_on, _ = world_model.world_loss(
                    out_on, target_regs, target_agents, target_mask
                )
                world_loss_wrong, _ = world_model.world_loss(
                    out_wrong, target_regs, target_agents, target_mask
                )
            memory_loss = F.mse_loss(
                out_on["memory_registers"].float(),
                target_regs.float(),
            )
            inter_loss, inter_metrics, teacher_out = intervention_objective(
                intervention_head,
                scene_out["tokens"],
                scene_out["token_mask"],
                target_regs,
                moved["action_target"].float(),
                target_agents,
                target_mask,
                out_on,
                out_gate_wrong,
                alt_actions,
                scene_weight=intervention_scene_weight,
                cf_weight=intervention_cf_weight,
                cf_tau=cf_tau,
                action_weight=intervention_action_weight,
                agent_weight=intervention_agent_weight,
            )
            distill_loss = (
                world_distill_weight
                * F.mse_loss(
                    out_on["predicted_registers"].float(),
                    teacher_out["predicted_registers"].detach().float(),
                )
                + planning_distill_weight
                * F.mse_loss(
                    out_on["planning_tokens"].float(),
                    teacher_out["planning_tokens"].detach().float(),
                )
            )
            world_cf = -F.logsigmoid(
                (world_loss_wrong - world_loss_on) / cf_tau
            ).mean()
            cos_on = F.cosine_similarity(
                out_on["predicted_registers"].float().flatten(1),
                target_regs.float().flatten(1),
                dim=-1,
            )
            cos_wrong = F.cosine_similarity(
                out_wrong["predicted_registers"].float().flatten(1),
                target_regs.float().flatten(1),
                dim=-1,
            )
            gate_target = torch.sigmoid(
                (cos_on - cos_wrong) / gate_tau
            ).detach()
            gate_prob = bridge_on["reliability_gate"].squeeze(-1).clamp(
                1e-4, 1.0 - 1e-4
            )
            gate_wrong_prob = bridge_wrong[
                "reliability_gate"
            ].squeeze(-1).clamp(1e-4, 1.0 - 1e-4)
            reliability_gate_loss = 0.5 * F.binary_cross_entropy(
                gate_prob, gate_target
            ) + 0.5 * F.binary_cross_entropy(
                gate_wrong_prob, 1.0 - gate_target
            )
            gate_loss = reliability_gate_loss
            voi_gate_loss = torch.zeros((), device=device)
            on_context, on_context_mask, on_context_gate = (
                context_for_training(bridge_on, gate_active)
            )
            world_condition = attach_context_tokens(
                condition,
                on_context,
                on_context_mask,
                context_gate=on_context_gate,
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
            weight = simwam.train_action_scheduler.training_weight(
                timestep
            ).to(device=device, dtype=torch.float32)
            prediction = predict_action_output(
                simwam, noisy, timestep, world_condition
            )
            token_mse = F.mse_loss(
                prediction.float(),
                target_velocity.float(),
                reduction="none",
            ).mean(dim=2)
            flow_loss_vec = token_mse.mean(dim=1) * weight
            flow_loss = flow_loss_vec.mean()
            action_planning_loss = F.mse_loss(
                out_on["predicted_action"].float(),
                moved["action_target"].float(),
            )
            flow_cf = torch.zeros((), device=device)
            safety_loss = torch.zeros((), device=device)
            action_future_loss = torch.zeros((), device=device)
            flow_off_vec = None
            off_prediction = None
            base_flow_loss = torch.zeros((), device=device)
            lora_anchor_loss = torch.zeros((), device=device)
            lora_norm_loss = torch.zeros((), device=device)
            if lora_enabled:
                base_prediction = predict_action_output(
                    simwam, noisy, timestep, condition
                )
                base_mse = F.mse_loss(
                    base_prediction.float(),
                    target_velocity.float(),
                    reduction="none",
                ).mean(dim=2)
                base_flow_vec = base_mse.mean(dim=1) * weight
                base_flow_loss = base_flow_vec.mean()
                flow_off_vec = base_flow_vec.detach()
                off_prediction = base_prediction.detach()
                with torch.no_grad():
                    with disable_action_lora(simwam.action_expert):
                        frozen_base_prediction = predict_action_output(
                            simwam, noisy, timestep, condition
                        )
                lora_anchor_loss = F.mse_loss(
                    base_prediction.float(),
                    frozen_base_prediction.float(),
                )
                if lora_params:
                    lora_norm_loss = torch.stack(
                        [
                            parameter.float().pow(2).mean()
                            for parameter in lora_params
                        ]
                    ).mean()
            elif voi_enabled and gate_active:
                with torch.no_grad():
                    off_prediction = predict_action_output(
                        simwam, noisy, timestep, condition
                    )
                    off_mse = F.mse_loss(
                        off_prediction.float(),
                        target_velocity.float(),
                        reduction="none",
                    ).mean(dim=2)
                    flow_off_vec = off_mse.mean(dim=1) * weight
            sigma_frac = (
                timestep.float()
                / float(
                    simwam.train_action_scheduler.num_train_timesteps
                )
            ).clamp(0.0, 1.0)
            sigma_view = sigma_frac.reshape(
                -1, *([1] * (noisy.ndim - 1))
            )
            x0_est = noisy.float() - sigma_view * prediction.float()
            if safety_weight > 0.0 and "future_agents" in moved:
                terms_on = interaction_safety_terms(
                    x0_est,
                    moved["future_agents"],
                    moved["future_mask"],
                    margin=safety_margin,
                    softmin_tau=safety_softmin_tau,
                    barrier_tau=safety_barrier_tau,
                    ego_radius=safety_ego_radius,
                    agent_extent_scale=safety_extent_scale,
                )
                with torch.no_grad():
                    terms_reference = interaction_safety_terms(
                        moved["action_target"].float(),
                        moved["future_agents"],
                        moved["future_mask"],
                        margin=safety_margin,
                        softmin_tau=safety_softmin_tau,
                        barrier_tau=safety_barrier_tau,
                        ego_radius=safety_ego_radius,
                        agent_extent_scale=safety_extent_scale,
                    )
                reference_penalty = reference_safety_penalty(
                    terms_reference["softmin_clearance"],
                    terms_on["softmin_clearance"],
                    margin=safety_margin,
                    tau=safety_barrier_tau,
                    tolerance=safety_reference_tolerance,
                )
                sample_weight = (
                    (1.0 - sigma_frac).clamp_min(0.0)
                    ** safety_sigma_power
                )
                safety_loss = (
                    sample_weight
                    * (
                        terms_on["absolute"]
                        + safety_reference_weight * reference_penalty
                    )
                ).mean()
            if action_future_weight > 0.0:
                action_conditioned_regs = (
                    world_model.action_conditioned_registers(
                        x0_est, out_on["memory_tokens"]
                    )
                )
                action_future_loss = F.mse_loss(
                    action_conditioned_regs.float(),
                    target_regs.float(),
                )
            flow_wrong_vec = None
            flow_loss_wrong = None
            if batches % planner_cf_every == 0:
                (
                    wrong_context,
                    wrong_context_mask,
                    wrong_context_gate,
                ) = context_for_training(bridge_wrong, gate_active)
                wrong_condition = attach_context_tokens(
                    condition,
                    wrong_context,
                    wrong_context_mask,
                    context_gate=wrong_context_gate,
                )
                wrong_prediction = predict_action_output(
                    simwam, noisy, timestep, wrong_condition
                )
                wrong_mse = F.mse_loss(
                    wrong_prediction.float(),
                    target_velocity.float(),
                    reduction="none",
                ).mean(dim=2)
                flow_wrong_vec = wrong_mse.mean(dim=1) * weight
                flow_loss_wrong = flow_wrong_vec.mean()
                flow_cf = -F.logsigmoid(
                    (flow_loss_wrong - flow_loss) / cf_tau
                ).mean()
            if voi_enabled and gate_active:
                flow_gate_wrong_vec = None
                if flow_off_vec is not None:
                    with torch.no_grad():
                        if (
                            gate_wrong_memory is wrong_memory
                            and flow_wrong_vec is not None
                        ):
                            flow_gate_wrong_vec = flow_wrong_vec
                        else:
                            (
                                gate_wrong_context,
                                gate_wrong_mask,
                                gate_wrong_context_gate,
                            ) = context_for_training(
                                bridge_gate_wrong, gate_active
                            )
                            gate_wrong_condition = attach_context_tokens(
                                condition,
                                gate_wrong_context,
                                gate_wrong_mask,
                                context_gate=gate_wrong_context_gate,
                            )
                            gate_wrong_prediction = predict_action_output(
                                simwam,
                                noisy,
                                timestep,
                                gate_wrong_condition,
                            )
                            gate_wrong_mse = F.mse_loss(
                                gate_wrong_prediction.float(),
                                target_velocity.float(),
                                reduction="none",
                            ).mean(dim=2)
                            flow_gate_wrong_vec = (
                                gate_wrong_mse.mean(dim=1) * weight
                            )
                    scene_world_vec, _ = scene_prior.world_loss(
                        scene_prior_out,
                        target_regs,
                        target_agents,
                        target_mask,
                        per_sample=True,
                    )
                    scene_scale = scene_world_vec.mean().clamp_min(1e-6)
                    rel_world_on = (
                        scene_world_vec - world_vec_on.detach()
                    ) / scene_scale
                    rel_world_wrong = (
                        scene_world_vec - world_vec_gate_wrong.detach()
                    ) / scene_scale
                    off_scale = flow_off_vec.mean().clamp_min(1e-6)
                    rel_flow_on = (
                        flow_off_vec - flow_loss_vec.detach()
                    ) / off_scale
                    if flow_gate_wrong_vec is not None:
                        rel_flow_wrong = (
                            flow_off_vec - flow_gate_wrong_vec
                        ) / off_scale
                    else:
                        rel_flow_wrong = torch.zeros_like(rel_flow_on)
                    action_scale = (
                        inter_metrics["scene_mse_vec"]
                        .mean()
                        .clamp_min(1e-6)
                    )
                    action_gain_vec = (
                        inter_metrics["scene_mse_vec"]
                        - inter_metrics["pos_mse_vec"]
                    )
                    alt_margin_vec = (
                        inter_metrics["alt_mse_vec"]
                        - inter_metrics["pos_mse_vec"]
                    )
                    wrong_margin_vec = (
                        inter_metrics["wrong_mse_vec"]
                        - inter_metrics["pos_mse_vec"]
                    )
                    rel_action_on = (
                        action_gain_vec
                        + 0.5 * (alt_margin_vec + wrong_margin_vec)
                    ) / action_scale
                    rel_action_wrong = (
                        inter_metrics["scene_mse_vec"]
                        - inter_metrics["wrong_mse_vec"]
                    ) / action_scale
                    safety_gain_on = torch.zeros_like(rel_world_on)
                    if (
                        voi_safety_weight > 0.0
                        and off_prediction is not None
                        and "future_agents" in moved
                    ):
                        with torch.no_grad():
                            off_x0 = (
                                noisy.float()
                                - sigma_view * off_prediction.float()
                            )
                            terms_safe_on = interaction_safety_terms(
                                x0_est.detach(),
                                moved["future_agents"],
                                moved["future_mask"],
                                margin=safety_margin,
                                softmin_tau=safety_softmin_tau,
                                barrier_tau=safety_barrier_tau,
                                ego_radius=safety_ego_radius,
                                agent_extent_scale=safety_extent_scale,
                            )
                            terms_safe_off = interaction_safety_terms(
                                off_x0,
                                moved["future_agents"],
                                moved["future_mask"],
                                margin=safety_margin,
                                softmin_tau=safety_softmin_tau,
                                barrier_tau=safety_barrier_tau,
                                ego_radius=safety_ego_radius,
                                agent_extent_scale=safety_extent_scale,
                            )
                            safety_scale = (
                                terms_safe_off["absolute"]
                                .mean()
                                .clamp_min(1e-6)
                            )
                            safety_gain_on = (
                                terms_safe_off["absolute"]
                                - terms_safe_on["absolute"]
                            ) / safety_scale
                else:
                    scene_world_vec = torch.zeros_like(
                        world_vec_on.detach()
                    )
                    rel_world_on = torch.zeros_like(
                        world_vec_on.detach()
                    )
                    rel_world_wrong = torch.zeros_like(
                        world_vec_on.detach()
                    )
                    rel_flow_on = torch.zeros_like(
                        world_vec_on.detach()
                    )
                    rel_flow_wrong = torch.zeros_like(
                        world_vec_on.detach()
                    )
                    rel_action_on = torch.zeros_like(
                        world_vec_on.detach()
                    )
                    rel_action_wrong = torch.zeros_like(
                        world_vec_on.detach()
                    )
                    safety_gain_on = torch.zeros_like(
                        world_vec_on.detach()
                    )
                advantage_on = (
                    voi_world_weight * rel_world_on
                    + voi_flow_weight * rel_flow_on
                    + voi_action_weight * rel_action_on
                    + voi_safety_weight * safety_gain_on
                )
                advantage_wrong = (
                    voi_world_weight * rel_world_wrong
                    + voi_flow_weight * rel_flow_wrong
                    + voi_action_weight * rel_action_wrong
                )
                voi_temp = max(voi_temperature, 1e-6)
                value_target_on = torch.sigmoid(
                    advantage_on / voi_temp
                ).detach()
                value_target_wrong = torch.sigmoid(
                    advantage_wrong / voi_temp
                ).detach()
                logit_on = bridge_on["value_logit"].squeeze(-1)
                logit_wrong = bridge_gate_wrong["value_logit"].squeeze(-1)
                voi_gate_loss = 0.5 * F.binary_cross_entropy_with_logits(
                    logit_on, value_target_on
                ) + 0.5 * F.binary_cross_entropy_with_logits(
                    logit_wrong, value_target_wrong
                )
                if voi_rank_weight > 0.0 and logit_on.numel() > 1:
                    advantage_det = advantage_on.detach()
                    diff_adv = (
                        advantage_det.unsqueeze(1)
                        - advantage_det.unsqueeze(0)
                    )
                    diff_logit = (
                        logit_on.unsqueeze(1) - logit_on.unsqueeze(0)
                    )
                    valid = diff_adv.abs() > 1e-6
                    if bool(valid.any()):
                        rank_loss = (
                            F.softplus(
                                -torch.sign(diff_adv) * diff_logit
                            )
                            * valid.float()
                        ).sum() / valid.float().sum().clamp_min(1.0)
                        voi_gate_loss = (
                            voi_gate_loss
                            + voi_rank_weight * rank_loss
                        )
                gate_prob_combined = (
                    bridge_on["gate"]
                    .reshape(-1)
                    .clamp(1e-4, 1.0 - 1e-4)
                )
                gate_entropy = (
                    -gate_prob_combined * torch.log(gate_prob_combined)
                    - (1.0 - gate_prob_combined)
                    * torch.log(1.0 - gate_prob_combined)
                ).mean()
                voi_gate_loss = (
                    voi_gate_loss
                    + voi_entropy_weight * gate_entropy
                    + voi_gate_l1_weight * gate_prob_combined.mean()
                )
                gate_loss = reliability_gate_loss + voi_gate_loss
                gate_target = value_target_on.detach()
            cond_tokens, cond_mask = prior_condition_tokens(
                scene_out, out_on
            )
            wrong_tokens, _ = prior_condition_tokens(
                scene_out, out_wrong
            )
            ex_on = exemplar_actions(
                memory, rows, action_horizon, action_dim, device
            )
            ex_wrong = exemplar_actions(
                wrong_memory, rows, action_horizon, action_dim, device
            )
            prior_noise = torch.randn(
                rows,
                action_horizon,
                action_dim,
                device=device,
                dtype=torch.float32,
            )
            prior_sigma = prior.sample_sigma(rows, device)
            prior_loss_on, _ = prior.flow_loss(
                moved["action_target"],
                cond_tokens,
                cond_mask,
                ex_on,
                noise=prior_noise,
                sigma=prior_sigma,
            )
            prior_loss_wrong, _ = prior.flow_loss(
                moved["action_target"],
                wrong_tokens,
                cond_mask,
                ex_wrong,
                noise=prior_noise,
                sigma=prior_sigma,
            )
            prior_cf = -F.logsigmoid(
                (prior_loss_wrong - prior_loss_on) / cf_tau
            ).mean()
            gate_weight_active = float(gate_loss_weight)
            total = (
                flow_weight * flow_loss
                + planner_cf_weight * flow_cf
                + world_loss_weight * world_loss_on
                + memory_only_weight * memory_loss
                + world_cf_weight * world_cf
                + prior_weight * prior_loss_on
                + prior_cf_weight * prior_cf
                + safety_weight * safety_loss
                + gate_weight_active * reliability_gate_loss
                + (voi_loss_weight if voi_enabled else 0.0)
                * voi_gate_loss
                + action_loss_weight * action_planning_loss
                + action_future_weight * action_future_loss
                + scene_prior_weight * scene_prior_loss
                + intervention_weight * inter_loss
                + distill_loss
                + lora_base_flow_weight * base_flow_loss
                + lora_anchor_weight * lora_anchor_loss
                + lora_norm_weight * lora_norm_loss
            )
            total.backward()
            world_grad = grad_norm(world_params)
            bridge_grad = grad_norm(bridge_params)
            prior_grad = grad_norm(prior_params)
            scene_grad = grad_norm(scene_prior_params)
            inter_grad = grad_norm(intervention_params)
            lora_grad = grad_norm(lora_params)
            torch.nn.utils.clip_grad_norm_(
                world_params
                + bridge_params
                + prior_params
                + scene_prior_params
                + intervention_params
                + lora_params,
                grad_clip,
            )
            optimizer.step()
            running["loss"] += float(total.detach())
            running["flow"] += float(flow_loss.detach())
            running["flow_cf"] += float(flow_cf.detach())
            running["base_flow"] += float(base_flow_loss.detach())
            running["lora_anchor"] += float(lora_anchor_loss.detach())
            running["lora_norm"] += float(lora_norm_loss.detach())
            running["world"] += float(world_loss_on.detach())
            running["mem"] += float(memory_loss.detach())
            running["world_cf"] += float(world_cf.detach())
            running["prior"] += float(prior_loss_on.detach())
            running["prior_cf"] += float(prior_cf.detach())
            running["safety"] += float(safety_loss.detach())
            running["scene"] += float(scene_prior_loss.detach())
            running["inter"] += float(inter_loss.detach())
            running["inter_pos"] += float(
                inter_metrics["pos"].detach()
            )
            running["inter_scene"] += float(
                inter_metrics["scene"].detach()
            )
            running["inter_alt"] += float(
                inter_metrics["alt"].detach()
            )
            running["inter_wrong"] += float(
                inter_metrics["wrong"].detach()
            )
            running["gate"] += float(
                bridge_on["gate"].detach().float().mean()
            )
            running["gate_wrong"] += float(
                bridge_gate_wrong["gate"].detach().float().mean()
            )
            running["gate_loss"] += float(gate_loss.detach())
            if voi_enabled and gate_active:
                running["u_world"] += float(
                    rel_world_on.mean().detach()
                )
                running["u_flow"] += float(
                    rel_flow_on.mean().detach()
                )
                running["gate_target"] += float(
                    gate_target.mean().detach()
                )
            running["action_pre"] += float(action_planning_loss.detach())
            running["action_future"] += float(action_future_loss.detach())
            running["grad_world"] += world_grad
            running["grad_bridge"] += bridge_grad
            running["grad_prior"] += prior_grad
            running["grad_scene"] += scene_grad
            running["grad_inter"] += inter_grad
            running["grad_lora"] += lora_grad
            batches += 1
            if batches % log_every == 0:
                log(
                    f"joint epoch={epoch} batch={batches} "
                    f"loss={running['loss'] / batches:.4f} "
                    f"flow={running['flow'] / batches:.5f} "
                    f"bflow={running['base_flow'] / batches:.5f} "
                    f"lanchor={running['lora_anchor'] / batches:.6f} "
                    f"lnorm={running['lora_norm'] / batches:.6f} "
                    f"flow_cf={running['flow_cf'] / batches:.4f} "
                    f"world={running['world'] / batches:.4f} "
                    f"mem={running['mem'] / batches:.4f} "
                    f"world_cf={running['world_cf'] / batches:.4f} "
                    f"prior={running['prior'] / batches:.4f} "
                    f"prior_cf={running['prior_cf'] / batches:.4f} "
                    f"safety={running['safety'] / batches:.4f} "
                    f"scene={running['scene'] / batches:.4f} "
                    f"inter={running['inter'] / batches:.4f} "
                    f"ipos={running['inter_pos'] / batches:.4f} "
                    f"iscene={running['inter_scene'] / batches:.4f} "
                    f"ialt={running['inter_alt'] / batches:.4f} "
                    f"iwrong={running['inter_wrong'] / batches:.4f} "
                    f"gate={running['gate'] / batches:.3f} "
                    f"gate_w={running['gate_wrong'] / batches:.3f} "
                    f"gate_l={running['gate_loss'] / batches:.4f} "
                    f"u_w={running['u_world'] / batches:.5f} "
                    f"u_f={running['u_flow'] / batches:.5f} "
                    f"g_t={running['gate_target'] / batches:.3f} "
                    f"act={running['action_pre'] / batches:.4f} "
                    f"afut={running['action_future'] / batches:.4f} "
                    f"g_w={running['grad_world'] / batches:.4f} "
                    f"g_b={running['grad_bridge'] / batches:.4f} "
                    f"g_p={running['grad_prior'] / batches:.4f} "
                    f"g_s={running['grad_scene'] / batches:.4f} "
                    f"g_i={running['grad_inter'] / batches:.4f} "
                    f"g_l={running['grad_lora'] / batches:.4f} "
                    f"elapsed={time.time() - started:.0f}s",
                    log_file,
                )
        scheduler.step()
        val_metrics = evaluate()
        train_summary = {
            key: value / max(batches, 1)
            for key, value in running.items()
        }
        history.append(
            {
                "epoch": epoch,
                "train": train_summary,
                "validation": val_metrics,
            }
        )
        log(
            f"joint epoch={epoch} train={json.dumps(train_summary)} "
            f"val={json.dumps(val_metrics)} "
            f"seconds={time.time() - started:.0f}",
            log_file,
        )
        on_metrics = val_metrics.get("on", {})
        primary = float(on_metrics.get("planner_ade", float("inf")))
        if best_state is None or primary < best_metric:
            best_metric = primary
            best_state = {
                "world_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in world_model.state_dict().items()
                },
                "bridge_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in bridge.state_dict().items()
                },
                "prior_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in prior.state_dict().items()
                },
                "scene_prior_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in scene_prior.state_dict().items()
                },
                "intervention_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in intervention_head.state_dict().items()
                },
                "action_lora_state_dict": (
                    lora_state_dict(simwam) if lora_enabled else {}
                ),
            }
            log(
                f"saved best epoch={epoch} selection={primary:.6f}",
                log_file,
            )
    if best_state is not None:
        world_model.load_state_dict(
            best_state["world_state_dict"], strict=True
        )
        bridge.load_state_dict(
            best_state["bridge_state_dict"], strict=True
        )
        prior.load_state_dict(
            best_state["prior_state_dict"], strict=True
        )
        if "scene_prior_state_dict" in best_state:
            scene_prior.load_state_dict(
                best_state["scene_prior_state_dict"], strict=True
            )
        if "intervention_state_dict" in best_state:
            intervention_head.load_state_dict(
                best_state["intervention_state_dict"], strict=True
            )
        if lora_enabled and best_state.get("action_lora_state_dict"):
            simwam.action_expert.load_state_dict(
                best_state["action_lora_state_dict"], strict=False
            )
    prior_epochs = (
        int(cfg.get("prior_finetune_epochs", 0))
        if args.prior_epochs < 0
        else int(args.prior_epochs)
    )
    if prior_epochs > 0:
        for module in (
            world_model,
            bridge,
            scene_encoder,
            scene_prior,
            intervention_head,
        ):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        prior_optimizer = torch.optim.AdamW(
            prior_params,
            lr=float(cfg.get("prior_lr", 6e-4)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
        )
        prior_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            prior_optimizer, T_max=max(prior_epochs, 1)
        )
        best_prior_metric = float("inf")
        best_prior_state = {
            key: value.detach().cpu().clone()
            for key, value in prior.state_dict().items()
        }
        for prior_epoch in range(prior_epochs):
            prior.train()
            running_prior = {
                "loss": 0.0,
                "flow": 0.0,
                "cf": 0.0,
                "grad": 0.0,
            }
            count = 0
            started = time.time()
            for index, batch in enumerate(train_loader):
                if limit_train > 0 and index >= limit_train:
                    break
                moved = move_batch(batch, device)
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
                logs = [str(name) for name in batch["log"]]
                indices, memory = retrieve_memory(
                    bank,
                    scene_out["keys"],
                    mode="on",
                    top_m=top_m,
                    query_logs=logs,
                )
                generator = torch.Generator(device=device)
                generator.manual_seed(
                    seed + prior_epoch * 100000 + index
                )
                target_regs = target_registers_for(
                    batch["packed_index"].numpy()
                )
                wrong_indices = torch.randint(
                    0,
                    len(bank),
                    indices.shape,
                    device=device,
                    generator=generator,
                )
                wrong_memory = bank.gather(wrong_indices)
                rows = int(len(logs))
                with torch.no_grad():
                    out_on, _ = world_forward(
                        world_model,
                        bridge,
                        scene_out,
                        moved,
                        memory,
                        scene_registers=scene_registers,
                    )
                    out_wrong, _ = world_forward(
                        world_model,
                        bridge,
                        scene_out,
                        moved,
                        wrong_memory,
                        scene_registers=scene_registers,
                    )
                cond_tokens, cond_mask = prior_condition_tokens(
                    scene_out, out_on
                )
                wrong_tokens, _ = prior_condition_tokens(
                    scene_out, out_wrong
                )
                ex_on = exemplar_actions(
                    memory, rows, action_horizon, action_dim, device
                )
                ex_wrong = exemplar_actions(
                    wrong_memory,
                    rows,
                    action_horizon,
                    action_dim,
                    device,
                )
                prior_noise = torch.randn(
                    rows,
                    action_horizon,
                    action_dim,
                    device=device,
                    dtype=torch.float32,
                )
                prior_sigma = prior.sample_sigma(rows, device)
                prior_optimizer.zero_grad(set_to_none=True)
                loss_on, metrics = prior.flow_loss(
                    moved["action_target"],
                    cond_tokens,
                    cond_mask,
                    ex_on,
                    noise=prior_noise,
                    sigma=prior_sigma,
                )
                loss_wrong, _ = prior.flow_loss(
                    moved["action_target"],
                    wrong_tokens,
                    cond_mask,
                    ex_wrong,
                    noise=prior_noise,
                    sigma=prior_sigma,
                )
                cf = -F.logsigmoid(
                    (loss_wrong - loss_on) / cf_tau
                ).mean()
                total = loss_on + prior_cf_weight * cf
                total.backward()
                grad = float(
                    torch.nn.utils.clip_grad_norm_(
                        prior_params, grad_clip
                    )
                )
                prior_optimizer.step()
                running_prior["loss"] += float(total.detach())
                running_prior["flow"] += float(
                    metrics["flow"].detach()
                )
                running_prior["cf"] += float(cf.detach())
                running_prior["grad"] += grad
                count += 1
                if count % log_every == 0:
                    log(
                        f"prior epoch={prior_epoch} batch={count} "
                        f"loss={running_prior['loss'] / count:.4f} "
                        f"flow={running_prior['flow'] / count:.4f} "
                        f"cf={running_prior['cf'] / count:.4f} "
                        f"grad={running_prior['grad'] / count:.4f} "
                        f"elapsed={time.time() - started:.0f}s",
                        log_file,
                    )
            prior_scheduler.step()
            prior.eval()
            val_ades = []
            val_oracles = []
            with torch.no_grad():
                for index, batch in enumerate(val_loader):
                    if limit_val > 0 and index >= limit_val:
                        break
                    moved = move_batch(batch, device)
                    tokens = [str(token) for token in batch["token"]]
                    rows = len(tokens)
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
                    _, memory = retrieve_memory(
                        bank,
                        scene_out["keys"],
                        mode="on",
                        top_m=top_m,
                    )
                    out, _ = world_forward(
                        world_model,
                        bridge,
                        scene_out,
                        moved,
                        memory,
                        scene_registers=scene_registers,
                    )
                    cond_tokens, cond_mask = prior_condition_tokens(
                        scene_out, out
                    )
                    ex_on = exemplar_actions(
                        memory, rows, action_horizon, action_dim, device
                    )
                    noise = stack_deterministic_noise(
                        tokens,
                        (action_horizon, action_dim),
                        device,
                        seed=prior_noise_seed,
                    )
                    selection = stack_deterministic_noise(
                        tokens,
                        (top_m + 1,),
                        device,
                        seed=prior_selection_seed,
                    )
                    selection = 0.5 * (
                        1.0 + torch.erf(selection / math.sqrt(2.0))
                    )
                    sample, _ = prior.sample(
                        cond_tokens,
                        cond_mask,
                        ex_on,
                        noise=noise,
                        steps=eval_prior_steps,
                        selection_noise=selection,
                    )
                    ade, _ = trajectory_metrics(
                        sample, moved["action_target"].float()
                    )
                    val_ades.append(ade.cpu())
                    samples = []
                    for sample_index in range(
                        int(cfg.get("eval_prior_samples", 8))
                    ):
                        s_noise = stack_deterministic_noise(
                            tokens,
                            (action_horizon, action_dim),
                            device,
                            seed=prior_noise_seed
                            + 101 * sample_index,
                        )
                        s_selection = stack_deterministic_noise(
                            tokens,
                            (top_m + 1,),
                            device,
                            seed=prior_selection_seed
                            + 101 * sample_index,
                        )
                        s_selection = 0.5 * (
                            1.0
                            + torch.erf(
                                s_selection / math.sqrt(2.0)
                            )
                        )
                        s_action, _ = prior.sample(
                            cond_tokens,
                            cond_mask,
                            ex_on,
                            noise=s_noise,
                            steps=eval_prior_steps,
                            selection_noise=s_selection,
                        )
                        s_ade, _ = trajectory_metrics(
                            s_action, moved["action_target"].float()
                        )
                        samples.append(s_ade)
                    stacked = torch.stack(samples, dim=1)
                    val_oracles.append(
                        stacked.min(dim=1).values.cpu()
                    )
            val_ade = float(torch.cat(val_ades).mean())
            val_oracle = float(torch.cat(val_oracles).mean())
            summary_prior = {
                key: value / max(count, 1)
                for key, value in running_prior.items()
            }
            log(
                f"prior epoch={prior_epoch} "
                f"train={json.dumps(summary_prior)} "
                f"val_prior_ade={val_ade:.6f} "
                f"val_prior_oracle={val_oracle:.6f} "
                f"seconds={time.time() - started:.0f}",
                log_file,
            )
            if val_ade < best_prior_metric:
                best_prior_metric = val_ade
                best_prior_state = {
                    key: value.detach().cpu().clone()
                    for key, value in prior.state_dict().items()
                }
        prior.load_state_dict(best_prior_state, strict=True)
        if not math.isfinite(best_metric):
            best_metric = best_prior_metric
        best_state = {
            "world_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in world_model.state_dict().items()
            },
            "bridge_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in bridge.state_dict().items()
            },
            "prior_state_dict": best_prior_state,
            "scene_prior_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in scene_prior.state_dict().items()
            },
            "intervention_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in intervention_head.state_dict().items()
            },
            "action_lora_state_dict": (
                lora_state_dict(simwam) if lora_enabled else {}
            ),
        }
    if best_state is None:
        best_state = {
            "world_state_dict": world_model.state_dict(),
            "bridge_state_dict": bridge.state_dict(),
            "prior_state_dict": prior.state_dict(),
            "scene_prior_state_dict": scene_prior.state_dict(),
            "intervention_state_dict": intervention_head.state_dict(),
            "action_lora_state_dict": (
                lora_state_dict(simwam) if lora_enabled else {}
            ),
        }
    world_model.load_state_dict(best_state["world_state_dict"], strict=True)
    bridge.load_state_dict(best_state["bridge_state_dict"], strict=True)
    prior.load_state_dict(best_state["prior_state_dict"], strict=True)
    scene_prior.load_state_dict(
        best_state["scene_prior_state_dict"], strict=True
    )
    intervention_head.load_state_dict(
        best_state["intervention_state_dict"], strict=True
    )
    if lora_enabled and best_state.get("action_lora_state_dict"):
        simwam.action_expert.load_state_dict(
            best_state["action_lora_state_dict"], strict=False
        )
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "world_state_dict": best_state["world_state_dict"],
            "bridge_state_dict": best_state["bridge_state_dict"],
            "prior_state_dict": best_state["prior_state_dict"],
            "scene_prior_state_dict": best_state[
                "scene_prior_state_dict"
            ],
            "intervention_state_dict": best_state[
                "intervention_state_dict"
            ],
            "world_model_config": wm_cfg,
            "action_prior_config": prior_cfg,
            "scene_prior_config": scene_prior_cfg,
            "intervention_config": intervention_cfg,
            "action_adapter_config": action_adapter_cfg,
            "action_lora_state_dict": best_state.get(
                "action_lora_state_dict", {}
            ),
            "encoders": dict(config["encoders"]),
            "bank": dict(bank_cfg),
            "config": cfg,
            "model_config": dict(config["model"]),
        },
        checkpoint_file,
    )
    summary = {
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "bank_items": len(bank),
        "warmup_history": warmup_history,
        "history": history,
        "best_selection_metric": best_metric,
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
