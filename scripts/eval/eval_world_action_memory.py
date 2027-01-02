"""Evaluate MemWAM episodic world model, bridge and mixture-flow prior."""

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
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.action_flow import rollout_action_latents
from memwam.model.simwam.world_context import attach_context_tokens
from memwam.paths import SIMWAM_CHECKPOINT
from scripts.train.train_world_action_memory import (
    build_dataset_kwargs,
    collision_rate,
    exemplar_actions,
    load_encoders,
    load_world_bundle,
    log,
    prior_condition_tokens,
    resolve,
    retrieve_memory,
    stack_deterministic_noise,
    trajectory_metrics,
    world_agent_metrics,
    world_forward,
    encode_scene,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/world_action_memory.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["train"])
    eval_cfg = dict(cfg["eval"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(
        eval_cfg.get(
            "log_file",
            "outputs/memwam_model/logs/eval_world_action_memory.log",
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
        eval_cfg.get("checkpoint", output_cfg["checkpoint_file"])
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
    world_model, bridge, prior, scene_prior, _ = load_world_bundle(
        payload, config, device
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
        args.limit if args.limit >= 0 else int(eval_cfg.get("limit", 0))
    )
    if limit > 0:
        val_records = val_records[:limit]
    dataset = MemWAMPackedDataset(
        val_records,
        cache_dir,
        **build_dataset_kwargs(data_cfg),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=max(int(eval_cfg.get("batch_size", 8)), 1),
        shuffle=False,
        num_workers=0,
    )
    modes = list(
        eval_cfg.get("modes", ["off", "on", "shuffled", "fallback"])
    )
    action_steps = int(eval_cfg.get("action_steps", 8))
    prior_steps = int(eval_cfg.get("prior_steps", 8))
    prior_samples = max(int(eval_cfg.get("prior_samples", 8)), 1)
    start_sigma = float(cfg.get("start_sigma", 1.0))
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    prior_noise_seed = int(cfg.get("prior_noise_seed", 7))
    selection_seed = int(cfg.get("prior_selection_seed", 31))
    top_m = int(config["world_model"].get("memory_top_m", 4))
    collision_tau = float(cfg.get("collision_softmin_tau", 0.15))
    collision_radius = float(cfg.get("collision_ego_radius", 1.0))
    collision_extent = float(
        cfg.get("collision_agent_extent_scale", 0.5)
    )
    action_horizon = int(config["model"]["action_horizon"])
    action_dim = int(config["model"]["action_dim"])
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
            "prior_oracle_ade": [],
            "prior_sample_mean_ade": [],
            "planner_ade": [],
            "planner_fde": [],
            "planner_collision": [],
        }
        for mode in modes
    }
    processed = 0
    started = time.time()
    with torch.no_grad():
        for batch in loader:
            moved = move_batch(batch, device)
            tokens = [str(token) for token in batch["token"]]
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
            for mode in modes:
                entry = accum[mode]
                if mode == "off":
                    actions = rollout_action_latents(
                        simwam,
                        action_noise,
                        start_sigma,
                        action_steps,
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
                    out, target_regs, target_agents, target_mask
                )
                memory_loss = F.mse_loss(
                    out["memory_registers"].float(), target_regs.float()
                )
                agent_metrics = world_agent_metrics(
                    world_model,
                    out["predicted_agents"],
                    target_agents,
                    target_mask,
                )
                entry["register_mse"].append(
                    torch.full((rows,), float(metrics["register_mse"]))
                )
                entry["register_cos"].append(
                    torch.full((rows,), float(metrics["register_cos"]))
                )
                entry["agent_nrmse"].append(
                    torch.full(
                        (rows,), float(agent_metrics["agent_nrmse"])
                    )
                )
                entry["agent_rmse"].append(
                    torch.full(
                        (rows,), float(agent_metrics["agent_rmse"])
                    )
                )
                entry["memory_mse"].append(
                    torch.full((rows,), float(memory_loss))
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
                components = 1 if mode == "fallback" else top_m + 1
                sample_ades = []
                single_action = None
                for sample_index in range(prior_samples):
                    noise = stack_deterministic_noise(
                        tokens,
                        (action_horizon, action_dim),
                        device,
                        seed=prior_noise_seed + 101 * sample_index,
                    )
                    selection = stack_deterministic_noise(
                        tokens,
                        (components,),
                        device,
                        seed=selection_seed
                        + 101 * sample_index,
                    )
                    selection = 0.5 * (
                        1.0
                        + torch.erf(selection / math.sqrt(2.0))
                    )
                    sample_action, _ = prior.sample(
                        cond_tokens,
                        cond_mask,
                        exemplar,
                        noise=noise,
                        steps=prior_steps,
                        selection_noise=selection,
                    )
                    if sample_index == 0:
                        single_action = sample_action
                    sample_ade, _ = trajectory_metrics(
                        sample_action, action_target
                    )
                    sample_ades.append(sample_ade)
                prior_ade, prior_fde = trajectory_metrics(
                    single_action, action_target
                )
                entry["prior_ade"].append(prior_ade.cpu())
                entry["prior_fde"].append(prior_fde.cpu())
                entry["prior_collision"].append(
                    collision_rate(
                        single_action,
                        moved,
                        softmin_tau=collision_tau,
                        ego_radius=collision_radius,
                        agent_extent_scale=collision_extent,
                    )
                )
                stacked = torch.stack(sample_ades, dim=1)
                entry["prior_sample_mean_ade"].append(
                    stacked.mean(dim=1).cpu()
                )
                entry["prior_oracle_ade"].append(
                    stacked.min(dim=1).values.cpu()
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
                    action_steps,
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
            processed += rows
            elapsed = time.time() - started
            log(
                f"eval processed={processed}/{len(val_records)} "
                f"elapsed={elapsed:.0f}s",
                log_file,
            )
    summary = {
        "checkpoint": checkpoint_path,
        "tokens": processed,
        "action_steps": action_steps,
        "prior_steps": prior_steps,
        "prior_samples": prior_samples,
        "modes": {},
    }
    for mode in modes:
        summary["modes"][mode] = {
            key: float(torch.cat(values).mean())
            for key, values in accum[mode].items()
            if values
        }
    log(f"summary={json.dumps(summary)}", log_file)
    summary_file = resolve(
        args.out
        or eval_cfg.get(
            "summary_file",
            "outputs/memwam_model/summaries/eval_world_action_memory.json",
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
