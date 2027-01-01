"""Validate route-familiarity memory modes and step efficiency on val."""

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
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.memory_flow import (
    attach_memory_kv,
    rollout_memory_action_latents,
)
from memwam.model.simwam.rollout import deterministic_noise
from memwam.model.simwam.safety import interaction_safety_metrics
from memwam.paths import SIMWAM_CHECKPOINT
from scripts.train.train_route_familiarity_flow import (
    build_kv_projector,
    dataset_kwargs,
    load_reader_bank,
    resolve,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/route_familiarity_flow.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 4, 8, 20])
    parser.add_argument("--limit_batches", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["flow"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    checkpoint_path = resolve(
        args.checkpoint or cfg["output"]["checkpoint_file"]
    )
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    bank, log_to_id = load_reader_bank(
        resolve(config["route_memory"]["bank_file"])
    )
    reader = RouteFamiliarityReader(
        bank=bank, **payload["reader_config"]
    ).to(device)
    reader.load_state_dict(payload["reader_state_dict"], strict=True)
    reader.eval()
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
    kv_projector.load_state_dict(
        payload["kv_projector_state_dict"], strict=True
    )
    kv_projector.eval()
    log(f"checkpoint={checkpoint_path}")

    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    _, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    dataset = MemWAMPackedDataset(
        val_records, cache_dir, **dataset_kwargs(data_cfg)
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=max(int(cfg.get("val_batch_size", 8)), 1),
        shuffle=False,
        num_workers=0,
    )
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    action_horizon = int(config["model"]["action_horizon"])
    action_dim = int(config["model"]["action_dim"])
    modes = list(cfg.get("eval_modes", ["on", "off", "shuffled"]))
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    start_sigma = float(cfg.get("start_sigma", 1.0))
    steps_list = sorted({int(step) for step in args.steps if int(step) > 0})
    safety_cfg = {
        "margin": float(cfg.get("safety_margin", 0.5)),
        "tau": float(cfg.get("safety_softmin_tau", 0.15)),
        "ego_radius": float(cfg.get("safety_ego_radius", 1.0)),
        "extent_scale": float(cfg.get("safety_agent_extent_scale", 0.5)),
    }
    per_step = {
        str(step): {
            mode: {
                "ade": [],
                "fde": [],
                "l1": [],
                "familiarity_gate": [],
                "retrieval_cosine": [],
                "collision": [],
                "violation": [],
                "min_clearance": [],
            }
            for mode in modes
        }
        for step in steps_list
    }
    familiarity_values = []
    started = time.time()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if args.limit_batches > 0 and batch_index >= args.limit_batches:
                break
            moved = move_batch(batch, device)
            batch_size = int(moved["action_target"].shape[0])
            first_latents = moved["video_target"][:, :, 0:1].to(
                device=device, dtype=simwam.torch_dtype
            )
            condition = build_action_condition(
                simwam,
                first_frame_latents=first_latents,
                contexts=text_context.expand(batch_size, -1, -1),
                context_masks=text_mask.expand(batch_size, -1),
                proprios=moved["proprio"],
                action_horizon=action_horizon,
            )
            target = moved["action_target"].float()
            if "familiarity" in moved:
                familiarity_values.append(
                    moved["familiarity"].float().cpu()
                )
            else:
                familiarity_values.append(torch.zeros(batch_size))
            noises = torch.stack(
                [
                    deterministic_noise(
                        0, str(token), (action_horizon, action_dim), device
                    )
                    for token in batch["token"]
                ],
                dim=0,
            ).to(dtype=simwam.torch_dtype)
            log_ids = torch.tensor(
                [
                    log_to_id.get(str(log_name), -1)
                    for log_name in batch["log"]
                ],
                device=device,
                dtype=torch.long,
            )
            conditions = {"off": condition}
            memory_outs = {}
            for mode in ("on", "shuffled"):
                if mode not in modes:
                    continue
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
                    log_ids=log_ids,
                    memory_mode=mode,
                    shuffle_seed=shuffle_seed,
                )
                memory_tokens = memory_out["familiarity_memory_tokens"]
                memory_mask = memory_out["familiarity_token_mask"]
                kv_cache = kv_projector(
                    memory_tokens,
                    memory_mask,
                    dtype=simwam.torch_dtype,
                    token_gate=memory_out["familiarity_gate"],
                )
                conditions[mode] = attach_memory_kv(condition, kv_cache)
                memory_outs[mode] = memory_out
            for step in steps_list:
                for mode in modes:
                    latents = rollout_memory_action_latents(
                        simwam,
                        noises,
                        start_sigma,
                        step,
                        conditions[mode],
                    )
                    difference = latents[..., :2] - target[..., :2]
                    entry = per_step[str(step)][mode]
                    entry["ade"].append(
                        torch.linalg.norm(difference, dim=-1)
                        .mean(dim=-1)
                        .cpu()
                    )
                    entry["fde"].append(
                        torch.linalg.norm(difference[:, -1], dim=-1).cpu()
                    )
                    entry["l1"].append(
                        F.l1_loss(latents, target, reduction="none")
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
                            softmin_tau=safety_cfg["tau"],
                            ego_radius=safety_cfg["ego_radius"],
                            agent_extent_scale=safety_cfg["extent_scale"],
                        )
                        entry["collision"].append(
                            safety_metrics["collision_mask"]
                            .float()
                            .cpu()
                        )
                        entry["violation"].append(
                            torch.relu(
                                safety_cfg["margin"]
                                - safety_metrics["softmin_clearance"]
                            ).cpu()
                        )
                        entry["min_clearance"].append(
                            safety_metrics["min_clearance"].cpu()
                        )
                    if mode in memory_outs:
                        entry["familiarity_gate"].append(
                            memory_outs[mode]["familiarity_gate_mean"]
                            .float()
                            .cpu()
                        )
                        entry["retrieval_cosine"].append(
                            memory_outs[mode]["familiarity"]
                            .float()
                            .cpu()
                        )
            if (batch_index + 1) % 20 == 0:
                log(
                    f"val batches={batch_index + 1} elapsed={time.time() - started:.1f}s"
                )
    familiarity = torch.cat(familiarity_values).numpy()
    median = float(np.median(familiarity))
    familiar_mask = familiarity > median
    summary = {
        "checkpoint": checkpoint_path,
        "val_batches": batch_index + 1,
        "val_samples": int(len(familiarity)),
        "familiarity_median": median,
        "steps": {},
    }
    for step in steps_list:
        step_summary = {}
        for mode in modes:
            entry = per_step[str(step)][mode]
            ade = torch.cat(entry["ade"]).numpy()
            fde = torch.cat(entry["fde"]).numpy()
            l1 = torch.cat(entry["l1"]).numpy()
            mode_summary = {
                "ade": float(ade.mean()),
                "fde": float(fde.mean()),
                "l1": float(l1.mean()),
                "familiar_ade": float(ade[familiar_mask].mean()),
                "novel_ade": float(ade[~familiar_mask].mean()),
            }
            if entry["familiarity_gate"]:
                gates = torch.cat(entry["familiarity_gate"]).numpy()
                mode_summary["familiarity_gate"] = float(gates.mean())
                mode_summary["familiarity_gate_familiar"] = float(
                    gates[familiar_mask].mean()
                )
                mode_summary["familiarity_gate_novel"] = float(
                    gates[~familiar_mask].mean()
                )
                mode_summary["retrieval_cosine"] = float(
                    torch.cat(entry["retrieval_cosine"]).mean()
                )
            if entry["collision"]:
                mode_summary["collision_rate"] = float(
                    torch.cat(entry["collision"]).mean()
                )
                mode_summary["mean_violation"] = float(
                    torch.cat(entry["violation"]).mean()
                )
                mode_summary["mean_min_clearance"] = float(
                    torch.cat(entry["min_clearance"]).mean()
                )
            step_summary[mode] = mode_summary
        if "on" in step_summary:
            for mode in modes:
                if mode == "on":
                    continue
                step_summary[f"on_minus_{mode}"] = {
                    "ade": step_summary["on"]["ade"]
                    - step_summary[mode]["ade"],
                    "familiar_ade": step_summary["on"]["familiar_ade"]
                    - step_summary[mode]["familiar_ade"],
                    "novel_ade": step_summary["on"]["novel_ade"]
                    - step_summary[mode]["novel_ade"],
                }
        summary["steps"][str(step)] = step_summary
        log(f"step={step} {json.dumps(step_summary)}")
    output_path = args.out or os.path.join(
        os.path.dirname(resolve(cfg["output"]["summary_file"])),
        "eval_route_familiarity_val.json",
    )
    if not os.path.isabs(output_path):
        output_path = resolve(output_path)
    os.makedirs(
        os.path.dirname(os.path.abspath(output_path)), exist_ok=True
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"saved {output_path}")


if __name__ == "__main__":
    main()
