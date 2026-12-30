"""Train strategy-memory action initialization through frozen SimWAM."""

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
from memwam.model.memory.assignment import diversity_loss
from memwam.model.simwam.memory_init import (
    build_action_condition,
    memory_action_state,
    rollout_action_latents,
)
from memwam.paths import SIMWAM_CHECKPOINT
from scripts.train.train_action_memory_injection import build_action_model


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


def candidate_losses(
    candidates: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    expanded = target[:, None].float().expand_as(candidates.float())
    return F.smooth_l1_loss(
        candidates.float(),
        expanded,
        beta=0.05,
        reduction="none",
    ).mean(dim=(-1, -2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/integrate_simwam.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--limit_train_batches", type=int, default=-1)
    parser.add_argument("--limit_val_batches", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["action_integration"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(output_cfg["log_file"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_action_model(config, cfg, device)
    init_checkpoint = resolve(cfg.get("init_checkpoint", ""))
    if init_checkpoint:
        payload = torch.load(
            init_checkpoint, map_location="cpu", weights_only=False
        )
        report = model.load_state_dict(
            payload["state_dict"], strict=False
        )
        log(
            f"init={init_checkpoint} missing={len(report.missing_keys)} "
            f"unexpected={len(report.unexpected_keys)}",
            log_file,
        )
    model.eval()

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
    loader_kwargs = {
        "batch_size": max(int(cfg.get("batch_size", 8)), 1),
        "num_workers": int(cfg.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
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
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    action_horizon = int(config["model"]["action_horizon"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    log(
        f"integrated action train={len(train_records)} "
        f"val={len(val_records)} trainable_params="
        f"{sum(p.numel() for p in trainable)} device={device}",
        log_file,
    )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg.get("lr", 2e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = (
        args.epochs if args.epochs >= 0 else int(cfg.get("epochs", 2))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    sigma_min = float(cfg.get("handoff_sigma_min", 0.3))
    sigma_max = float(cfg.get("handoff_sigma_max", 0.7))
    train_steps = int(cfg.get("train_rollout_steps", 2))
    trajectory_weight = float(cfg.get("trajectory_weight", 0.5))
    selection_weight = float(cfg.get("selection_weight", 0.2))
    critic_weight = float(cfg.get("critic_weight", 0.5))
    diversity_weight = float(cfg.get("diversity_weight", 0.02))
    on_prob = float(cfg.get("memory_on_prob", 0.8))
    off_prob = float(cfg.get("memory_off_prob", 0.1))
    shuffle_prob = max(1.0 - on_prob - off_prob, 0.0)
    probabilities = np.asarray([on_prob, off_prob, shuffle_prob])
    probabilities = probabilities / max(probabilities.sum(), 1e-8)
    modes = ["on", "off", "shuffled"]
    eval_modes = list(cfg.get("eval_modes", modes))
    eval_sigma = float(cfg.get("eval_handoff_sigma", 0.5))
    eval_steps = [int(value) for value in cfg.get("eval_steps", [1, 2, 4])]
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
        else int(cfg.get("limit_val_batches", 0))
    )

    def build_condition(moved: dict) -> tuple:
        batch_size = int(moved["action_target"].shape[0])
        with torch.no_grad():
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
        return condition

    def run_hshf(batch: dict, moved: dict, mode: str, shuffle: int):
        return model(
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

    def evaluate() -> dict:
        model.eval()
        metrics = {
            mode: {
                str(step): {"ade": [], "l1": []} for step in eval_steps
            }
            for mode in eval_modes
        }
        selected_ade = {mode: [] for mode in eval_modes}
        with torch.no_grad():
            for batch_index, batch in enumerate(val_loader):
                if limit_val > 0 and batch_index >= limit_val:
                    break
                moved = move_batch(batch, device)
                condition = build_condition(moved)
                target = moved["action_target"].float()
                for mode in eval_modes:
                    out = run_hshf(
                        batch, moved, mode, shuffle_seed
                    )
                    candidates = out["candidates"].float()
                    chosen = out["scores"].argmax(dim=1)
                    index = torch.arange(
                        candidates.shape[0], device=device
                    )
                    selected = candidates[index, chosen]
                    selected_ade[mode].append(
                        float(
                            torch.linalg.norm(
                                selected[..., :2] - target[..., :2],
                                dim=-1,
                            ).mean()
                        )
                    )
                    for step_count in eval_steps:
                        latents = rollout_action_latents(
                            simwam,
                            memory_action_state(
                                selected.to(simwam.torch_dtype),
                                eval_sigma,
                                torch.zeros_like(
                                    selected,
                                    dtype=simwam.torch_dtype,
                                ),
                            ),
                            eval_sigma,
                            step_count,
                            condition,
                        )
                        values = metrics[mode][str(step_count)]
                        values["ade"].append(
                            float(
                                torch.linalg.norm(
                                    latents[..., :2] - target[..., :2],
                                    dim=-1,
                                ).mean()
                            )
                        )
                        values["l1"].append(
                            float(F.l1_loss(latents, target))
                        )
        summary = {}
        for mode in eval_modes:
            summary[mode] = {
                "hshf_selected_ade": float(
                    np.mean(selected_ade[mode])
                ),
                "rollout": {
                    step: {
                        "ade": round(float(np.mean(values["ade"])), 6),
                        "l1": round(float(np.mean(values["l1"])), 6),
                    }
                    for step, values in metrics[mode].items()
                },
            }
        return summary

    history = []
    best_metric = float("inf")
    best_state = None
    last_step_key = str(eval_steps[-1])
    for epoch in range(epochs):
        model.train()
        model.key_encoder.eval()
        running = {}
        running_ade = 0.0
        batches = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader):
            if limit_train > 0 and batch_index >= limit_train:
                break
            moved = move_batch(batch, device)
            mode = str(
                np.random.default_rng(
                    seed + epoch * 100000 + batch_index
                ).choice(modes, p=probabilities)
            )
            optimizer.zero_grad(set_to_none=True)
            condition = build_condition(moved)
            out = run_hshf(
                batch,
                moved,
                mode,
                seed + epoch * 100000 + batch_index,
            )
            target = moved["action_target"].float()
            candidates = out["candidates"].float()
            scores = out["scores"].float()
            losses = candidate_losses(candidates, target)
            best = losses.argmin(dim=1)
            chosen = scores.argmax(dim=1)
            index = torch.arange(candidates.shape[0], device=device)
            selected = candidates[index, chosen]
            sigma = torch.empty(
                candidates.shape[0], device=device
            ).uniform_(sigma_min, sigma_max)
            noise = torch.randn_like(selected)
            state = memory_action_state(
                selected.to(simwam.torch_dtype), sigma, noise
            )
            latents = rollout_action_latents(
                simwam, state, sigma, train_steps, condition
            )
            rollout_loss = F.smooth_l1_loss(
                latents, target, beta=0.05
            )
            trajectory_loss = losses.gather(
                1, best[:, None]
            ).mean()
            selection_loss = F.cross_entropy(scores, best)
            normalized = (
                losses - losses.mean(dim=1, keepdim=True)
            ) / losses.std(dim=1, keepdim=True).clamp_min(1e-6)
            critic_loss = F.mse_loss(scores, -normalized.detach())
            slot_diversity = diversity_loss(out["slots"].mean(dim=0))
            loss = (
                rollout_loss
                + trajectory_weight * trajectory_loss
                + selection_weight * selection_loss
                + critic_weight * critic_loss
                + diversity_weight * slot_diversity
            )
            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    trainable, float(cfg.get("grad_clip", 1.0))
                )
            )
            optimizer.step()
            values = {
                "loss": float(loss.detach()),
                "rollout": float(rollout_loss.detach()),
                "trajectory": float(trajectory_loss.detach()),
                "selection": float(selection_loss.detach()),
                "grad_norm": grad_norm,
            }
            for key, value in values.items():
                running[key] = running.get(key, 0.0) + value
            running_ade += float(
                torch.linalg.norm(
                    latents[..., :2] - target[..., :2], dim=-1
                ).mean()
            )
            batches += 1
            if batches % log_every == 0:
                log(
                    f"action epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running['loss'] / batches:.5f} "
                    f"rollout={running['rollout'] / batches:.5f} "
                    f"traj={running['trajectory'] / batches:.5f} "
                    f"sel={running['selection'] / batches:.5f} "
                    f"grad={running['grad_norm'] / batches:.4f} "
                    f"ade={running_ade / batches:.5f} mode={mode} "
                    f"elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        val_metrics = evaluate()
        on_metric = val_metrics.get("on", {}).get(
            "rollout", {}
        ).get(last_step_key, {})
        record = {
            "epoch": epoch,
            "train": {
                "loss": running.get("loss", 0.0) / max(batches, 1),
                "rollout": running.get("rollout", 0.0)
                / max(batches, 1),
                "trajectory": running.get("trajectory", 0.0)
                / max(batches, 1),
                "action_ade": running_ade / max(batches, 1),
            },
            "validation": val_metrics,
        }
        history.append(record)
        log(
            f"action epoch={epoch} train={json.dumps(record['train'])} "
            f"val={json.dumps(val_metrics)} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        primary = float(on_metric.get("ade", float("inf")))
        if primary < best_metric:
            best_metric = primary
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
                if not key.startswith("key_encoder.")
            }
            log(
                f"saved best epoch={epoch} val_on_ade={primary:.6f}",
                log_file,
            )
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "state_dict": {
                key: value
                for key, value in model.state_dict().items()
                if not key.startswith("key_encoder.")
            },
            "config": cfg,
            "model_config": dict(config["model"]),
        },
        checkpoint_file,
    )
    summary = {
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "best_val_on_rollout_ade": best_metric,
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
        f"saved checkpoint={checkpoint_file} best_ade={best_metric:.6f}",
        log_file,
    )


if __name__ == "__main__":
    main()
