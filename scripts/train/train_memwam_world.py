"""Train the end-to-end MemWAM world/prior/planner modules."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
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
from memwam.memory.episodic.storage import (
    build_bank_mask,
    load_memory_bank_tensors,
    pairwise_exclusion_mask,
)
from memwam.model import MemWAM
from memwam.model.checkpoint import load_state_dict_compatible
from memwam.model.generation.latent_prior import patchify_video_latent
from memwam.model.objectives import (
    flow_matching_loss,
    gaussian_prior_loss,
    memory_alignment_loss,
    planner_imitation_loss,
)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def log(message: str, log_file: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def compute_losses(
    model: MemWAM,
    batch: dict,
    config: dict,
    *,
    bank_keys: torch.Tensor | None = None,
    bank_values: torch.Tensor | None = None,
    bank_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
    train_cfg = config["training"]
    model_cfg = config["model"]
    scene_output, memory_output = model.encode_scene_memory(
        batch,
        bank_keys=bank_keys,
        bank_values=bank_values,
        bank_mask=bank_mask,
    )
    prior_outputs = model.predict_prior(memory_output)
    prior = gaussian_prior_loss(
        prior_outputs,
        batch["video_target"],
        batch["action_target"],
        patch_t=int(model_cfg.get("patch_t", 1)),
        patch_h=int(model_cfg.get("patch_h", 4)),
        patch_w=int(model_cfg.get("patch_w", 7)),
        video_weight=float(train_cfg.get("video_prior_weight", 1.0)),
        action_weight=float(train_cfg.get("action_prior_weight", 1.0)),
    )
    video_clean = patchify_video_latent(
        batch["video_target"],
        patch_t=int(model_cfg.get("patch_t", 1)),
        patch_h=int(model_cfg.get("patch_h", 4)),
        patch_w=int(model_cfg.get("patch_w", 7)),
    )
    timesteps = torch.rand(
        video_clean.shape[0], device=video_clean.device
    )
    noise_video = torch.randn_like(video_clean)
    noise_action = torch.randn_like(batch["action_target"])
    t_view = timesteps[:, None, None]
    noisy_video = (1.0 - t_view) * video_clean + t_view * noise_video
    noisy_action = (
        (1.0 - t_view) * batch["action_target"] + t_view * noise_action
    )
    flow_outputs = model.predict_flow(
        noisy_video,
        noisy_action,
        timesteps,
        memory_output,
    )
    flow = flow_matching_loss(
        flow_outputs,
        batch["video_target"],
        batch["action_target"],
        patch_t=int(model_cfg.get("patch_t", 1)),
        patch_h=int(model_cfg.get("patch_h", 4)),
        patch_w=int(model_cfg.get("patch_w", 7)),
        timesteps=timesteps,
        video_weight=float(train_cfg.get("video_flow_weight", 1.0)),
        action_weight=float(train_cfg.get("action_flow_weight", 1.0)),
        noise_video=noise_video,
        noise_action=noise_action,
    )
    planner_outputs = model.predict_planner(
        scene_output,
        memory_output,
        video_tokens=memory_output["static_tokens"],
    )
    planner = planner_imitation_loss(
        planner_outputs, batch["action_target"]
    )
    keys = model.memory_key_encoder(scene_output["pooled"])
    values = model.memory_value_encoder(
        batch["video_target"], batch["action_target"]
    )
    alignment = memory_alignment_loss(
        keys,
        values,
        temperature=float(train_cfg.get("alignment_temperature", 0.1)),
        mask=pairwise_exclusion_mask(
            list(batch.get("token", [])),
            list(batch.get("log", [])),
            keys.device,
        ),
    )
    total = (
        float(train_cfg.get("prior_weight", 1.0))
        * prior["prior_loss"]
        + float(train_cfg.get("flow_weight", 1.0)) * flow["flow_loss"]
        + float(train_cfg.get("planner_weight", 0.5))
        * planner["planner_loss"]
        + float(train_cfg.get("align_weight", 0.1)) * alignment
        + float(train_cfg.get("prototype_weight", 0.01))
        * memory_output["prototype_balance_loss"]
    )
    trajectories = planner_outputs["trajectories"]
    best_index = torch.argmin(
        (
            trajectories - batch["action_target"][:, None]
        )
        .abs()
        .mean(dim=(2, 3)),
        dim=1,
    )
    best_trajectory = trajectories[
        torch.arange(len(best_index), device=best_index.device), best_index
    ]
    planner_ade = torch.linalg.norm(
        best_trajectory[..., :2] - batch["action_target"][..., :2],
        dim=-1,
    ).mean()
    prior_ade = torch.linalg.norm(
        prior_outputs["action_mu"][..., :2]
        - batch["action_target"][..., :2],
        dim=-1,
    ).mean()
    metrics = {
        "loss": float(total.detach()),
        "prior_loss": float(prior["prior_loss"].detach()),
        "video_prior_loss": float(prior["video_prior_loss"]),
        "action_prior_loss": float(prior["action_prior_loss"]),
        "flow_loss": float(flow["flow_loss"].detach()),
        "video_flow_loss": float(flow["video_flow_loss"]),
        "action_flow_loss": float(flow["action_flow_loss"]),
        "planner_loss": float(planner["planner_loss"].detach()),
        "alignment_loss": float(alignment.detach()),
        "prototype_balance_loss": float(
            memory_output["prototype_balance_loss"].detach()
        ),
        "prior_action_ade": float(prior_ade.detach()),
        "planner_ade": float(planner_ade.detach()),
    }
    tables = {
        "scene_output": scene_output,
        "memory_output": memory_output,
        "prior_outputs": prior_outputs,
        "planner_outputs": planner_outputs,
    }
    return total, metrics, tables


def evaluate(
    model: MemWAM,
    loader: torch.utils.data.DataLoader,
    config: dict,
    device: torch.device,
    *,
    bank_keys: torch.Tensor | None,
    bank_values: torch.Tensor | None,
    bank_records: list | None = None,
    limit_batches: int,
    eval_sample: bool = False,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    sample_metrics: dict[str, float] = {}
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if limit_batches > 0 and batch_index >= limit_batches:
                break
            moved = move_batch(batch, device)
            bank_mask = (
                build_bank_mask(
                    bank_records,
                    list(moved.get("token", [])),
                    list(moved.get("log", [])),
                    device,
                )
                if bank_keys is not None
                else None
            )
            _, metrics, tables = compute_losses(
                model,
                moved,
                config,
                bank_keys=bank_keys,
                bank_values=bank_values,
                bank_mask=bank_mask,
            )
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
            if eval_sample and batch_index == 0 and not sample_metrics:
                sampled = model.sample_latents(
                    tables["memory_output"],
                    tables["prior_outputs"],
                    handoff_time=float(
                        config["training"].get("handoff_time", 0.5)
                    ),
                    steps=int(
                        config["training"].get("sample_steps", 4)
                    ),
                    deterministic=True,
                )
                target = moved["action_target"]
                pred = sampled["action_trajectory"]
                sample_metrics["sample_action_ade"] = float(
                    torch.linalg.norm(pred[..., :2] - target[..., :2], dim=-1)
                    .mean()
                    .detach()
                )
                sample_metrics["sample_action_l1"] = float(
                    (pred - target).abs().mean().detach()
                )
                sample_metrics["video_latent_rmse"] = float(
                    (
                        sampled["video_latent"]
                        - moved["video_target"]
                    )
                    .pow(2)
                    .mean()
                    .sqrt()
                    .detach()
                )
            count += 1
    if count == 0:
        return {}
    averaged = {key: value / count for key, value in totals.items()}
    averaged.update(sample_metrics)
    return averaged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/train_world.yaml"
    )
    parser.add_argument("--resume", default="")
    parser.add_argument("--memory_bank", default="")
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    train_cfg = dict(config.get("training", {}))
    data_cfg = dict(config.get("data", {}))
    bank_cfg = dict(config.get("memory_bank", {}))
    output_dir = resolve(train_cfg.get("output_dir", "outputs/memwam_model/checkpoints"))
    os.makedirs(output_dir, exist_ok=True)
    log_file = resolve(train_cfg.get("log_file", ""))
    summary_file = resolve(train_cfg.get("summary_file", ""))
    checkpoint_file = resolve(
        train_cfg.get("checkpoint_file", os.path.join(output_dir, "checkpoint_last.pt"))
    )
    best_checkpoint_file = resolve(
        train_cfg.get("best_checkpoint_file", os.path.join(output_dir, "checkpoint_best.pt"))
    )
    seed = int(train_cfg.get("seed", data_cfg.get("seed", 0)))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_name = args.device or train_cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    cache_dir = resolve(data_cfg.get("packed_cache", ""))
    meta = load_meta(cache_dir)
    records = list(meta["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(records))[:max_records]
        records = [records[int(index)] for index in order]
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        seed,
    )
    if not val_records:
        val_records = train_records[:1]
    model = MemWAM(**config.get("model", {}))
    resume_path = resolve(
        args.resume or train_cfg.get("init_checkpoint", "")
    )
    if resume_path and os.path.isfile(resume_path):
        payload = torch.load(
            resume_path, map_location="cpu", weights_only=False
        )
        report = load_state_dict_compatible(
            model, payload["state_dict"]
        )
        log(
            f"resumed={resume_path} missing={len(report['missing_keys'])} "
            f"skipped={len(report['unexpected_keys'])}",
            log_file,
        )
    model.to(device)
    model.set_trainable(train_cfg.get("stage", "world"))
    bank_path = resolve(args.memory_bank or bank_cfg.get("path", ""))
    bank_keys = None
    bank_values = None
    bank_records = None
    if bank_path and os.path.isfile(bank_path):
        bank_keys, bank_values, bank_records = load_memory_bank_tensors(
            bank_path, device
        )
        if bank_keys.shape[0] == 0:
            bank_keys = None
            bank_values = None
            bank_records = None
    if bank_keys is not None:
        model.set_memory_bank(bank_keys, bank_values)
    train_dataset = MemWAMPackedDataset(
        train_records,
        cache_dir,
        route_bev_path=resolve(data_cfg.get("route_bev", "")),
        agent_tokens_path=resolve(data_cfg.get("agent_tokens", "")),
        visual_features_path=resolve(data_cfg.get("visual_features", "")),
        use_route_bev=bool(data_cfg.get("use_route_bev", True)),
        use_agents=bool(data_cfg.get("use_agents", True)),
        use_visual=bool(data_cfg.get("use_visual", True)),
    )
    val_dataset = MemWAMPackedDataset(
        val_records,
        cache_dir,
        route_bev_path=resolve(data_cfg.get("route_bev", "")),
        agent_tokens_path=resolve(data_cfg.get("agent_tokens", "")),
        visual_features_path=resolve(data_cfg.get("visual_features", "")),
        use_route_bev=bool(data_cfg.get("use_route_bev", True)),
        use_agents=bool(data_cfg.get("use_agents", True)),
        use_visual=bool(data_cfg.get("use_visual", True)),
    )
    batch_size = max(int(train_cfg.get("batch_size", 8)), 1)
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": int(train_cfg.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    parameters = model.trainable_parameters(
        train_cfg.get("stage", "world")
    )
    optimizer = torch.optim.AdamW(
        [p for p in parameters if p.requires_grad],
        lr=float(train_cfg.get("lr", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    log(
        f"device={device} train={len(train_records)} val={len(val_records)} "
        f"bank={0 if bank_keys is None else bank_keys.shape[0]} "
        f"params={sum(p.numel() for p in model.parameters() if p.requires_grad)}",
        log_file,
    )
    history = []
    best_metric = float("inf")
    for epoch in range(int(train_cfg.get("epochs", 1))):
        model.train()
        running: dict[str, float] = {}
        batches = 0
        epoch_started = time.time()
        limit_train = int(train_cfg.get("limit_train_batches", 0))
        for batch_index, batch in enumerate(train_loader):
            if limit_train > 0 and batch_index >= limit_train:
                break
            moved = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            bank_mask = (
                build_bank_mask(
                    bank_records,
                    list(moved.get("token", [])),
                    list(moved.get("log", [])),
                    device,
                )
                if bank_keys is not None
                else None
            )
            total, metrics, _ = compute_losses(
                model,
                moved,
                config,
                bank_keys=bank_keys,
                bank_values=bank_values,
                bank_mask=bank_mask,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, float(train_cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + float(value)
            batches += 1
            if batches % 20 == 0:
                log(
                    f"epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running.get('loss', 0.0) / batches:.5f} "
                    f"elapsed={time.time() - epoch_started:.1f}s",
                    log_file,
                )
        epoch_metrics = {
            key: value / max(batches, 1)
            for key, value in running.items()
        }
        record = {"epoch": epoch, "train": epoch_metrics}
        eval_every = int(train_cfg.get("eval_every", 1))
        if (epoch + 1) % max(eval_every, 1) == 0:
            val_metrics = evaluate(
                model,
                val_loader,
                config,
                device,
                bank_keys=bank_keys,
                bank_values=bank_values,
                bank_records=bank_records,
                limit_batches=int(train_cfg.get("limit_val_batches", 0)),
                eval_sample=True,
            )
            record["validation"] = val_metrics
            metric = float(val_metrics.get("loss", float("inf")))
            if metric < best_metric:
                best_metric = metric
                model.save(
                    best_checkpoint_file,
                    extra={
                        "epoch": epoch,
                        "metrics": val_metrics,
                        "config": config,
                    },
                )
                log(
                    f"saved best epoch={epoch} loss={metric:.5f}",
                    log_file,
                )
        history.append(record)
        log(
            f"epoch={epoch} train_loss={epoch_metrics.get('loss', 0):.5f} "
            f"val_loss={record.get('validation', {}).get('loss', -1):.5f} "
            f"prior_ade={record.get('validation', {}).get('prior_action_ade', -1):.5f} "
            f"planner_ade={record.get('validation', {}).get('planner_ade', -1):.5f} "
            f"seconds={time.time() - epoch_started:.1f}",
            log_file,
        )
    model.save(
        checkpoint_file,
        extra={"epoch": int(train_cfg.get("epochs", 1)) - 1, "config": config},
    )
    summary = {
        "config_path": config_path,
        "device": str(device),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "memory_bank": bank_path if bank_keys is not None else "",
        "history": history,
        "checkpoint": checkpoint_file,
        "best_checkpoint": best_checkpoint_file,
    }
    if summary_file:
        os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log(f"done checkpoint={checkpoint_file}", log_file)


if __name__ == "__main__":
    main()
