"""Train and validate the video-side PSSF memory injection module."""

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

from memwam.data.packed import load_meta, split_records_by_log
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.memory.prototype.storage import load_static_structure_bank
from memwam.model.memory.prototype_retrieval import PrototypeLogIndex
from memwam.model.memory.static_injection import PSSFVideoMemoryRollout
from memwam.model.memory.static_structure import (
    StaticStructurePrototypeMemory,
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


def move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def latent_stats(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    prediction = prediction.float()
    target = target.float()
    mse = (prediction - target).pow(2).mean()
    return {
        "rmse": float(mse.sqrt()),
        "mae": float((prediction - target).abs().mean()),
        "cosine": float(
            F.cosine_similarity(
                prediction.flatten(1), target.flatten(1), dim=-1
            ).mean()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/inject_prototype_memory.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["video_injection"])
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

    static_payload = torch.load(
        resolve(cfg["static_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    saved_cfg = dict(static_payload["config"])
    dims = dict(saved_cfg["model"])
    static_model = StaticStructurePrototypeMemory(
        d_model=int(saved_cfg["d_model"]),
        heads=4,
        dropout=0.05,
        key_dim=int(saved_cfg["key_dim"]),
        num_prototypes=int(saved_cfg["num_prototypes"]),
        latent_channels=int(dims["latent_channels"]),
        patch_t=int(dims["patch_t"]),
        patch_h=int(dims["patch_h"]),
        patch_w=int(dims["patch_w"]),
        latent_frames=int(dims["latent_frames"]),
        latent_height=int(dims["latent_height"]),
        latent_width=int(dims["latent_width"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
    )
    static_model.load_state_dict(static_payload["state_dict"], strict=True)
    query_encoder = static_model.encoder
    query_encoder.eval()
    for parameter in query_encoder.parameters():
        parameter.requires_grad_(False)
    bank = load_static_structure_bank(resolve(cfg["static_bank"]))
    bank_keys = torch.from_numpy(bank["keys"])
    bank_tokens = torch.from_numpy(bank["tokens"]).float()
    log_index = PrototypeLogIndex(
        bank["member_logs"],
        bank["member_proto"],
        bank_keys.shape[0],
    )
    model = PSSFVideoMemoryRollout(
        query_encoder=query_encoder,
        bank_keys=bank_keys,
        bank_tokens=bank_tokens,
        log_index=log_index,
        d_model=int(cfg.get("d_model", 96)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        visual_dim=int(config["model"].get("visual_dim", 7055)),
        retrieval_top_m=int(cfg.get("retrieval_top_m", 4)),
        num_slots=int(cfg.get("num_slots", 108)),
        slot_rounds=int(cfg.get("slot_rounds", 2)),
        rollout_steps=int(cfg.get("rollout_steps", 3)),
        latent_channels=int(dims["latent_channels"]),
        patch_t=int(dims["patch_t"]),
        patch_h=int(dims["patch_h"]),
        patch_w=int(dims["patch_w"]),
        latent_frames=int(dims["latent_frames"]),
        latent_height=int(dims["latent_height"]),
        latent_width=int(dims["latent_width"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
    ).to(device)

    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        order = np.random.default_rng(seed).permutation(len(records))[:max_records]
        records = [records[int(i)] for i in order]
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    dataset_kwargs = {
        "route_bev_path": resolve(data_cfg["route_bev"]),
        "agent_tokens_path": resolve(data_cfg["agent_tokens"]),
        "visual_features_path": resolve(data_cfg["visual_features"]),
        "mode": "video",
        "require_targets": True,
    }
    train_dataset = InjectionDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = InjectionDataset(
        val_records, cache_dir, **dataset_kwargs
    )
    loader_kwargs = {
        "batch_size": max(int(cfg.get("batch_size", 64)), 1),
        "num_workers": int(cfg.get("num_workers", 2)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    log(
        f"video injection train={len(train_records)} val={len(val_records)} "
        f"trainable_params={sum(p.numel() for p in trainable)} "
        f"device={device}",
        log_file,
    )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg.get("lr", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = (
        args.epochs if args.epochs > 0 else int(cfg.get("epochs", 6))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    on_prob = float(cfg.get("memory_on_prob", 0.8))
    off_prob = float(cfg.get("memory_off_prob", 0.1))
    shuffle_prob = max(1.0 - on_prob - off_prob, 0.0)
    probabilities = np.asarray([on_prob, off_prob, shuffle_prob])
    probabilities = probabilities / max(probabilities.sum(), 1e-8)
    modes = ["on", "off", "shuffled"]
    eval_modes = list(cfg.get("eval_modes", modes))
    eval_steps = [int(s) for s in cfg.get("eval_steps", [1, 2, 3])]
    max_eval_steps = max(eval_steps)
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    log_every = max(int(cfg.get("log_every_batches", 40)), 1)

    def evaluate() -> dict:
        model.eval()
        output = {}
        per_sample_rmse = {}
        with torch.no_grad():
            for mode in eval_modes:
                stats = {
                    str(step): {"rmse": [], "mae": [], "cosine": []}
                    for step in range(1, max_eval_steps + 1)
                }
                sample_rmse = {
                    str(step): [] for step in range(1, max_eval_steps + 1)
                }
                for batch in val_loader:
                    moved = move(batch, device)
                    result = model(
                        route_bev=moved["route_bev"],
                        agent_features=moved["agent_features"],
                        agent_mask=moved["agent_mask"],
                        proprio=moved["proprio"],
                        context=moved["context"],
                        visual_features=moved["visual_features"],
                        static_latent=moved["memory_latent"],
                        logs=[str(v) for v in batch["log"]],
                        memory_mode=mode,
                        rollout_steps=max_eval_steps,
                        shuffle_seed=shuffle_seed,
                    )
                    target = moved["video_target"].float()
                    for index, latent in enumerate(result["latents"]):
                        step = index + 1
                        if step > max_eval_steps:
                            break
                        values = latent_stats(latent, target)
                        for key, value in values.items():
                            stats[str(step)][key].append(value)
                        sample_rmse[str(step)].append(
                            (latent.float() - target)
                            .pow(2)
                            .flatten(1)
                            .mean(dim=1)
                            .sqrt()
                            .cpu()
                            .numpy()
                        )
                per_sample_rmse[mode] = {
                    step: np.concatenate(values)
                    for step, values in sample_rmse.items()
                }
                output[mode] = {
                    step: {
                        key: round(float(np.mean(values)), 6)
                        for key, values in metric.items()
                    }
                    for step, metric in stats.items()
                    if int(step) in eval_steps
                }
        for mode in eval_modes:
            if mode == "on":
                continue
            for step in eval_steps:
                key = str(step)
                if key not in output.get(mode, {}):
                    continue
                if key in per_sample_rmse["on"] and key in per_sample_rmse[mode]:
                    delta = (
                        per_sample_rmse["on"][key]
                        - per_sample_rmse[mode][key]
                    )
                    output[mode][key]["paired_on_minus_mode"] = {
                        "delta": round(float(delta.mean()), 6),
                        "se": round(
                            float(delta.std(ddof=1) / np.sqrt(len(delta))),
                            6,
                        )
                        if len(delta) > 1
                        else 0.0,
                        "wins": int((delta < 0).sum()),
                        "losses": int((delta > 0).sum()),
                    }
        return output

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        running = 0.0
        batches = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader):
            moved = move(batch, device)
            mode = str(
                np.random.default_rng(seed + epoch * 100000 + batch_index)
                .choice(modes, p=probabilities)
            )
            optimizer.zero_grad(set_to_none=True)
            result = model(
                route_bev=moved["route_bev"],
                agent_features=moved["agent_features"],
                agent_mask=moved["agent_mask"],
                proprio=moved["proprio"],
                context=moved["context"],
                visual_features=moved["visual_features"],
                static_latent=moved["memory_latent"],
                logs=[str(v) for v in batch["log"]],
                memory_mode=mode,
                rollout_steps=int(cfg.get("rollout_steps", 3)),
                shuffle_seed=seed + epoch * 100000 + batch_index,
            )
            target = moved["video_target"].float()
            loss = torch.stack(
                [
                    F.smooth_l1_loss(
                        latent.float(), target, beta=0.05
                    )
                    for latent in result["latents"]
                ]
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                trainable, float(cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if batches % log_every == 0:
                log(
                    f"video epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running / batches:.5f} mode={mode} "
                    f"elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        val_metrics = evaluate()
        on_final = val_metrics.get("on", {}).get(
            str(max_eval_steps), {}
        ).get("rmse", float("inf"))
        record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "validation": val_metrics,
        }
        history.append(record)
        log(
            f"video epoch={epoch} train={record['train_loss']:.5f} "
            f"val={json.dumps(val_metrics)} seconds={time.time() - started:.1f}",
            log_file,
        )
        if on_final < best_metric:
            best_metric = on_final
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True)
    torch.save(
        {
            "state_dict": {
                key: value
                for key, value in model.state_dict().items()
                if not key.startswith("query_encoder.")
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
        "best_val_on_final_rmse": best_metric,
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
        f"video injection saved checkpoint={checkpoint_file} "
        f"best_val_rmse={best_metric:.6f}",
        log_file,
    )


if __name__ == "__main__":
    main()
