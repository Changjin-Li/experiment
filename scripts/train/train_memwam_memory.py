"""Train MemWAM scene/key/value encoders for episodic memory construction."""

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
from memwam.model import MemWAM
from memwam.model.objectives import memory_alignment_loss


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


def pairwise_exclusion_mask(batch: dict, device: torch.device) -> torch.Tensor:
    tokens = list(batch.get("token", []))
    logs = list(batch.get("log", []))
    if len(logs) < len(tokens):
        logs = logs + [""] * (len(tokens) - len(logs))
    keys = [
        log_value if log_value else token
        for token, log_value in zip(tokens, logs)
    ]
    mask = torch.tensor(
        [
            [left != right for right in keys]
            for left in keys
        ],
        device=device,
        dtype=torch.bool,
    )
    mask.fill_diagonal_(True)
    return mask


def memory_losses(
    model: MemWAM, batch: dict, config: dict
) -> tuple[torch.Tensor, dict[str, float]]:
    scene = model.encode_scene(batch)
    keys = model.memory_key_encoder(scene["pooled"])
    values = model.memory_value_encoder(
        batch["video_target"], batch["action_target"]
    )
    mask = pairwise_exclusion_mask(batch, keys.device)
    loss = memory_alignment_loss(
        keys,
        values,
        temperature=float(
            config["training"].get("alignment_temperature", 0.1)
        ),
        mask=mask,
    )
    similarity = torch.matmul(
        torch.nn.functional.normalize(keys, dim=-1),
        torch.nn.functional.normalize(values, dim=-1).T,
    )
    accuracy = (
        similarity.argmax(dim=1)
        == torch.arange(len(keys), device=keys.device)
    ).float().mean()
    return loss, {
        "loss": float(loss.detach()),
        "alignment_accuracy": float(accuracy.detach()),
    }


def evaluate(
    model: MemWAM,
    loader,
    config: dict,
    device: torch.device,
    limit_batches: int,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if limit_batches > 0 and batch_index >= limit_batches:
                break
            moved = move_batch(batch, device)
            _, metrics = memory_losses(model, moved, config)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
            count += 1
    return {
        key: value / max(count, 1) for key, value in totals.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/train_memory.yaml"
    )
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    train_cfg = dict(config.get("training", {}))
    data_cfg = dict(config.get("data", {}))
    output_dir = resolve(
        train_cfg.get("output_dir", "outputs/memwam_model/checkpoints")
    )
    os.makedirs(output_dir, exist_ok=True)
    log_file = resolve(train_cfg.get("log_file", ""))
    summary_file = resolve(train_cfg.get("summary_file", ""))
    checkpoint_file = resolve(
        train_cfg.get(
            "checkpoint_file",
            os.path.join(output_dir, "memory_encoder_last.pt"),
        )
    )
    best_checkpoint = resolve(
        train_cfg.get(
            "best_checkpoint_file",
            os.path.join(output_dir, "memory_encoder_best.pt"),
        )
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
    model = MemWAM(**config.get("model", {}))
    model.to(device)
    model.set_trainable("memory")
    cache_dir = resolve(data_cfg.get("packed_cache", ""))
    meta = load_meta(cache_dir)
    records = list(meta["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        order = np.random.default_rng(seed).permutation(len(records))[:max_records]
        records = [records[int(index)] for index in order]
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        seed,
    )
    if not val_records:
        val_records = train_records[:1]
    dataset_kwargs = {
        "route_bev_path": resolve(data_cfg.get("route_bev", "")),
        "agent_tokens_path": resolve(data_cfg.get("agent_tokens", "")),
        "visual_features_path": resolve(data_cfg.get("visual_features", "")),
        "use_route_bev": bool(data_cfg.get("use_route_bev", True)),
        "use_agents": bool(data_cfg.get("use_agents", True)),
        "use_visual": bool(data_cfg.get("use_visual", True)),
    }
    train_dataset = MemWAMPackedDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = MemWAMPackedDataset(
        val_records, cache_dir, **dataset_kwargs
    )
    loader_kwargs = {
        "batch_size": max(int(train_cfg.get("batch_size", 128)), 1),
        "num_workers": int(train_cfg.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    parameters = [
        p for p in model.trainable_parameters("memory") if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(train_cfg.get("lr", 5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(train_cfg.get("epochs", 15)), 1)
    )
    log(
        f"device={device} train={len(train_records)} val={len(val_records)} "
        f"params={sum(p.numel() for p in parameters)} "
        f"batches={len(train_loader)}",
        log_file,
    )
    history = []
    best_metric = float("inf")
    epochs = int(train_cfg.get("epochs", 15))
    for epoch in range(epochs):
        model.train()
        model.set_trainable("memory")
        started = time.time()
        running: dict[str, float] = {}
        batches = 0
        limit_train = int(train_cfg.get("limit_train_batches", 0))
        for batch_index, batch in enumerate(train_loader):
            if limit_train > 0 and batch_index >= limit_train:
                break
            moved = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = memory_losses(model, moved, config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, float(train_cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + float(value)
            batches += 1
            if batches % 20 == 0:
                elapsed = time.time() - started
                log(
                    f"epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running.get('loss', 0.0) / batches:.5f} "
                    f"acc={running.get('alignment_accuracy', 0.0) / batches:.4f} "
                    f"elapsed={elapsed:.1f}s",
                    log_file,
                )
        scheduler.step()
        train_metrics = {
            key: value / max(batches, 1)
            for key, value in running.items()
        }
        record = {"epoch": epoch, "train": train_metrics}
        if (epoch + 1) % max(int(train_cfg.get("eval_every", 1)), 1) == 0:
            val_metrics = evaluate(
                model,
                val_loader,
                config,
                device,
                int(train_cfg.get("limit_val_batches", 0)),
            )
            record["validation"] = val_metrics
            metric = float(val_metrics.get("loss", float("inf")))
            if metric < best_metric:
                best_metric = metric
                model.save(
                    best_checkpoint,
                    extra={"epoch": epoch, "metrics": val_metrics},
                )
        history.append(record)
        log(
            f"epoch={epoch} train_loss={train_metrics.get('loss', 0):.5f} "
            f"train_acc={train_metrics.get('alignment_accuracy', 0):.4f} "
            f"val_loss={record.get('validation', {}).get('loss', -1):.5f} "
            f"val_acc={record.get('validation', {}).get('alignment_accuracy', -1):.4f} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        model.save(
            checkpoint_file,
            extra={"epoch": epoch, "history": history},
        )
    summary = {
        "config_path": config_path,
        "device": str(device),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "best_checkpoint": best_checkpoint,
        "checkpoint": checkpoint_file,
        "history": history,
    }
    if summary_file:
        os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log(f"done best={best_checkpoint}", log_file)


if __name__ == "__main__":
    main()
