"""Train the learned world/PDM critic on cached official PDM labels."""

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
)
from memwam.model import MemWAM
from memwam.model.checkpoint import load_state_dict_compatible
from memwam.model.objectives import critic_loss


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


def load_pdm_labels(path: str) -> dict[str, object]:
    payload = np.load(path, allow_pickle=True)
    tokens = [str(token) for token in payload["tokens"].tolist()]
    slot_labels = [int(value) for value in payload["slot_labels"].tolist()]
    base_column = slot_labels.index(-1)
    columns = {
        key: np.asarray(payload[key][:, base_column], dtype=np.float32)
        for key in ("pdms", "nc", "dac", "ttc")
    }
    valid = np.ones(len(tokens), dtype=bool)
    for key in ("pdms", "nc", "dac", "ttc"):
        valid &= np.isfinite(columns[key])
    index = {
        tokens[row]: row for row in range(len(tokens)) if valid[row]
    }
    return {
        "index": index,
        **columns,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/train_critic.yaml"
    )
    parser.add_argument("--world_checkpoint", default="")
    parser.add_argument("--memory_bank", default="")
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    train_cfg = dict(config.get("training", {}))
    data_cfg = dict(config.get("data", {}))
    bank_cfg = dict(config.get("memory_bank", {}))
    world_checkpoint = resolve(
        args.world_checkpoint or train_cfg.get("world_checkpoint", "")
    )
    payload = torch.load(
        world_checkpoint, map_location="cpu", weights_only=False
    )
    model = MemWAM(**payload["model_config"])
    load_state_dict_compatible(model, payload["state_dict"])
    model.set_trainable("critic")
    device_name = args.device or train_cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    model.to(device)
    log_file = resolve(train_cfg.get("log_file", ""))
    bank_path = resolve(args.memory_bank or bank_cfg.get("path", ""))
    keys = None
    values = None
    bank_records = None
    if bank_path and os.path.isfile(bank_path):
        keys, values, bank_records = load_memory_bank_tensors(
            bank_path, device
        )
        if keys.shape[0] == 0:
            keys = None
            values = None
            bank_records = None
    if keys is not None:
        model.set_memory_bank(keys, values)
    pdm = load_pdm_labels(resolve(data_cfg.get("pdm_labels", "")))
    cache_dir = resolve(data_cfg.get("packed_cache", ""))
    meta = load_meta(cache_dir)
    records = [
        record
        for record in meta["records"]
        if str(record.get("token", "")) in pdm["index"]
    ]
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        rng = np.random.default_rng(int(train_cfg.get("seed", 0)))
        order = rng.permutation(len(records))[:max_records]
        records = [records[int(index)] for index in order]
    if not records:
        raise ValueError("no records have cached official PDM labels")
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.25)),
        int(train_cfg.get("seed", 0)),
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
        "batch_size": max(int(train_cfg.get("batch_size", 4)), 1),
        "num_workers": int(train_cfg.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.critic.parameters() if p.requires_grad],
        lr=float(train_cfg.get("lr", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    action_key = str(data_cfg.get("action_key", "action_prior"))
    output_dir = resolve(
        train_cfg.get("output_dir", "outputs/memwam_model/checkpoints")
    )
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_file = resolve(
        train_cfg.get(
            "checkpoint_file",
            os.path.join(output_dir, "checkpoint_last.pt"),
        )
    )
    best_checkpoint = resolve(
        train_cfg.get(
            "best_checkpoint_file",
            os.path.join(output_dir, "checkpoint_best.pt"),
        )
    )
    log(
        f"device={device} train={len(train_records)} val={len(val_records)} "
        f"bank={0 if keys is None else keys.shape[0]}",
        log_file,
    )

    def batch_targets(tokens):
        rows = [pdm["index"][str(token)] for token in tokens]
        target_pdms = torch.tensor(
            [pdm["pdms"][row] for row in rows],
            device=device,
            dtype=torch.float32,
        )
        unsafe = torch.tensor(
            [
                [
                    1.0 - pdm["nc"][row],
                    1.0 - pdm["dac"][row],
                    1.0 - pdm["ttc"][row],
                ]
                for row in rows
            ],
            device=device,
            dtype=torch.float32,
        )
        return target_pdms, unsafe

    def run_epoch(loader, optimizer_obj=None, limit=0):
        total_metrics: dict[str, float] = {}
        batches = 0
        training = optimizer_obj is not None
        started = time.time()
        model.train() if training else model.eval()
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch_index, batch in enumerate(loader):
                if limit > 0 and batch_index >= limit:
                    break
                moved = move_batch(batch, device)
                scene = model.encode_scene(moved)
                bank_mask = (
                    build_bank_mask(
                        bank_records,
                        list(moved.get("token", [])),
                        list(moved.get("log", [])),
                        device,
                    )
                    if keys is not None
                    else None
                )
                memory = model.encode_memory(
                    scene,
                    moved["memory_latent"],
                    bank_keys=keys,
                    bank_values=values,
                    bank_mask=bank_mask,
                    memory_reliability=moved.get("memory_reliability"),
                    memory_variance=moved.get("memory_variance"),
                    memory_band_precision=moved.get(
                        "memory_band_precision"
                    ),
                )
                action = moved[action_key]
                outputs = model.predict_critic(scene, memory, action)
                target_pdms, target_unsafe = batch_targets(
                    moved.get("token", [])
                )
                loss, metrics = critic_loss(
                    outputs, target_pdms, target_unsafe
                )
                if training:
                    optimizer_obj.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.critic.parameters(),
                        float(train_cfg.get("grad_clip", 1.0)),
                    )
                    optimizer_obj.step()
                for key, value in metrics.items():
                    total_metrics[key] = (
                        total_metrics.get(key, 0.0) + float(value)
                    )
                batches += 1
                if training and batches % 20 == 0:
                    log(
                        f"batch={batches}/{len(loader)} "
                        f"loss={total_metrics.get('critic_loss', 0.0) / batches:.5f} "
                        f"elapsed={time.time() - started:.1f}s",
                        log_file,
                    )
        return {
            key: value / max(batches, 1)
            for key, value in total_metrics.items()
        }

    history = []
    best_metric = float("inf")
    for epoch in range(int(train_cfg.get("epochs", 1))):
        train_metrics = run_epoch(
            train_loader,
            optimizer,
            int(train_cfg.get("limit_train_batches", 0)),
        )
        record = {"epoch": epoch, "train": train_metrics}
        if (epoch + 1) % max(int(train_cfg.get("eval_every", 1)), 1) == 0:
            val_metrics = run_epoch(
                val_loader,
                None,
                int(train_cfg.get("limit_val_batches", 0)),
            )
            record["validation"] = val_metrics
            if float(val_metrics.get("critic_loss", 1e9)) < best_metric:
                best_metric = float(val_metrics["critic_loss"])
                model.save(
                    best_checkpoint,
                    extra={"epoch": epoch, "metrics": val_metrics},
                )
        history.append(record)
        log(
            f"epoch={epoch} train={train_metrics.get('critic_loss', 0):.5f} "
            f"val={record.get('validation', {}).get('critic_loss', -1):.5f}",
            log_file,
        )
    model.save(checkpoint_file, extra={"history": history})
    summary = {
        "config_path": config_path,
        "world_checkpoint": world_checkpoint,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "history": history,
        "checkpoint": checkpoint_file,
        "best_checkpoint": best_checkpoint,
    }
    summary_file = resolve(train_cfg.get("summary_file", ""))
    if summary_file:
        os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log(f"done checkpoint={checkpoint_file}", log_file)


if __name__ == "__main__":
    main()
