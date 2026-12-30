"""Build the learned episodic memory bank from train-split scenes."""

from __future__ import annotations

import os
from typing import Callable

import numpy as np
import torch

from memwam.data.packed import (
    MemWAMPackedDataset,
    load_meta,
    move_batch,
    split_records_by_log,
)
from memwam.memory.episodic.storage import save_memory_bank
from memwam.model import MemWAM
from memwam.model.checkpoint import load_state_dict_compatible


def _resolve(value: str, repo_root: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(repo_root, value)


def encode_memory_bank(
    model: MemWAM,
    batches,
    *,
    device: torch.device,
    limit_batches: int = 0,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Encode scenes/future targets into normalized keys and value vectors."""
    model.eval()
    key_chunks = []
    value_chunks = []
    records: list[dict] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(batches):
            if limit_batches > 0 and batch_index >= limit_batches:
                break
            moved = move_batch(batch, device)
            scene = model.encode_scene(moved)
            keys = model.memory_key_encoder(scene["pooled"])
            values = model.memory_value_encoder(
                moved["video_target"], moved["action_target"]
            )
            key_chunks.append(keys.detach().float().cpu().numpy())
            value_chunks.append(values.detach().float().cpu().numpy())
            tokens = list(moved.get("token", []))
            logs = list(moved.get("log", []))
            while len(logs) < len(tokens):
                logs.append("")
            for index in range(keys.shape[0]):
                records.append(
                    {
                        "token": str(tokens[index]) if tokens else "",
                        "log": str(logs[index]) if logs else "",
                    }
                )
            if log_fn is not None:
                count = sum(chunk.shape[0] for chunk in key_chunks)
                log_fn(f"encoded batch={batch_index + 1} rows={count}")
    keys = (
        np.concatenate(key_chunks, axis=0)
        if key_chunks
        else np.zeros((0, int(model.d_model)), dtype=np.float32)
    )
    values = (
        np.concatenate(value_chunks, axis=0)
        if value_chunks
        else np.zeros((0, int(model.d_model)), dtype=np.float32)
    )
    return keys.astype(np.float32), values.astype(np.float32), records


def build_memory_bank(
    config: dict,
    *,
    repo_root: str,
    checkpoint: str = "",
    bank_file: str = "",
    max_entries: int = -1,
    limit_batches: int = -1,
    device: str = "",
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Build and save a train-only episodic memory bank from config."""
    build_cfg = dict(config.get("build", {}))
    data_cfg = dict(config.get("data", {}))
    bank_file = _resolve(
        bank_file or build_cfg.get("bank_file", ""), repo_root
    )
    checkpoint = _resolve(
        checkpoint or build_cfg.get("checkpoint", ""), repo_root
    )
    if checkpoint and os.path.isfile(checkpoint):
        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        model_config = payload["model_config"]
        model = MemWAM(**model_config)
        load_state_dict_compatible(model, payload["state_dict"])
        config = dict(config)
        config["model"] = model_config
        if log_fn is not None:
            log_fn(f"checkpoint={checkpoint}")
    else:
        model_config = dict(config.get("model", {}))
        model = MemWAM(**model_config)
        if log_fn is not None:
            log_fn("checkpoint missing; using initialized encoders")
    device_name = device or build_cfg.get("device", "cuda")
    resolved_device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    model.to(resolved_device).eval()
    cache_dir = _resolve(data_cfg.get("packed_cache", ""), repo_root)
    meta = load_meta(cache_dir)
    records = list(meta["records"])
    train_records, _ = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(build_cfg.get("seed", data_cfg.get("seed", 0))),
    )
    max_entries = int(
        max_entries
        if max_entries >= 0
        else build_cfg.get("max_entries", 512)
    )
    if max_entries > 0:
        train_records = train_records[:max_entries]
    dataset = MemWAMPackedDataset(
        train_records,
        cache_dir,
        route_bev_path=_resolve(data_cfg.get("route_bev", ""), repo_root),
        agent_tokens_path=_resolve(
            data_cfg.get("agent_tokens", ""), repo_root
        ),
        visual_features_path=_resolve(
            data_cfg.get("visual_features", ""), repo_root
        ),
        use_route_bev=bool(data_cfg.get("use_route_bev", True)),
        use_agents=bool(data_cfg.get("use_agents", True)),
        use_visual=bool(data_cfg.get("use_visual", True)),
    )
    batch_size = max(
        int(build_cfg.get("batch_size", 16)), 1
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    limit_batches = int(
        limit_batches
        if limit_batches >= 0
        else build_cfg.get("limit_batches", 0)
    )
    keys, values, bank_records = encode_memory_bank(
        model,
        loader,
        device=resolved_device,
        limit_batches=limit_batches,
        log_fn=log_fn,
    )
    stats = save_memory_bank(
        bank_file, keys, values, bank_records
    )
    return {
        "bank_file": bank_file,
        "checkpoint": checkpoint,
        "model_config": model_config,
        "stats": stats,
        "train_records": len(train_records),
        "selected_entries": int(keys.shape[0]),
        "memory_bank_config": {
            "max_entries": max_entries,
            "batch_size": batch_size,
            "limit_batches": limit_batches,
        },
    }
