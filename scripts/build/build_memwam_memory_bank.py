"""Build a train-only episodic memory bank for MemWAM."""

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

from memwam.arch.data import (
    MemWAMPackedDataset,
    load_meta,
    split_records_by_log,
)
from memwam.arch.model import MemWAM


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/world_smoke.yaml"
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--bank_file", default="")
    parser.add_argument("--max_entries", type=int, default=-1)
    parser.add_argument("--limit_batches", type=int, default=-1)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    build_cfg = dict(config.get("build", {}))
    data_cfg = dict(config.get("data", {}))
    bank_file = resolve(args.bank_file or build_cfg.get("bank_file", ""))
    summary_file = resolve(build_cfg.get("summary_file", ""))
    log_file = resolve(build_cfg.get("log_file", ""))
    checkpoint = resolve(
        args.checkpoint or build_cfg.get("checkpoint", "")
    )
    if checkpoint and os.path.isfile(checkpoint):
        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        model_config = payload["model_config"]
        model = MemWAM(**model_config)
        model.load_state_dict(payload["state_dict"], strict=False)
        config["model"] = model_config
    else:
        model = MemWAM(**config.get("model", {}))
    device_name = args.device or build_cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    model.to(device).eval()
    cache_dir = resolve(data_cfg.get("packed_cache", ""))
    meta = load_meta(cache_dir)
    records = list(meta["records"])
    train_records, _ = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(build_cfg.get("seed", data_cfg.get("seed", 0))),
    )
    max_entries = int(
        args.max_entries
        if args.max_entries >= 0
        else build_cfg.get("max_entries", 512)
    )
    if max_entries > 0:
        train_records = train_records[:max_entries]
    dataset = MemWAMPackedDataset(
        train_records,
        cache_dir,
        route_bev_path=resolve(data_cfg.get("route_bev", "")),
        agent_tokens_path=resolve(data_cfg.get("agent_tokens", "")),
        visual_features_path=resolve(data_cfg.get("visual_features", "")),
        use_route_bev=bool(data_cfg.get("use_route_bev", True)),
        use_agents=bool(data_cfg.get("use_agents", True)),
        use_visual=bool(data_cfg.get("use_visual", True)),
    )
    batch_size = max(int(build_cfg.get("batch_size", 16)), 1)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    limit_batches = int(
        args.limit_batches
        if args.limit_batches >= 0
        else build_cfg.get("limit_batches", 0)
    )
    model_config = config.get("model", model.config_dict())
    all_keys = []
    all_values = []
    all_rows = []
    log(f"device={device} config={config_path}", log_file)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if limit_batches > 0 and batch_index >= limit_batches:
                break
            moved = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            scene = model.encode_scene(moved)
            keys = model.memory_key_encoder(scene["pooled"])
            values = model.memory_value_encoder(
                moved["video_target"], moved["action_target"]
            )
            all_keys.append(keys.cpu().numpy())
            all_values.append(values.cpu().numpy())
            logs = moved.get("log", [])
            tokens = moved.get("token", [])
            for index in range(keys.shape[0]):
                all_rows.append(
                    {
                        "token": str(tokens[index]),
                        "log": str(logs[index]),
                    }
                )
            log(
                f"encoded batch={batch_index + 1} rows={sum(len(k) for k in all_keys)}",
                log_file,
            )
    keys = np.concatenate(all_keys, axis=0) if all_keys else np.zeros((0, int(model.d_model)))
    values = (
        np.concatenate(all_values, axis=0)
        if all_values
        else np.zeros((0, int(model.d_model)))
    )
    os.makedirs(os.path.dirname(os.path.abspath(bank_file)), exist_ok=True)
    np.savez(
        bank_file,
        keys=keys.astype(np.float32),
        values=values.astype(np.float32),
        records=np.array(all_rows, dtype=object),
    )
    summary = {
        "config": config_path,
        "checkpoint": checkpoint,
        "bank_file": bank_file,
        "entries": int(keys.shape[0]),
        "key_dim": int(keys.shape[1]) if keys.ndim == 2 else 0,
        "max_entries": max_entries,
        "model_config": model_config,
    }
    if summary_file:
        os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log(f"bank entries={keys.shape[0]} saved={bank_file}", log_file)


if __name__ == "__main__":
    main()
