"""Build the non-parametric episodic memory bank and future register targets."""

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
from memwam.model.memory.episodic_memory import (
    EpisodeEncoder,
    FutureRegisterEncoder,
)
from scripts.train.train_episodic_encoders import (
    build_future_encoder,
    build_scene_encoder,
    log,
    resolve,
    scene_inputs,
)


def dataset_kwargs(data_cfg: dict) -> dict:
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
        "video_first_frame_only": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/world_action_memory.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    bank_cfg = dict(config["bank"])
    build_cfg = dict(bank_cfg.get("build", {}))
    log_file = resolve(
        build_cfg.get(
            "log_file",
            "outputs/memwam_model/logs/build_episodic_memory_bank.log",
        )
    )
    if os.path.isfile(log_file):
        os.remove(log_file)
    device_name = args.device or "cuda"
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    scene_payload = torch.load(
        resolve(config["encoders"]["scene_checkpoint"]),
        map_location=device,
        weights_only=False,
    )
    future_payload = torch.load(
        resolve(config["encoders"]["future_checkpoint"]),
        map_location=device,
        weights_only=False,
    )
    scene_encoder = build_scene_encoder(
        {"model": scene_payload["model_config"]},
        dict(scene_payload["config"]),
    ).to(device)
    scene_encoder.load_state_dict(scene_payload["state_dict"], strict=True)
    scene_encoder.eval()
    future_encoder = build_future_encoder(
        {"model": future_payload["model_config"]},
        dict(future_payload["config"]),
    ).to(device)
    future_encoder.load_state_dict(
        future_payload["state_dict"], strict=True
    )
    future_encoder.eval()
    for module in (scene_encoder, future_encoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    if args.limit > 0:
        records = records[: args.limit]
    train_records, _ = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    train_keys = {
        (int(record["packed_index"]), str(record.get("token", "")))
        for record in train_records
    }
    train_tokens = {token for _, token in train_keys}
    order = sorted(
        range(len(records)),
        key=lambda index: int(records[index]["packed_index"]),
    )
    dataset = MemWAMPackedDataset(
        records, cache_dir, **dataset_kwargs(data_cfg)
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, order),
        batch_size=max(int(build_cfg.get("batch_size", 64)), 1),
        shuffle=False,
        num_workers=int(build_cfg.get("num_workers", 2)),
    )
    register_tokens = int(future_payload["config"].get("register_tokens", 16))
    static_tokens = int(future_payload["config"].get("static_tokens", 8))
    d_model = int(future_payload["config"].get("d_model", 128))
    key_dim = int(scene_payload["config"].get("key_dim", 128))
    max_packed = max(int(record["packed_index"]) for record in records)
    target_registers = np.zeros(
        (max_packed + 1, register_tokens, d_model), dtype=np.float16
    )
    bank = {
        "tokens": [],
        "logs": [],
        "keys": [],
        "registers": [],
        "static_tokens": [],
        "agents": [],
        "future_mask": [],
        "actions": [],
    }
    started = time.time()
    processed = 0
    with torch.no_grad():
        for batch in loader:
            moved = move_batch(batch, device)
            packed_rows = batch["packed_index"].numpy()
            future_out = future_encoder(
                first_latent=moved["video_target"][:, :, :1].float(),
                future_latent=moved["video_target"][:, :, 1:].float(),
                future_agents=moved["future_agents"].float(),
                future_mask=moved["future_mask"].bool(),
            )
            registers = future_out["registers"].float()
            static_tokens_np = (
                future_out["static_tokens"].float().cpu().numpy().astype(np.float16)
            )
            target_registers[packed_rows] = (
                registers.cpu().numpy().astype(np.float16)
            )
            scene_out = scene_encoder(**scene_inputs(moved))
            keys = scene_out["keys"].float().cpu().numpy()
            agent_np = moved["future_agents"].float().cpu().numpy()
            mask_np = moved["future_mask"].bool().cpu().numpy()
            action_np = moved["action_target"].float().cpu().numpy()
            reg_np = registers.cpu().numpy().astype(np.float16)
            tokens = [str(token) for token in batch["token"]]
            logs = [str(name) for name in batch["log"]]
            for index, token in enumerate(tokens):
                if token not in train_tokens:
                    continue
                bank["tokens"].append(token)
                bank["logs"].append(logs[index])
                bank["keys"].append(keys[index])
                bank["registers"].append(reg_np[index])
                bank["static_tokens"].append(static_tokens_np[index])
                bank["agents"].append(agent_np[index].astype(np.float16))
                bank["future_mask"].append(mask_np[index])
                bank["actions"].append(action_np[index])
            processed += len(tokens)
            elapsed = time.time() - started
            if processed % 2048 < len(tokens) or processed == len(records):
                log(
                    f"bank processed={processed}/{len(records)} "
                    f"items={len(bank['tokens'])} elapsed={elapsed:.0f}s",
                    log_file,
                )
    bank_path = resolve(bank_cfg["path"])
    os.makedirs(
        os.path.dirname(os.path.abspath(bank_path)), exist_ok=True
    )
    np.savez(
        bank_path,
        tokens=np.asarray(bank["tokens"], dtype=object),
        logs=np.asarray(bank["logs"], dtype=object),
        keys=np.stack(bank["keys"]).astype(np.float32),
        registers=np.stack(bank["registers"]).astype(np.float16),
        static_tokens=np.stack(bank["static_tokens"]).astype(np.float16),
        agents=np.stack(bank["agents"]).astype(np.float16),
        future_mask=np.stack(bank["future_mask"]).astype(np.bool_),
        actions=np.stack(bank["actions"]).astype(np.float32),
    )
    target_path = resolve(bank_cfg["target_registers"])
    os.makedirs(
        os.path.dirname(os.path.abspath(target_path)), exist_ok=True
    )
    np.save(target_path, target_registers)
    summary = {
        "bank_path": bank_path,
        "target_registers": target_path,
        "items": len(bank["tokens"]),
        "records": processed,
        "register_shape": [
            int(register_tokens),
            int(d_model),
        ],
        "static_shape": [
            int(static_tokens),
            int(d_model),
        ],
        "key_dim": int(key_dim),
        "seconds": round(time.time() - started, 1),
    }
    summary_file = resolve(
        build_cfg.get(
            "summary_file",
            "outputs/memwam_model/summaries/build_episodic_memory_bank.json",
        )
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"done {json.dumps(summary)}", log_file)


if __name__ == "__main__":
    main()
