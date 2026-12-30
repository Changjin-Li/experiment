"""Evaluate a trained MemWAM world/prior/planner checkpoint."""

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
    split_records_by_log,
)
from memwam.memory.episodic.storage import (
    build_bank_mask,
    load_memory_bank_tensors,
)
from memwam.model import MemWAM
from memwam.model.checkpoint import load_state_dict_compatible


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
        "--config", default="configs/memwam/train_world.yaml"
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--memory_bank", default="")
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    checkpoint = resolve(
        args.checkpoint
        or config.get("build", {}).get(
            "checkpoint", "outputs/memwam_model/checkpoints/world_best.pt"
        )
    )
    payload = torch.load(
        checkpoint, map_location="cpu", weights_only=False
    )
    model_config = payload["model_config"]
    model = MemWAM(**model_config)
    load_state_dict_compatible(model, payload["state_dict"])
    train_cfg = dict(config.get("training", {}))
    data_cfg = dict(config.get("data", {}))
    bank_cfg = dict(config.get("memory_bank", {}))
    device_name = args.device or train_cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    model.to(device).eval()
    bank_path = resolve(args.memory_bank or bank_cfg.get("path", ""))
    bank_keys = None
    bank_values = None
    bank_records = None
    if bank_path and os.path.isfile(bank_path):
        bank_keys, bank_values, bank_records = load_memory_bank_tensors(
            bank_path, device
        )
        if bank_keys.shape[0] > 0:
            model.set_memory_bank(bank_keys, bank_values)
        else:
            bank_keys = None
            bank_values = None
            bank_records = None
    cache_dir = resolve(data_cfg.get("packed_cache", ""))
    meta = load_meta(cache_dir)
    records = list(meta["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        rng = np.random.default_rng(int(train_cfg.get("seed", 0)))
        order = rng.permutation(len(records))[:max_records]
        records = [records[int(index)] for index in order]
    _, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(train_cfg.get("seed", data_cfg.get("seed", 0))),
    )
    if not val_records:
        val_records = records[:1]
    dataset = MemWAMPackedDataset(
        val_records,
        cache_dir,
        route_bev_path=resolve(data_cfg.get("route_bev", "")),
        agent_tokens_path=resolve(data_cfg.get("agent_tokens", "")),
        visual_features_path=resolve(data_cfg.get("visual_features", "")),
        use_route_bev=bool(data_cfg.get("use_route_bev", True)),
        use_agents=bool(data_cfg.get("use_agents", True)),
        use_visual=bool(data_cfg.get("use_visual", True)),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=max(int(train_cfg.get("batch_size", 4)), 1),
        shuffle=False,
        num_workers=0,
    )
    limit = int(train_cfg.get("limit_val_batches", 0))
    trace_path = resolve(
        train_cfg.get(
            "validation_trace_file",
            "outputs/memwam_model/eval/validation_trace.jsonl",
        )
    )
    log_file = resolve(
        train_cfg.get(
            "eval_log_file", "outputs/memwam_model/logs/eval_world.log"
        )
    )
    os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)
    rows = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if limit > 0 and batch_index >= limit:
                break
            moved = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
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
            scene = model.encode_scene(moved)
            memory = model.encode_memory(
                scene,
                moved["memory_latent"],
                bank_keys=bank_keys,
                bank_values=bank_values,
                bank_mask=bank_mask,
                memory_reliability=moved.get("memory_reliability"),
                memory_variance=moved.get("memory_variance"),
                memory_band_precision=moved.get("memory_band_precision"),
            )
            prior = model.predict_prior(memory)
            target = moved["action_target"]
            prior_ade = torch.linalg.norm(
                prior["action_mu"][..., :2] - target[..., :2], dim=-1
            ).mean()
            planner = model.predict_planner(
                scene, memory, video_tokens=memory["static_tokens"]
            )
            trajectories = planner["trajectories"]
            best_index = torch.argmin(
                (trajectories - target[:, None]).abs().mean(dim=(2, 3)),
                dim=1,
            )
            best_trajectory = trajectories[
                torch.arange(len(best_index), device=device), best_index
            ]
            planner_ade = torch.linalg.norm(
                best_trajectory[..., :2] - target[..., :2], dim=-1
            ).mean()
            sampled = model.sample_latents(
                memory,
                prior,
                handoff_time=float(train_cfg.get("handoff_time", 0.5)),
                steps=int(train_cfg.get("sample_steps", 4)),
                deterministic=True,
            )
            sample_ade = torch.linalg.norm(
                sampled["action_trajectory"][..., :2] - target[..., :2],
                dim=-1,
            ).mean()
            video_rmse = (
                (sampled["video_latent"] - moved["video_target"])
                .pow(2)
                .mean()
                .sqrt()
            )
            tokens = moved.get("token", [])
            rows.extend(
                {
                    "token": str(tokens[index]),
                    "prior_action_ade": float(prior_ade),
                    "planner_ade": float(planner_ade),
                    "sample_action_ade": float(sample_ade),
                    "video_latent_rmse": float(video_rmse),
                    "has_episodic_memory": bool(
                        memory["episodic_weights"] is not None
                    ),
                }
                for index in range(len(tokens))
            )
    if rows:
        summary = {
            key: float(np.mean([row[key] for row in rows]))
            for key in (
                "prior_action_ade",
                "planner_ade",
                "sample_action_ade",
                "video_latent_rmse",
            )
        }
        summary["cases"] = len(rows)
        summary["checkpoint"] = checkpoint
        summary["memory_bank"] = bank_path if bank_keys is not None else ""
    else:
        summary = {"cases": 0, "checkpoint": checkpoint}
    with open(trace_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary_path = resolve(
        train_cfg.get(
            "eval_summary_file",
            "outputs/memwam_model/summaries/eval_world.json",
        )
    )
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"eval={summary}", log_file)


if __name__ == "__main__":
    main()
