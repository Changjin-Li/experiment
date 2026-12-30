"""Evaluate trained action memory injection with official navtest PDMS."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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

from memwam.data.action_utils import denormalize_action_poses
from memwam.data.packed import load_meta
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.memory.prototype.storage import load_strategy_bank
from memwam.model.memory.prototype_retrieval import PrototypeLogIndex
from memwam.model.memory.strategy import BehaviorKeyEncoder
from memwam.model.memory.strategy_injection import (
    HSHFStrategyMemoryInjection,
)
from scripts.eval.eval_memwam_navtest import (
    load_rows,
    paired_metrics,
    summarize_metrics,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/inject_prototype_memory.yaml"
    )
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["action_injection"])
    nav_cfg = dict(cfg["navtest"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(nav_cfg["log_file"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    strategy_payload = torch.load(
        resolve(cfg["strategy_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    saved = dict(strategy_payload["config"])
    dims = dict(saved["model"])
    key_encoder = BehaviorKeyEncoder(
        d_model=int(saved["d_model"]),
        heads=4,
        dropout=0.05,
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
    )
    key_state = {
        key[len("key_encoder.") :]: value
        for key, value in strategy_payload["memory_state_dict"].items()
        if key.startswith("key_encoder.")
    }
    key_encoder.load_state_dict(key_state, strict=True)
    key_encoder.eval()
    for parameter in key_encoder.parameters():
        parameter.requires_grad_(False)
    bank = load_strategy_bank(resolve(cfg["strategy_bank"]))
    bank_keys = torch.from_numpy(bank["keys"])
    log_index = PrototypeLogIndex(
        bank["member_logs"],
        bank["member_proto"],
        bank_keys.shape[0],
    )
    model = HSHFStrategyMemoryInjection(
        key_encoder=key_encoder,
        bank_keys=bank_keys,
        strategy_probs=torch.from_numpy(bank["strategy_probs"]),
        strategy_trajectories=torch.from_numpy(
            bank["strategy_trajectories"]
        ),
        log_index=log_index,
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        visual_dim=int(config["model"].get("visual_dim", 7055)),
        retrieval_top_m=int(cfg.get("retrieval_top_m", 4)),
        num_slots=int(cfg.get("num_slots", 8)),
        slot_rounds=int(cfg.get("slot_rounds", 2)),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
    ).to(device)
    checkpoint = torch.load(
        resolve(output_cfg["checkpoint_file"]),
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval()

    cache_dir = resolve(nav_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    stride = max(int(nav_cfg.get("stride", 1)), 1)
    records = records[::stride]
    dataset = InjectionDataset(
        records,
        cache_dir,
        route_bev_path=resolve(nav_cfg["route_bev"]),
        agent_tokens_path=resolve(nav_cfg["agent_tokens"]),
        visual_features_path=resolve(nav_cfg["visual_features"]),
        mode="action",
        require_targets=False,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(cfg.get("batch_size", 128)),
        shuffle=False,
        num_workers=0,
    )
    out_root = resolve(nav_cfg["out_root"])
    os.makedirs(out_root, exist_ok=True)
    modes = list(cfg.get("eval_modes", ["on", "off", "shuffled"]))
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    subset_tokens = [str(r["token"]) for r in records]
    for mode in modes:
        pred_dir = os.path.join(out_root, mode, "pred_actions")
        os.makedirs(pred_dir, exist_ok=True)
        for name in os.listdir(pred_dir):
            if name.endswith(".npy"):
                os.remove(os.path.join(pred_dir, name))
        started = time.time()
        with torch.no_grad():
            for batch in loader:
                moved = {
                    key: value.to(device)
                    if torch.is_tensor(value)
                    else value
                    for key, value in batch.items()
                }
                result = model(
                    route_bev=moved["route_bev"],
                    agent_features=moved["agent_features"],
                    agent_mask=moved["agent_mask"],
                    proprio=moved["proprio"],
                    context=moved["context"],
                    visual_features=moved["visual_features"],
                    logs=[str(v) for v in batch["log"]],
                    memory_mode=mode,
                    shuffle_seed=shuffle_seed,
                )
                chosen = result["scores"].argmax(dim=1)
                index = torch.arange(len(chosen), device=device)
                trajectories = result["candidates"][index, chosen]
                for token, action in zip(
                    batch["token"], trajectories.detach().cpu().numpy()
                ):
                    physical = denormalize_action_poses(action).astype(
                        np.float32
                    )
                    np.save(
                        os.path.join(pred_dir, f"{token}.npy"), physical
                    )
        log(
            f"action navtest mode={mode} tokens={len(subset_tokens)} "
            f"seconds={time.time() - started:.0f}",
            log_file,
        )

    baseline_rows = load_rows(resolve(nav_cfg["baseline_rows"]))
    results = {}
    for mode in modes:
        eval_dir = os.path.join(out_root, mode)
        command = [
            sys.executable,
            resolve("scripts/eval/score_official_pdm.py"),
            "--eval-dir",
            eval_dir,
            "--out",
            eval_dir,
            "--workers",
            str(int(nav_cfg.get("workers", 24))),
            "--batch",
            "64",
        ]
        started = time.time()
        subprocess.run(command, check=True, cwd=REPO_ROOT)
        rows = load_rows(os.path.join(eval_dir, "rows.jsonl"))
        active_rows = [rows[t] for t in subset_tokens if t in rows]
        base_rows = [
            baseline_rows[t]
            for t in subset_tokens
            if t in rows and t in baseline_rows
        ]
        paired_new = [
            rows[t]
            for t in subset_tokens
            if t in rows and t in baseline_rows
        ]
        results[mode] = {
            "tokens": len(active_rows),
            "metrics": summarize_metrics(active_rows),
            "baseline": summarize_metrics(base_rows),
            "paired_vs_baseline": paired_metrics(
                paired_new, base_rows
            ),
        }
        log(
            f"action navtest scored mode={mode} "
            f"seconds={time.time() - started:.0f} "
            f"metrics={json.dumps(results[mode]['metrics'])}",
            log_file,
        )
    summary = {
        "stride": stride,
        "tokens": len(subset_tokens),
        "modes": results,
    }
    summary_file = resolve(nav_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"saved {summary_file}", log_file)


if __name__ == "__main__":
    main()
