"""Evaluate PDM-distilled residual memory policy on official navtest."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.data.action_utils import (
    denormalize_action_poses,
    normalize_action_poses,
)
from memwam.data.packed import load_meta, move_batch
from memwam.eval.mode_scoring import score_mode_predictions
from memwam.eval.navtest_report import (
    load_rows,
    paired_metrics,
    summarize_metrics,
)
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.model.memory.action_prior_injection import (
    build_action_prior_reader,
)
from memwam.model.memory.action_residual_refiner import (
    ActionResidualRefiner,
)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def reset_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    for name in os.listdir(path):
        target = os.path.join(path, name)
        if os.path.isfile(target):
            os.remove(target)


def load_base_action(path: str) -> np.ndarray:
    poses = np.load(path).astype(np.float32)
    return normalize_action_poses(poses.reshape(-1, 3)).reshape(
        poses.shape
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/pdm_residual_policy.yaml"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument(
        "--modes", default="on:0.25"
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--checkpoints", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--summary_out", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["pdm_residual_policy"])
    data_cfg = dict(config["data"])
    with open(resolve(cfg["refiner_config"]), "r", encoding="utf-8") as handle:
        refiner_config = yaml.safe_load(handle)
    refiner_cfg = dict(refiner_config["action_residual_refiner"])
    nav_cfg = dict(refiner_cfg["navtest"])
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    mode_specs = []
    for item in args.modes.split(","):
        item = item.strip()
        if not item:
            continue
        memory_mode, alpha = item.split(":")
        mode_specs.append((item, memory_mode, float(alpha)))

    reader_payload = torch.load(
        resolve(refiner_cfg["output"]["checkpoint_file"]),
        map_location="cpu",
        weights_only=False,
    )
    reader, _ = build_action_prior_reader(
        resolve(refiner_cfg["memory_checkpoint"]),
        resolve(refiner_cfg["memory_bank"]),
        retrieval_top_m=int(refiner_cfg.get("retrieval_top_m", 8)),
        refinement_blocks=int(refiner_cfg.get("refinement_blocks", 2)),
        heads=int(refiner_cfg.get("heads", 4)),
        dropout=float(refiner_cfg.get("dropout", 0.05)),
        ap_config=dict(refiner_config.get("action_prior", {})),
        device=device,
    )
    reader.load_state_dict(
        reader_payload["memory_state_dict"], strict=True
    )
    policy_paths = (
        [
            value.strip()
            for value in args.checkpoints.split(",")
            if value.strip()
        ]
        if args.checkpoints
        else [args.checkpoint or cfg["output"]["checkpoint_file"]]
    )
    policies = []
    dims = None
    for path in policy_paths:
        policy_payload = torch.load(
            resolve(path), map_location="cpu", weights_only=False
        )
        dims = policy_payload["model_config"]
        policy = ActionResidualRefiner(
            d_model=int(cfg.get("d_model", 128)),
            heads=int(cfg.get("heads", 4)),
            dropout=float(cfg.get("dropout", 0.1)),
            action_horizon=int(dims["action_horizon"]),
            action_dim=int(dims["action_dim"]),
            blocks=int(cfg.get("policy_blocks", 2)),
            memory_dim=int(cfg.get("memory_dim", 0)),
        ).to(device)
        policy.load_state_dict(policy_payload["state_dict"], strict=True)
        policy.eval()
        policies.append(policy)
    reader.eval()

    cache_dir = resolve(nav_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    stride = max(int(args.stride), 1)
    records = records[::stride]
    subset_tokens = [str(record["token"]) for record in records]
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
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    base_dir = resolve(nav_cfg["baseline_actions"])
    out_root = args.out or "/tmp/pdm_residual_policy"
    mode_names = [item[0] for item in mode_specs]
    pred_dirs = {}
    for name in mode_names:
        pred_dir = os.path.join(out_root, name, "pred_actions")
        reset_dir(pred_dir)
        pred_dirs[name] = pred_dir
    base_pool = ThreadPoolExecutor(max_workers=16)
    started = time.time()
    with torch.no_grad():
        for batch in loader:
            tokens = [str(token) for token in batch["token"]]
            moved = move_batch(batch, device)
            base_np = np.stack(
                list(
                    base_pool.map(
                        load_base_action,
                        [
                            os.path.join(base_dir, f"{token}.npy")
                            for token in tokens
                        ],
                    )
                ),
                axis=0,
            )
            base = torch.from_numpy(base_np).to(device=device)
            cache = {}
            for name, memory_mode, alpha in mode_specs:
                if memory_mode not in cache:
                    memory_out = reader(
                        route_bev=moved["route_bev"],
                        agent_features=moved["agent_features"],
                        agent_mask=moved["agent_mask"],
                        proprio=moved["proprio"],
                        context=moved["context"],
                        visual_features=moved["visual_features"],
                        logs=[str(v) for v in batch["log"]],
                        memory_mode=memory_mode,
                        shuffle_seed=int(
                            nav_cfg.get("shuffle_seed", 1234)
                        ),
                    )
                    residual = sum(
                        policy(
                            base,
                            memory_out["memory_tokens"],
                            memory_out["memory_token_mask"],
                        )
                        for policy in policies
                    ) / float(len(policies))
                    cache[memory_mode] = residual
                actions = base + alpha * cache[memory_mode]
                actions_np = actions.detach().cpu().numpy()
                for token, action in zip(tokens, actions_np):
                    physical = denormalize_action_poses(action).astype(
                        np.float32
                    )
                    np.save(
                        os.path.join(pred_dirs[name], f"{token}.npy"),
                        physical,
                    )
    base_pool.shutdown(wait=True)
    os.makedirs(out_root, exist_ok=True)
    with open(
        os.path.join(out_root, "active_tokens.yaml"), "w", encoding="utf-8"
    ) as handle:
        yaml.safe_dump({"tokens": subset_tokens}, handle)
    baseline_rows_path = resolve(nav_cfg["baseline_rows"])
    baseline_rows = load_rows(baseline_rows_path)
    score_mode_predictions(
        out_root=out_root,
        modes=mode_names,
        active_tokens=subset_tokens,
        baseline_rows_path=baseline_rows_path,
        workers=int(nav_cfg.get("workers", 24)),
        batch=int(nav_cfg.get("score_batch", 32)),
        log=print,
    )
    mode_metrics = {}
    for name in mode_names:
        rows = load_rows(
            os.path.join(out_root, name, "rows.jsonl")
        )
        active_rows = [
            rows[token] for token in subset_tokens if token in rows
        ]
        active_base = [
            baseline_rows[token]
            for token in subset_tokens
            if token in rows and token in baseline_rows
        ]
        official = {}
        pdm_path = os.path.join(out_root, name, "summary_pdm.json")
        if os.path.isfile(pdm_path):
            with open(pdm_path, "r", encoding="utf-8") as handle:
                official = json.load(handle)
        mode_metrics[name] = {
            "official": official,
            "active_metrics": summarize_metrics(active_rows),
            "active_baseline": summarize_metrics(active_base),
            "paired_vs_baseline": paired_metrics(
                active_rows, active_base
            ),
        }
        print(
            name,
            json.dumps(mode_metrics[name]["active_metrics"]),
            json.dumps(
                {
                    key: round(value["delta"], 6)
                    for key, value in mode_metrics[name][
                        "paired_vs_baseline"
                    ].items()
                    if isinstance(value, dict) and "delta" in value
                }
            ),
        )
    summary = {
        "tokens": len(subset_tokens),
        "modes": mode_metrics,
        "elapsed": time.time() - started,
    }
    summary_file = resolve(
        args.summary_out
        or cfg.get(
            "navtest_summary_file",
            "outputs/memwam_model/summaries/eval_pdm_residual_policy.json",
        )
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("saved", summary_file)


if __name__ == "__main__":
    main()
