"""Evaluate memory-conditioned residual refiner on official navtest."""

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


def log(message: str, log_file: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if log_file:
        os.makedirs(
            os.path.dirname(os.path.abspath(log_file)), exist_ok=True
        )
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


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
        "--config", default="configs/memwam/action_residual_refiner.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--score_only", action="store_true")
    parser.add_argument("--score_modes", default="")
    parser.add_argument("--stride", type=int, default=0)
    parser.add_argument("--residual_scale", type=float, default=-1.0)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["action_residual_refiner"])
    nav_cfg = dict(cfg["navtest"])
    log_file = resolve(nav_cfg["log_file"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    out_root = args.out or nav_cfg["out_root"]
    if not os.path.isabs(out_root):
        out_root = os.path.join(REPO_ROOT, out_root)
    modes = list(nav_cfg.get("modes", ["on", "shuffled"]))
    if args.score_modes:
        modes = [
            value.strip()
            for value in args.score_modes.split(",")
            if value.strip()
        ]
    shuffle_seed = int(nav_cfg.get("shuffle_seed", 1234))
    cache_dir = resolve(nav_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    stride = max(args.stride or int(nav_cfg.get("stride", 1)), 1)
    records = records[::stride]
    subset_tokens = [str(record["token"]) for record in records]

    if not args.score_only:
        checkpoint_path = resolve(
            args.checkpoint or cfg["output"]["checkpoint_file"]
        )
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        memory_reader, _ = build_action_prior_reader(
            resolve(cfg["memory_checkpoint"]),
            resolve(cfg["memory_bank"]),
            retrieval_top_m=int(cfg.get("retrieval_top_m", 8)),
            refinement_blocks=int(cfg.get("refinement_blocks", 2)),
            heads=int(cfg.get("heads", 4)),
            dropout=float(cfg.get("dropout", 0.05)),
            ap_config=dict(config.get("action_prior", {})),
            device=device,
        )
        memory_reader.load_state_dict(
            payload["memory_state_dict"], strict=True
        )
        refiner = ActionResidualRefiner(
            d_model=int(cfg.get("d_model", 128)),
            heads=int(cfg.get("heads", 4)),
            dropout=float(cfg.get("dropout", 0.05)),
            action_horizon=int(config["model"]["action_horizon"]),
            action_dim=int(config["model"]["action_dim"]),
            blocks=int(cfg.get("refiner_blocks", 2)),
        ).to(device)
        refiner.load_state_dict(
            payload["refiner_state_dict"], strict=True
        )
        memory_reader.eval()
        refiner.eval()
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
            batch_size=max(int(nav_cfg.get("batch_size", 128)), 1),
            shuffle=False,
            num_workers=0,
        )
        base_dir = resolve(nav_cfg["baseline_actions"])
        pred_dirs = {}
        for mode in modes:
            pred_dir = os.path.join(out_root, mode, "pred_actions")
            reset_dir(pred_dir)
            pred_dirs[mode] = pred_dir
        log(
            f"action-residual-refiner navtest tokens={len(subset_tokens)} "
            f"modes={modes}",
            log_file,
        )
        log_every = max(int(nav_cfg.get("log_every", 100)), 1)
        base_pool = ThreadPoolExecutor(max_workers=16)
        started = time.time()
        written = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                tokens = [str(token) for token in batch["token"]]
                moved = move_batch(batch, device)
                batch_size = len(tokens)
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
                base = torch.from_numpy(base_np).to(
                    device=device, dtype=torch.float32
                )
                for mode in modes:
                    if mode == "base":
                        actions = base
                    elif mode == "prior":
                        memory_out = memory_reader(
                            route_bev=moved["route_bev"],
                            agent_features=moved["agent_features"],
                            agent_mask=moved["agent_mask"],
                            proprio=moved["proprio"],
                            context=moved["context"],
                            visual_features=moved["visual_features"],
                            logs=[str(value) for value in batch["log"]],
                            memory_mode="on",
                            shuffle_seed=shuffle_seed,
                        )
                        actions = memory_out["prior_trajectory"].float()
                    else:
                        memory_out = memory_reader(
                            route_bev=moved["route_bev"],
                            agent_features=moved["agent_features"],
                            agent_mask=moved["agent_mask"],
                            proprio=moved["proprio"],
                            context=moved["context"],
                            visual_features=moved["visual_features"],
                            logs=[str(value) for value in batch["log"]],
                            memory_mode=(
                                "shuffled"
                                if mode == "shuffled"
                                else "on"
                            ),
                            shuffle_seed=shuffle_seed,
                        )
                        residual = refiner(
                            base,
                            memory_out["memory_tokens"],
                            memory_out["memory_token_mask"],
                        )
                        residual_scale = (
                            args.residual_scale
                            if args.residual_scale >= 0.0
                            else float(cfg.get("residual_scale", 1.0))
                        )
                        actions = base + residual_scale * residual
                    actions_np = actions.detach().cpu().numpy()
                    for token, action in zip(tokens, actions_np):
                        physical = denormalize_action_poses(
                            action
                        ).astype(np.float32)
                        np.save(
                            os.path.join(
                                pred_dirs[mode], f"{token}.npy"
                            ),
                            physical,
                        )
                written += batch_size
                if (
                    (batch_index + 1) % log_every == 0
                    or written == len(subset_tokens)
                ):
                    elapsed = time.time() - started
                    log(
                        f"wrote={written}/{len(subset_tokens)} "
                        f"elapsed={elapsed:.0f}s "
                        f"rate={written / max(elapsed, 1e-9) * 60.0:.1f} "
                        "scenes/min",
                        log_file,
                    )
        base_pool.shutdown(wait=True)

    os.makedirs(out_root, exist_ok=True)
    active_tokens_path = os.path.join(out_root, "active_tokens.yaml")
    with open(active_tokens_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"tokens": subset_tokens}, handle)
    baseline_rows_path = resolve(nav_cfg["baseline_rows"])
    baseline_rows = load_rows(baseline_rows_path)
    score_mode_predictions(
        out_root=out_root,
        modes=modes,
        active_tokens=subset_tokens,
        baseline_rows_path=baseline_rows_path,
        workers=int(nav_cfg.get("workers", 24)),
        batch=int(nav_cfg.get("score_batch", 32)),
        log=lambda message: log(message, log_file),
    )
    mode_rows = {}
    mode_metrics = {}
    for mode in modes:
        mode_dir = os.path.join(out_root, mode)
        rows = load_rows(os.path.join(mode_dir, "rows.jsonl"))
        mode_rows[mode] = rows
        active_rows = [
            rows[token] for token in subset_tokens if token in rows
        ]
        active_base = [
            baseline_rows[token]
            for token in subset_tokens
            if token in rows and token in baseline_rows
        ]
        paired_rows = [
            rows[token]
            for token in subset_tokens
            if token in rows and token in baseline_rows
        ]
        official = {}
        pdm_path = os.path.join(mode_dir, "summary_pdm.json")
        if os.path.isfile(pdm_path):
            with open(pdm_path, "r", encoding="utf-8") as handle:
                official = json.load(handle)
        mode_metrics[mode] = {
            "official": official,
            "active_metrics": summarize_metrics(active_rows),
            "active_baseline": summarize_metrics(active_base),
            "paired_vs_baseline": paired_metrics(
                paired_rows, active_base
            ),
        }
        log(
            f"mode={mode} active={json.dumps(mode_metrics[mode]['active_metrics'])} "
            f"full={json.dumps(official)}",
            log_file,
        )
    pairs = {}
    for index, first in enumerate(modes):
        for second in modes[index + 1 :]:
            common = [
                token
                for token in subset_tokens
                if token in mode_rows[first]
                and token in mode_rows[second]
            ]
            if not common:
                continue
            pairs[f"{first}_minus_{second}"] = paired_metrics(
                [mode_rows[first][token] for token in common],
                [mode_rows[second][token] for token in common],
            )
    summary = {
        "config_path": resolve(args.config),
        "tokens": len(subset_tokens),
        "modes": mode_metrics,
        "paired_modes": pairs,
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
