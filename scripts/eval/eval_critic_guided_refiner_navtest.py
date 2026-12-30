"""Evaluate PDM-critic guided selection of refiner/memory trajectories."""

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
from memwam.model.memory.pdm_critic import PDMUtilityCritic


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
        "--config", default="configs/memwam/action_residual_refiner.yaml"
    )
    parser.add_argument(
        "--critic_config", default="configs/memwam/pdm_critic.yaml"
    )
    parser.add_argument("--critic_checkpoint", default="")
    parser.add_argument("--refiner_checkpoint", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument(
        "--modes",
        default="refined,select_refined,select_memory",
    )
    parser.add_argument("--out", default="/tmp/critic_guided_refiner")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    with open(resolve(args.critic_config), "r", encoding="utf-8") as handle:
        critic_config = yaml.safe_load(handle)
    cfg = dict(config["action_residual_refiner"])
    nav_cfg = dict(cfg["navtest"])
    critic_cfg = dict(critic_config["pdm_critic"])
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]

    payload = torch.load(
        resolve(
            args.refiner_checkpoint or cfg["output"]["checkpoint_file"]
        ),
        map_location="cpu",
        weights_only=False,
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
    memory_reader.load_state_dict(payload["memory_state_dict"], strict=True)
    refiner = ActionResidualRefiner(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        action_horizon=int(config["model"]["action_horizon"]),
        action_dim=int(config["model"]["action_dim"]),
        blocks=int(cfg.get("refiner_blocks", 2)),
    ).to(device)
    refiner.load_state_dict(payload["refiner_state_dict"], strict=True)
    critic_payload = torch.load(
        resolve(
            args.critic_checkpoint
            or critic_cfg["output"]["checkpoint_file"]
        ),
        map_location="cpu",
        weights_only=False,
    )
    critic_dims = dict(critic_payload["model_config"])
    critic = PDMUtilityCritic(
        d_model=int(critic_cfg.get("d_model", 128)),
        heads=int(critic_cfg.get("heads", 4)),
        dropout=float(critic_cfg.get("dropout", 0.05)),
        num_blocks=int(critic_cfg.get("num_blocks", 2)),
        **{
            key: int(critic_dims[key])
            for key in (
                "visual_dim",
                "route_in_channels",
                "route_patch_size",
                "agent_dim",
                "proprio_dim",
                "context_dim",
                "action_horizon",
                "action_dim",
            )
        },
    ).to(device)
    critic.load_state_dict(critic_payload["state_dict"], strict=True)
    memory_reader.eval()
    refiner.eval()
    critic.eval()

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
        batch_size=max(int(nav_cfg.get("batch_size", 128)), 1),
        shuffle=False,
        num_workers=0,
    )
    base_dir = resolve(nav_cfg["baseline_actions"])
    out_root = args.out
    pred_dirs = {}
    for mode in modes:
        pred_dir = os.path.join(out_root, mode, "pred_actions")
        reset_dir(pred_dir)
        pred_dirs[mode] = pred_dir
    stats = {
        mode: {
            "base_score": [],
            "refined_score": [],
            "prior_score": [],
            "best_candidate_score": [],
            "chosen_scores": [],
            "refined_chosen": 0,
            "base_chosen": 0,
            "prior_chosen": 0,
            "memory_chosen": 0,
        }
        for mode in modes
    }
    pool = ThreadPoolExecutor(max_workers=16)
    started = time.time()
    with torch.no_grad():
        for batch in loader:
            tokens = [str(token) for token in batch["token"]]
            moved = move_batch(batch, device)
            base_np = np.stack(
                list(
                    pool.map(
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
            memory_out = memory_reader(
                route_bev=moved["route_bev"],
                agent_features=moved["agent_features"],
                agent_mask=moved["agent_mask"],
                proprio=moved["proprio"],
                context=moved["context"],
                visual_features=moved["visual_features"],
                logs=[str(value) for value in batch["log"]],
                memory_mode="on",
                shuffle_seed=int(nav_cfg.get("shuffle_seed", 1234)),
            )
            refined = base + refiner(
                base,
                memory_out["memory_tokens"],
                memory_out["memory_token_mask"],
            )
            prior = memory_out["prior_trajectory"].float()
            candidates = memory_out["candidates"].float()
            scene = critic.encode_scene(
                route_bev=moved["route_bev"],
                agent_features=moved["agent_features"],
                agent_mask=moved["agent_mask"],
                proprio=moved["proprio"],
                context=moved["context"],
                visual_features=moved["visual_features"],
            )
            base_score = critic.score_trajectories(base, scene)["pdms"]
            refined_score = critic.score_trajectories(
                refined, scene
            )["pdms"]
            prior_score = critic.score_trajectories(prior, scene)["pdms"]
            candidate_score = critic.score_trajectories(
                candidates, scene
            )["pdms"]
            base_choice = torch.stack(
                [base, refined, prior], dim=1
            ).argmax(dim=1)
            base_scores = torch.stack(
                [base_score, refined_score, prior_score], dim=1
            )
            select_refined_idx = base_scores.argmax(dim=1)
            select_refined = torch.stack(
                [base, refined, prior], dim=1
            )[
                torch.arange(base.shape[0], device=device),
                select_refined_idx,
            ]
            all_candidates = torch.cat(
                [base[:, None], refined[:, None], prior[:, None], candidates],
                dim=1,
            )
            all_scores = torch.cat(
                [base_scores, candidate_score], dim=1
            )
            select_memory_idx = all_scores.argmax(dim=1)
            select_memory = all_candidates[
                torch.arange(base.shape[0], device=device),
                select_memory_idx,
            ]
            actions_by_mode = {
                "refined": refined,
                "base": base,
                "prior": prior,
                "select_refined": select_refined,
                "select_memory": select_memory,
            }
            for mode in modes:
                actions = actions_by_mode[mode]
                mode_stat = stats[mode]
                mode_stat["base_score"].append(
                    base_score.cpu().numpy()
                )
                mode_stat["refined_score"].append(
                    refined_score.cpu().numpy()
                )
                mode_stat["prior_score"].append(
                    prior_score.cpu().numpy()
                )
                mode_stat["best_candidate_score"].append(
                    candidate_score.max(dim=1).values.cpu().numpy()
                )
                if mode == "select_refined":
                    mode_stat["chosen_scores"].append(
                        base_scores.max(dim=1).values.cpu().numpy()
                    )
                    mode_stat["base_chosen"] += int(
                        (select_refined_idx == 0).sum()
                    )
                    mode_stat["refined_chosen"] += int(
                        (select_refined_idx == 1).sum()
                    )
                    mode_stat["prior_chosen"] += int(
                        (select_refined_idx == 2).sum()
                    )
                elif mode == "select_memory":
                    mode_stat["chosen_scores"].append(
                        all_scores.max(dim=1).values.cpu().numpy()
                    )
                    mode_stat["base_chosen"] += int(
                        (select_memory_idx == 0).sum()
                    )
                    mode_stat["refined_chosen"] += int(
                        (select_memory_idx == 1).sum()
                    )
                    mode_stat["prior_chosen"] += int(
                        (select_memory_idx == 2).sum()
                    )
                    mode_stat["memory_chosen"] += int(
                        (select_memory_idx >= 3).sum()
                    )
                actions_np = actions.detach().cpu().numpy()
                for token, action in zip(tokens, actions_np):
                    physical = denormalize_action_poses(action).astype(
                        np.float32
                    )
                    np.save(
                        os.path.join(pred_dirs[mode], f"{token}.npy"),
                        physical,
                    )
    pool.shutdown(wait=True)
    stats_summary = {}
    for mode in modes:
        mode_stat = stats[mode]
        stats_summary[mode] = {
            key: float(np.mean(np.concatenate(value)))
            for key, value in mode_stat.items()
            if isinstance(value, list) and value
        }
        for key in (
            "base_chosen",
            "refined_chosen",
            "prior_chosen",
            "memory_chosen",
        ):
            stats_summary[mode][key] = int(mode_stat[key])
    with open(
        os.path.join(out_root, "critic_stats.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(stats_summary, handle, indent=2)
    os.makedirs(out_root, exist_ok=True)
    with open(
        os.path.join(out_root, "active_tokens.yaml"), "w", encoding="utf-8"
    ) as handle:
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
        log=print,
    )
    for mode in modes:
        rows = load_rows(
            os.path.join(out_root, mode, "rows.jsonl")
        )
        active_rows = [
            rows[token] for token in subset_tokens if token in rows
        ]
        active_base = [
            baseline_rows[token]
            for token in subset_tokens
            if token in rows and token in baseline_rows
        ]
        paired = paired_metrics(active_rows, active_base)
        print(
            mode,
            json.dumps(summarize_metrics(active_rows)),
            json.dumps(
                {
                    key: round(value["delta"], 6)
                    for key, value in paired.items()
                    if isinstance(value, dict) and "delta" in value
                }
            ),
        )
    print("stats", json.dumps(stats_summary, indent=2))
    print("elapsed", time.time() - started)


if __name__ == "__main__":
    main()
