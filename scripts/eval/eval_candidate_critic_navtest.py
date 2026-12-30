"""Evaluate PDM-critic selection over retrieved memory candidates on navtest."""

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
        "--critic_config", default="configs/memwam/candidate_pdm_critic.yaml"
    )
    parser.add_argument("--critic_checkpoint", default="")
    parser.add_argument("--refiner_checkpoint", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument(
        "--modes", default="selected,selected_shuffled,refined"
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    with open(resolve(args.critic_config), "r", encoding="utf-8") as handle:
        critic_config = yaml.safe_load(handle)
    cfg = dict(config["action_residual_refiner"])
    nav_cfg = dict(cfg["navtest"])
    critic_cfg = dict(critic_config["candidate_pdm_critic"])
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
        d_model=int(critic_cfg.get("d_model", 192)),
        heads=int(critic_cfg.get("heads", 4)),
        dropout=float(critic_cfg.get("dropout", 0.05)),
        num_blocks=int(critic_cfg.get("num_blocks", 3)),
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
    batch_size = max(int(nav_cfg.get("batch_size", 128)), 1)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    base_dir = resolve(nav_cfg["baseline_actions"])
    out_root = args.out or critic_cfg.get("navtest_out", "/tmp/candidate_critic")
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
            "chosen_score": [],
            "base_chosen": 0,
            "refined_chosen": 0,
            "prior_chosen": 0,
            "memory_chosen": 0,
        }
        for mode in modes
    }
    keep = int(
        critic_cfg.get("candidate_prototypes", 4)
    ) * 8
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
            scene = critic.encode_scene(
                route_bev=moved["route_bev"],
                agent_features=moved["agent_features"],
                agent_mask=moved["agent_mask"],
                proprio=moved["proprio"],
                context=moved["context"],
                visual_features=moved["visual_features"],
            )
            batch_actions = {}
            for mode in modes:
                if mode == "base":
                    batch_actions[mode] = base
                    continue
                if mode == "shuffled":
                    retrieval_mode = "shuffled"
                else:
                    retrieval_mode = "on"
                memory_out = memory_reader(
                    route_bev=moved["route_bev"],
                    agent_features=moved["agent_features"],
                    agent_mask=moved["agent_mask"],
                    proprio=moved["proprio"],
                    context=moved["context"],
                    visual_features=moved["visual_features"],
                    logs=[str(value) for value in batch["log"]],
                    memory_mode=retrieval_mode,
                    shuffle_seed=int(nav_cfg.get("shuffle_seed", 1234)),
                )
                refined = base + refiner(
                    base,
                    memory_out["memory_tokens"],
                    memory_out["memory_token_mask"],
                )
                prior = memory_out["prior_trajectory"].float()
                memory_candidates = memory_out["candidates"].float()[
                    :, :keep
                ]
                if mode == "refined":
                    batch_actions[mode] = refined
                    continue
                if mode == "prior":
                    batch_actions[mode] = prior
                    continue
                all_candidates = torch.cat(
                    [
                        base[:, None],
                        refined[:, None],
                        prior[:, None],
                        memory_candidates,
                    ],
                    dim=1,
                )
                scores = critic.score_trajectories(
                    all_candidates, scene
                )["pdms"]
                chosen = scores.argmax(dim=1)
                index = torch.arange(chosen.shape[0], device=device)
                batch_actions[mode] = all_candidates[index, chosen]
                mode_stat = stats[mode]
                mode_stat["base_score"].append(
                    scores[:, 0].cpu().numpy()
                )
                mode_stat["refined_score"].append(
                    scores[:, 1].cpu().numpy()
                )
                mode_stat["prior_score"].append(
                    scores[:, 2].cpu().numpy()
                )
                mode_stat["best_candidate_score"].append(
                    scores[:, 3:].max(dim=1).values.cpu().numpy()
                )
                mode_stat["chosen_score"].append(
                    scores.max(dim=1).values.cpu().numpy()
                )
                mode_stat["base_chosen"] += int((chosen == 0).sum())
                mode_stat["refined_chosen"] += int((chosen == 1).sum())
                mode_stat["prior_chosen"] += int((chosen == 2).sum())
                mode_stat["memory_chosen"] += int((chosen >= 3).sum())
            for mode in modes:
                actions_np = (
                    batch_actions[mode].detach().cpu().numpy()
                )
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
    mode_metrics = {}
    mode_rows = {}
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
        print(
            mode,
            json.dumps(mode_metrics[mode]["active_metrics"]),
            json.dumps(
                {
                    key: round(value["delta"], 6)
                    for key, value in mode_metrics[mode][
                        "paired_vs_baseline"
                    ].items()
                    if isinstance(value, dict) and "delta" in value
                }
            ),
        )
    summary = {
        "tokens": len(subset_tokens),
        "modes": mode_metrics,
        "stats": stats_summary,
        "elapsed": time.time() - started,
    }
    summary_file = resolve(
        critic_cfg.get(
            "navtest_summary_file",
            "outputs/memwam_model/summaries/eval_candidate_critic_navtest.json",
        )
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("stats", json.dumps(stats_summary, indent=2))
    print("saved", summary_file)


if __name__ == "__main__":
    main()
