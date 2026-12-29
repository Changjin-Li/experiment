"""Extract PRISM memory-prior and projected-progress features."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.memflow.action.himeflow import (
    CONTROL_DIM,
    HORIZON,
    decode_control_torch,
    inverse_control_numpy,
    retrieve_episode_torch,
)
from memwam.memflow.action.memory_dataset import (
    load_baseline_norm,
    load_navtest,
    load_packed_trainval,
    reorder_rows,
)
from memwam.memflow.action.prism_flow import PrismFlow
from memwam.memflow.action.prism_route import (
    MEMORY_FEATURE_NAMES,
    build_memory_features,
)
from memwam.memflow.action_utils import denormalize_action_poses


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def load_visual_and_agents(
    visual_features: str,
    agent_tokens: str,
    tokens: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    visual_payload = np.load(visual_features, allow_pickle=True)
    visual_tokens = [
        str(token) for token in visual_payload["tokens"].tolist()
    ]
    visual_rows = reorder_rows(visual_tokens, tokens)
    visual = np.asarray(
        visual_payload["features"][visual_rows], dtype=np.float16
    )
    del visual_payload
    agent_payload = np.load(agent_tokens, allow_pickle=True)
    agent_names = [
        str(token) for token in agent_payload["tokens"].tolist()
    ]
    agent_rows = reorder_rows(agent_names, tokens)
    agent_features = np.asarray(
        agent_payload["agent_features"][agent_rows], dtype=np.float32
    )
    agent_mask = np.asarray(
        agent_payload["agent_mask"][agent_rows], dtype=bool
    )
    del agent_payload
    return visual, agent_features, agent_mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--split", choices=("trainval", "navtest"), required=True
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/memflow/prism_flow/checkpoint_last.pt",
    )
    parser.add_argument(
        "--memory_bank",
        default="outputs/memflow/himeflow/memory_bank.npz",
    )
    parser.add_argument(
        "--packed_cache", default="outputs/memflow/packed_cache"
    )
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--route_bev", default="outputs/memflow/route_bev_trainval.npz"
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--visual_features",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument(
        "--agent_tokens",
        default="outputs/memflow/himeflow/agent_trainval.npz",
    )
    parser.add_argument(
        "--records", default="outputs/memflow/navtest_records.json"
    )
    parser.add_argument(
        "--navtest_candidates",
        default="outputs/memflow/memory_prior_decoder/navtest_candidates.npz",
    )
    parser.add_argument(
        "--navtest_static_features",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--navtest_route_bev",
        default="outputs/memflow/route_bev_navtest.npz",
    )
    parser.add_argument(
        "--navtest_visual",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--navtest_agent_tokens",
        default="outputs/memflow/himeflow/agent_navtest.npz",
    )
    parser.add_argument(
        "--out", default="outputs/memflow/prism_flow/memory_features"
    )
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "memory_bank",
        "packed_cache",
        "candidates",
        "route_bev",
        "val_mask",
        "baseline",
        "visual_features",
        "agent_tokens",
        "records",
        "navtest_candidates",
        "navtest_static_features",
        "navtest_route_bev",
        "navtest_visual",
        "navtest_agent_tokens",
        "out",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    log(f"device={device} split={args.split}")
    model = PrismFlow.load(args.checkpoint, device)
    model.eval()
    bank = np.load(args.memory_bank, allow_pickle=True)
    bank_keys = torch.from_numpy(
        np.asarray(bank["keys"], dtype=np.float32)
    ).to(device)
    bank_values = torch.from_numpy(
        np.asarray(bank["values"], dtype=np.float32)
    ).to(device)
    bank_logs = [str(name) for name in bank["logs"].tolist()]
    if args.split == "trainval":
        raw = load_packed_trainval(
            args.packed_cache, args.candidates, args.route_bev, args.val_mask
        )
        tokens_all = [str(token) for token in raw["tokens"]]
        logs_all = [str(name) for name in raw["logs"]]
        baseline = load_baseline_norm(args.baseline)
        rows = np.asarray(
            [
                index
                for index, token in enumerate(tokens_all)
                if token in baseline["index"]
            ],
            dtype=np.int64,
        )
        tokens = [tokens_all[index] for index in rows]
        logs = [logs_all[index] for index in rows]
        route_bev = np.asarray(raw["route_bev"], dtype=np.float32)
        proprio = np.asarray(raw["proprio"], dtype=np.float32)
        history = np.asarray(raw["history"], dtype=np.float32)
        visual, agent_features, agent_mask = load_visual_and_agents(
            args.visual_features, args.agent_tokens, tokens_all
        )
        baseline_norm_full = np.zeros(
            (len(tokens_all), HORIZON, 3), dtype=np.float32
        )
        for row in rows:
            token = tokens_all[row]
            baseline_norm_full[row] = baseline["baseline_norm"][
                baseline["index"][token]
            ]
        base_phys_full = denormalize_action_poses(baseline_norm_full)
        log_map = {
            name: index
            for index, name in enumerate(sorted(set(logs_all) | set(bank_logs)))
        }
        query_ids = np.asarray(
            [log_map[name] for name in logs_all], dtype=np.int64
        )
        bank_ids = torch.from_numpy(
            np.asarray([log_map[name] for name in bank_logs], dtype=np.int64)
        ).to(device)
    else:
        raw = load_navtest(
            args.records,
            args.navtest_candidates,
            args.navtest_static_features,
            args.navtest_route_bev,
        )
        tokens_all = [str(token) for token in raw["tokens"]]
        logs_all = [str(name) for name in raw["logs"]]
        rows = np.arange(len(tokens_all), dtype=np.int64)
        tokens = list(tokens_all)
        logs = list(logs_all)
        route_bev = np.asarray(raw["route_bev"], dtype=np.float32)
        proprio = np.asarray(raw["proprio"], dtype=np.float32)
        history = np.asarray(raw["history"], dtype=np.float32)
        visual, agent_features, agent_mask = load_visual_and_agents(
            args.navtest_visual, args.navtest_agent_tokens, tokens_all
        )
        base_phys_full = np.asarray(raw["base_phys"], dtype=np.float32)
        query_ids = None
        bank_ids = None
    base_control_full = inverse_control_numpy(base_phys_full)
    features = []
    started = time.time()
    with torch.no_grad():
        for offset in range(0, len(rows), int(args.batch_size)):
            batch_rows = rows[offset : offset + int(args.batch_size)]
            scene = model.encode_scene(
                torch.from_numpy(route_bev[batch_rows]).to(device),
                torch.from_numpy(proprio[batch_rows]).to(device),
                torch.from_numpy(history[batch_rows]).to(device),
                torch.from_numpy(agent_features[batch_rows]).to(device),
                torch.from_numpy(agent_mask[batch_rows]).to(device),
                torch.from_numpy(
                    visual[batch_rows].astype(np.float32)
                ).to(device),
            )
            base_ctrl = torch.from_numpy(
                base_control_full[batch_rows].reshape(
                    len(batch_rows), HORIZON * CONTROL_DIM
                )
            ).to(device)
            initial = torch.from_numpy(
                np.maximum(
                    np.linalg.norm(
                        proprio[batch_rows][:, :2], axis=1
                    ),
                    2.0,
                )
            ).to(device)
            retrieval = retrieve_episode_torch(
                scene["memory_query"],
                bank_keys,
                bank_values,
                base_control=base_ctrl,
                initial_speed=initial,
                top_k=int(args.retrieval_top_k),
                temperature=float(args.retrieval_temperature),
                query_log_ids=(
                    torch.from_numpy(query_ids[batch_rows]).to(device)
                    if query_ids is not None
                    else None
                ),
                bank_log_ids=bank_ids,
            )
            memory = model.encode_memory(
                scene, retrieval, base_ctrl, initial
            )
            base_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
            )
            prior_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + memory["prior_residual"].reshape(
                    len(batch_rows), HORIZON, CONTROL_DIM
                )
            )
            batch_features = build_memory_features(
                memory,
                prior_pose,
                base_pose,
                torch.from_numpy(agent_features[batch_rows]).to(device),
                torch.from_numpy(agent_mask[batch_rows]).to(device),
                residual_scale=float(model.residual_scale),
            )
            features.append(batch_features.cpu().numpy())
            if (offset // max(int(args.batch_size), 1)) % 20 == 0:
                log(f"encoded {min(offset + int(args.batch_size), len(rows))}/{len(rows)}")
    matrix = np.concatenate(features, axis=0).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        logs=np.asarray(logs),
        features=matrix,
        feature_names=np.asarray(MEMORY_FEATURE_NAMES),
    )
    log(
        f"wrote {args.out} tokens={len(tokens)} dim={matrix.shape[1]} "
        f"elapsed={time.time() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
