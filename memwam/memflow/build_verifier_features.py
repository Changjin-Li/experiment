"""Build per-slot proposal features and scene context for PDM verifier training."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from memwam.injection.action_memory import denormalize_action_poses
from memwam.memflow.data import load_packed_records
from memwam.memflow.policy_residual import (
    POLICY_RESIDUAL_BETAS,
    extrapolate_policy_pose,
    policy_residual_labels,
)
from memwam.memflow.route_planner_data import load_planner_records

SLOT_CANDIDATE_LIMIT = 4
FEATURE_DIM = 147
TARGET_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def route_bev_sampling(
    route_bev: torch.Tensor, waypoints: torch.Tensor
) -> torch.Tensor:
    # route_bev: [B, 8, 32, 32], waypoints: [B, S, 8, 2]
    batch, slots, steps, _ = waypoints.shape
    channels = route_bev.shape[1]
    forward = waypoints[..., 0]
    left = waypoints[..., 1]
    row = forward / 64.0 * 2.0 - 1.0
    col = (left + 32.0) / 64.0 * 2.0 - 1.0
    grid = torch.stack([col, row], dim=-1).reshape(
        batch * slots, 1, steps, 2
    )
    bev = (
        route_bev[:, None]
        .expand(batch, slots, channels, 32, 32)
        .reshape(batch * slots, channels, 32, 32)
    )
    sampled = torch.nn.functional.grid_sample(
        bev, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    sampled = sampled.reshape(batch, slots, channels, steps)
    return sampled.permute(0, 1, 3, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposals", required=True)
    parser.add_argument("--labels", default="")
    parser.add_argument("--route_bev", required=True)
    parser.add_argument("--visual_stats", default="")
    parser.add_argument("--split", choices=("trainval", "navtest"), required=True)
    parser.add_argument("--baseline", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()
    for name in (
        "proposals",
        "labels",
        "route_bev",
        "visual_stats",
        "baseline",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    proposals = np.load(args.proposals, allow_pickle=True)
    tokens = [str(t) for t in proposals["tokens"].tolist()]
    if args.labels:
        labels = np.load(args.labels, allow_pickle=True)
        label_tokens = [str(t) for t in labels["tokens"].tolist()]
        label_index = {token: i for i, token in enumerate(label_tokens)}
    else:
        labels = None
        label_index = {}
    waypoints = proposals["waypoints"]
    yaw = proposals["yaw"]
    valid = proposals["valid"]
    route_count = int(proposals["route_count"])
    mean_index = int(proposals["mean_index"])
    soft_index = int(proposals["soft_mean_index"])
    candidate_meta = proposals["candidate_meta"]
    candidate_count = int(candidate_meta.shape[1])
    anchor_count = max(route_count // max(candidate_count, 1), 1)
    proposal_count = waypoints.shape[1]
    free_count = max(proposal_count - route_count - 2, 0)
    route_slots = [
        k * anchor_count + a
        for k in range(min(SLOT_CANDIDATE_LIMIT, candidate_count))
        for a in range(anchor_count)
    ]
    residual_labels = policy_residual_labels()
    fixed_slots = route_slots + [mean_index, soft_index]
    fixed_slots += [route_count + 2 + i for i in range(free_count)]
    fixed_slots += residual_labels
    slot_labels = fixed_slots + [-1]
    slot_count = len(slot_labels)
    slot_types = (
        [0] * len(route_slots)
        + [1, 2]
        + [3] * free_count
        + [5] * len(residual_labels)
        + [4]
    )
    slot_candidates = (
        [k for k in range(min(SLOT_CANDIDATE_LIMIT, candidate_count)) for _ in range(anchor_count)]
        + [-1, -1]
        + [-1] * free_count
        + [-1] * len(residual_labels)
        + [-1]
    )
    slot_anchors = (
        [a for _ in range(min(SLOT_CANDIDATE_LIMIT, candidate_count)) for a in range(anchor_count)]
        + [-1, -1]
        + [-1] * free_count
        + [-1] * len(residual_labels)
        + [-1]
    )
    # route BEV sidecar mapping.
    with np.load(args.route_bev, allow_pickle=True) as bev_data:
        bev_tokens = [str(t) for t in bev_data["tokens"].tolist()]
        bev_index = {t: i for i, t in enumerate(bev_tokens)}
        bev_array = np.asarray(bev_data["route_bev"], dtype=np.float16)
    # baseline physical trajectories.
    baseline = {}
    if args.split == "trainval":
        with np.load(args.baseline, allow_pickle=True) as base_data:
            base_tokens = [str(t) for t in base_data["tokens"].tolist()]
            base_values = np.asarray(base_data["baseline_norm"], dtype=np.float32)
            for token, value in zip(base_tokens, base_values):
                baseline[token] = denormalize_action_poses(value)
    else:
        def load_pose(token: str):
            path = os.path.join(args.baseline, f"{token}.npy")
            if not os.path.isfile(path):
                return None
            return np.load(path).astype(np.float32)

        with ThreadPoolExecutor(max_workers=32) as executor:
            for token, pose in zip(tokens, executor.map(load_pose, tokens)):
                if pose is not None:
                    baseline[token] = pose
        log(f"loaded baseline poses {len(baseline)}/{len(tokens)}")
    context_parts = [
        proposals["memory_pool"].astype(np.float32),
        proposals["proprio"].astype(np.float32),
        proposals["context"].astype(np.float32),
        proposals["quality"].astype(np.float32)[:, None],
        proposals["static_features"].astype(np.float32),
        proposals["behavior_features"].astype(np.float32),
        proposals["action_mode_weights"].astype(np.float32),
    ]
    if args.visual_stats:
        with np.load(args.visual_stats, allow_pickle=True) as stats:
            stat_tokens = [str(t) for t in stats["tokens"].tolist()]
            stat_index = {t: i for i, t in enumerate(stat_tokens)}
            visual_mean = stats["visual_mean"]
            visual_std = stats["visual_std"]
        visual_dim = int(visual_mean.shape[1])
        visual = np.zeros((len(tokens), 2 * visual_dim), dtype=np.float32)
        for row, token in enumerate(tokens):
            srow = stat_index.get(token)
            if srow is not None:
                visual[row, :visual_dim] = visual_mean[srow].astype(np.float32)
                visual[row, visual_dim:] = visual_std[srow].astype(np.float32)
        context_parts.append(visual / 2.5)
    context = np.concatenate(context_parts, axis=-1)
    context_dim = int(context.shape[1])
    count = len(tokens)
    slot_features = np.zeros(
        (count, slot_count, FEATURE_DIM), dtype=np.float32
    )
    slot_valid = np.zeros((count, slot_count), dtype=np.bool_)
    targets = np.full(
        (count, slot_count, len(TARGET_KEYS)), np.nan, dtype=np.float32
    )
    meta_scale = np.asarray(
        [1.0, 1.0, 1.0, 0.2, 1.0, 1.0, 1.0, 0.1], dtype=np.float32
    )
    started = time.time()
    for offset in range(0, count, int(args.batch_size)):
        batch_tokens = tokens[offset : offset + int(args.batch_size)]
        batch_size = len(batch_tokens)
        wp = torch.zeros(batch_size, slot_count, 8, 2, dtype=torch.float32)
        yaw_t = torch.zeros(batch_size, slot_count, 8, dtype=torch.float32)
        valid_t = torch.zeros(batch_size, slot_count, dtype=torch.bool)
        bev_t = torch.zeros(batch_size, 8, 32, 32, dtype=torch.float32)
        meta_t = torch.zeros(batch_size, candidate_count, 8, dtype=torch.float32)
        target_batch = np.full(
            (batch_size, slot_count, len(TARGET_KEYS)), np.nan, dtype=np.float32
        )
        for i, token in enumerate(batch_tokens):
            row = offset + i
            lrow = label_index.get(token)
            if labels is not None and lrow is not None:
                for t_i, key in enumerate(TARGET_KEYS):
                    target_batch[i, :, t_i] = labels[key][lrow]
            meta_t[i] = torch.from_numpy(
                candidate_meta[row].astype(np.float32) * meta_scale
            )
            b_row = bev_index.get(token)
            if b_row is not None:
                bev_t[i] = torch.from_numpy(
                    bev_array[b_row].astype(np.float32)
                )
            base_pose = baseline.get(token)
            for s_i, proposal in enumerate(fixed_slots):
                if proposal <= -2:
                    if base_pose is None:
                        continue
                    beta = POLICY_RESIDUAL_BETAS[-proposal - 2]
                    residual_pose = extrapolate_policy_pose(base_pose, beta)
                    wp[i, s_i] = torch.from_numpy(
                        residual_pose[:, :2].astype(np.float32)
                    )
                    yaw_t[i, s_i] = torch.from_numpy(
                        residual_pose[:, 2].astype(np.float32)
                    )
                    valid_t[i, s_i] = True
                    continue
                if not bool(valid[row, proposal]):
                    continue
                wp[i, s_i] = torch.from_numpy(
                    waypoints[row, proposal].astype(np.float32)
                )
                yaw_t[i, s_i] = torch.from_numpy(
                    yaw[row, proposal].astype(np.float32)
                )
                valid_t[i, s_i] = True
            if base_pose is not None:
                wp[i, slot_count - 1] = torch.from_numpy(
                    base_pose[:, :2].astype(np.float32)
                )
                yaw_t[i, slot_count - 1] = torch.from_numpy(
                    base_pose[:, 2].astype(np.float32)
                )
                valid_t[i, slot_count - 1] = True
        prev = torch.cat(
            [torch.zeros(batch_size, slot_count, 1, 2), wp[:, :, :-1]], dim=2
        )
        velocity = wp - prev
        acceleration = velocity[:, :, 1:] - velocity[:, :, :-1]
        yaw_sin = torch.sin(yaw_t)
        yaw_cos = torch.cos(yaw_t)
        bev_step = route_bev_sampling(bev_t, wp)  # [B,S,T,8]
        slot_meta = torch.zeros(batch_size, slot_count, 8, dtype=torch.float32)
        type_onehot = torch.zeros(batch_size, slot_count, 6, dtype=torch.float32)
        anchor_onehot = torch.zeros(batch_size, slot_count, 3, dtype=torch.float32)
        candidate_onehot = torch.zeros(
            batch_size, slot_count, SLOT_CANDIDATE_LIMIT, dtype=torch.float32
        )
        for s_i in range(slot_count):
            c_idx = slot_candidates[s_i]
            if c_idx >= 0:
                slot_meta[:, s_i, :] = meta_t[:, c_idx, :]
                anchor_onehot[:, s_i, slot_anchors[s_i]] = 1.0
                candidate_onehot[:, s_i, c_idx] = 1.0
            type_onehot[:, s_i, slot_types[s_i]] = 1.0
        features = torch.cat(
            [
                wp.reshape(batch_size, slot_count, -1) / 10.0,
                velocity.reshape(batch_size, slot_count, -1) / 5.0,
                acceleration.reshape(batch_size, slot_count, -1) / 2.0,
                yaw_sin.reshape(batch_size, slot_count, -1),
                yaw_cos.reshape(batch_size, slot_count, -1),
                bev_step.reshape(batch_size, slot_count, -1),
                slot_meta,
                type_onehot,
                anchor_onehot,
                candidate_onehot,
            ],
            dim=-1,
        )
        assert features.shape[-1] == FEATURE_DIM, features.shape
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        slot_features[offset : offset + batch_size] = features.numpy()
        slot_valid[offset : offset + batch_size] = valid_t.numpy()
        targets[offset : offset + batch_size] = target_batch
        if ((offset // int(args.batch_size)) + 1) % 10 == 0:
            log(
                f"features {offset + batch_size}/{count} "
                f"elapsed={time.time() - started:.0f}s"
            )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        slot_labels=np.asarray(slot_labels, dtype=np.int64),
        slot_types=np.asarray(slot_types, dtype=np.int64),
        slot_features=slot_features,
        slot_valid=slot_valid,
        context=context.astype(np.float32),
        targets=targets,
    )
    log(
        f"wrote {args.out} count={count} slots={slot_count} "
        f"feature_dim={FEATURE_DIM} context_dim={context_dim}"
    )


if __name__ == "__main__":
    main()
