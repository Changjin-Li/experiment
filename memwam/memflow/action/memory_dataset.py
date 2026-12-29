"""Shared data preparation and retrieval helpers for maneuver memory."""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from memwam.memflow.action.scene_memory import (
    ACTION_DIM,
    ACTION_HORIZON,
    TRAJECTORY_DIM,
    SceneTrajectoryAligner,
)
from memwam.memflow.action_utils import (
    denormalize_action_poses,
    normalize_action_poses,
)

HISTORY_DIM = 36
QUERY_CONTEXT_DIM = 96
CONTEXT_DIM = 9
PROPRIO_DIM = 8


def pad_vector(values, size: int) -> np.ndarray:
    array = np.asarray(
        [0.0 if value is None else float(value) for value in (values or [])],
        dtype=np.float32,
    ).reshape(-1)
    output = np.zeros(int(size), dtype=np.float32)
    count = min(int(size), array.size)
    output[:count] = np.nan_to_num(
        array[:count], nan=0.0, posinf=0.0, neginf=0.0
    )
    return output


def load_records(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        return list(payload.get("records", payload))
    return list(payload)


def reorder_rows(tokens: list[str], wanted: list[str]) -> np.ndarray:
    index = {str(token): row for row, token in enumerate(tokens)}
    missing = [token for token in wanted if token not in index]
    if missing:
        raise KeyError(f"missing {len(missing)} tokens, first={missing[0]}")
    return np.asarray([index[str(token)] for token in wanted], dtype=np.int64)


def load_packed_trainval(
    packed_cache: str,
    candidates_path: str,
    route_bev_path: str,
    val_mask_path: str,
) -> dict[str, object]:
    """Load aligned trainval scene inputs, anchors and human trajectories."""
    meta_path = os.path.join(os.path.abspath(packed_cache), "meta.json")
    with open(meta_path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    records = meta["records"]
    tokens = [str(record["token"]) for record in records]
    logs = [str(record["log"]) for record in records]
    packed_dir = os.path.abspath(packed_cache)
    proprio = np.load(
        os.path.join(packed_dir, "proprio.npy"), mmap_mode="r"
    )[...].astype(np.float32)
    context = np.load(
        os.path.join(packed_dir, "context.npy"), mmap_mode="r"
    )[...].astype(np.float32)
    quality = np.load(
        os.path.join(packed_dir, "action_quality.npy"), mmap_mode="r"
    )[...].astype(np.float32)
    target_norm = np.load(
        os.path.join(packed_dir, "action_target.npy"), mmap_mode="r"
    )[...].astype(np.float32)
    target_norm = target_norm.reshape(
        len(tokens), ACTION_HORIZON, ACTION_DIM
    )
    route_payload = np.load(route_bev_path, allow_pickle=True)
    route_tokens = [
        str(token) for token in route_payload["tokens"].tolist()
    ]
    route_rows = reorder_rows(route_tokens, tokens)
    route_bev = np.asarray(
        route_payload["route_bev"][route_rows], dtype=np.float32
    )
    candidate_payload = np.load(candidates_path, allow_pickle=True)
    if "tokens" in candidate_payload.files:
        candidate_tokens = [
            str(token) for token in candidate_payload["tokens"].tolist()
        ]
        candidate_rows = reorder_rows(candidate_tokens, tokens)
    else:
        if len(candidate_payload["query_history"]) != len(tokens):
            raise ValueError("candidate rows do not match packed records")
        candidate_rows = np.arange(len(tokens), dtype=np.int64)
    query_history = np.asarray(
        candidate_payload["query_history"][candidate_rows], dtype=np.float32
    )
    query_context = np.asarray(
        candidate_payload["query_context"][candidate_rows], dtype=np.float32
    )
    anchor_norm = np.asarray(
        candidate_payload["query_anchor"][candidate_rows], dtype=np.float32
    ).reshape(len(tokens), ACTION_HORIZON, ACTION_DIM)
    val_flags = np.load(val_mask_path).astype(bool)
    if len(val_flags) != len(tokens):
        raise ValueError(
            f"val mask length {len(val_flags)} != tokens {len(tokens)}"
        )
    return {
        "tokens": tokens,
        "logs": logs,
        "proprio": proprio,
        "context": context,
        "quality": quality,
        "history": query_history,
        "query_context": query_context,
        "anchor_norm": anchor_norm,
        "target_norm": target_norm,
        "route_bev": route_bev,
        "val_flags": val_flags,
    }


def load_navtest(
    records_path: str,
    candidates_path: str,
    static_features_path: str,
    route_bev_path: str,
) -> dict[str, object]:
    """Load aligned navtest scene inputs, anchors and frozen base actions."""
    records = load_records(records_path)
    tokens = [str(record["token"]) for record in records]
    logs = [str(record.get("log", "")) for record in records]
    proprio = np.stack(
        [pad_vector(record.get("proprio"), PROPRIO_DIM) for record in records],
        axis=0,
    )
    context = np.stack(
        [pad_vector(record.get("context"), CONTEXT_DIM) for record in records],
        axis=0,
    )
    quality = np.asarray(
        [float(record.get("action_quality", 1.0)) for record in records],
        dtype=np.float32,
    )
    candidate_payload = np.load(candidates_path, allow_pickle=True)
    candidate_tokens = [
        str(token) for token in candidate_payload["tokens"].tolist()
    ]
    candidate_rows = reorder_rows(candidate_tokens, tokens)
    query_history = np.asarray(
        candidate_payload["query_history"][candidate_rows], dtype=np.float32
    )
    query_context = np.asarray(
        candidate_payload["query_context"][candidate_rows], dtype=np.float32
    )
    anchor_norm = np.asarray(
        candidate_payload["query_anchor"][candidate_rows], dtype=np.float32
    ).reshape(len(tokens), ACTION_HORIZON, ACTION_DIM)
    static_payload = np.load(static_features_path, allow_pickle=True)
    static_tokens = [
        str(token) for token in static_payload["tokens"].tolist()
    ]
    static_rows = reorder_rows(static_tokens, tokens)
    base_phys = np.asarray(
        static_payload["base_phys"][static_rows], dtype=np.float32
    ).reshape(len(tokens), ACTION_HORIZON, ACTION_DIM)
    base_norm = normalize_action_poses(base_phys).astype(np.float32)
    route_payload = np.load(route_bev_path, allow_pickle=True)
    route_tokens = [
        str(token) for token in route_payload["tokens"].tolist()
    ]
    route_rows = reorder_rows(route_tokens, tokens)
    route_bev = np.asarray(
        route_payload["route_bev"][route_rows], dtype=np.float32
    )
    return {
        "tokens": tokens,
        "logs": logs,
        "proprio": proprio,
        "context": context,
        "quality": quality,
        "history": query_history,
        "query_context": query_context,
        "anchor_norm": anchor_norm,
        "base_norm": base_norm,
        "base_phys": base_phys,
        "route_bev": route_bev,
    }


def load_baseline_norm(path: str) -> dict[str, object]:
    payload = np.load(path, allow_pickle=True)
    tokens = [str(token) for token in payload["tokens"].tolist()]
    values = np.asarray(payload["baseline_norm"], dtype=np.float32).reshape(
        len(tokens), ACTION_HORIZON, ACTION_DIM
    )
    return {
        "tokens": tokens,
        "baseline_norm": values,
        "index": {token: row for row, token in enumerate(tokens)},
    }


def load_pdm_base_labels(path: str) -> dict[str, object]:
    payload = np.load(path, allow_pickle=True)
    tokens = [str(token) for token in payload["tokens"].tolist()]
    slot_labels = [int(value) for value in payload["slot_labels"].tolist()]
    base_column = slot_labels.index(-1)
    keys = ("pdms", "nc", "dac", "ep", "ttc", "comfort")
    metrics = {
        key: np.asarray(payload[key][:, base_column], dtype=np.float32)
        for key in keys
    }
    return {
        "tokens": tokens,
        "base_column": base_column,
        "metrics": metrics,
        "index": {token: row for row, token in enumerate(tokens)},
    }


def scene_numeric_arrays(raw: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    """Assemble raw maneuver and interaction numeric feature matrices."""
    maneuver_num = np.concatenate(
        [raw["proprio"], raw["history"]], axis=-1
    ).astype(np.float32)
    interaction_num = np.concatenate(
        [raw["context"], raw["quality"][:, None], raw["query_context"]],
        axis=-1,
    ).astype(np.float32)
    return maneuver_num, interaction_num


def compute_scene_stats(
    maneuver_num: np.ndarray,
    interaction_num: np.ndarray,
    target_norm: np.ndarray,
    train_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute train-split normalization statistics for scenes and trajectories."""
    train_mask = np.asarray(train_mask, dtype=bool)
    target_flat = np.asarray(target_norm, dtype=np.float32).reshape(
        len(target_norm), TRAJECTORY_DIM
    )

    def stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.nanmean(values[train_mask], axis=0).astype(np.float32)
        std = np.nanstd(values[train_mask], axis=0).astype(np.float32)
        return mean, np.maximum(std, 1e-4).astype(np.float32)

    maneuver_mean, maneuver_std = stats(maneuver_num)
    interaction_mean, interaction_std = stats(interaction_num)
    target_mean, target_std = stats(target_flat)
    return {
        "maneuver_mean": maneuver_mean,
        "maneuver_std": maneuver_std,
        "interaction_mean": interaction_mean,
        "interaction_std": interaction_std,
        "target_mean": target_mean.reshape(ACTION_HORIZON, ACTION_DIM),
        "target_std": target_std.reshape(ACTION_HORIZON, ACTION_DIM),
    }


def normalize_scene_inputs(
    maneuver_num: np.ndarray,
    interaction_num: np.ndarray,
    stats: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    maneuver = (
        maneuver_num - stats["maneuver_mean"][None, :]
    ) / stats["maneuver_std"][None, :]
    interaction = (
        interaction_num - stats["interaction_mean"][None, :]
    ) / stats["interaction_std"][None, :]
    return (
        np.nan_to_num(maneuver).astype(np.float32),
        np.nan_to_num(interaction).astype(np.float32),
    )


def normalize_trajectories(
    target_norm: np.ndarray, stats: dict[str, np.ndarray]
) -> np.ndarray:
    values = np.asarray(target_norm, dtype=np.float32)
    values = values.reshape(len(values), TRAJECTORY_DIM)
    return (
        (values - stats["target_mean"].reshape(1, TRAJECTORY_DIM))
        / stats["target_std"].reshape(1, TRAJECTORY_DIM)
    ).astype(np.float32)


def load_aligner_with_stats(
    checkpoint_path: str, device: torch.device
) -> tuple[SceneTrajectoryAligner, dict[str, np.ndarray]]:
    payload = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    config = dict(payload.get("model_config", payload))
    model = SceneTrajectoryAligner(**config)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    stats = {
        key: np.asarray(payload["stats"][key], dtype=np.float32)
        for key in (
            "maneuver_mean",
            "maneuver_std",
            "interaction_mean",
            "interaction_std",
            "target_mean",
            "target_std",
        )
    }
    return model, stats


@torch.no_grad()
def encode_scene_embeddings(
    model: SceneTrajectoryAligner,
    maneuver_num: np.ndarray,
    interaction_num: np.ndarray,
    route_bev: np.ndarray,
    stats: dict[str, np.ndarray],
    *,
    batch_size: int = 1024,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Encode scenes into normalized maneuver/route/interaction embeddings."""
    selected_device = torch.device(
        device
        if device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    maneuver_std, interaction_std = normalize_scene_inputs(
        maneuver_num, interaction_num, stats
    )
    outputs = {"maneuver": [], "route": [], "interaction": []}
    for offset in range(0, len(maneuver_num), max(int(batch_size), 1)):
        end = min(offset + max(int(batch_size), 1), len(maneuver_num))
        batch_maneuver = torch.from_numpy(
            maneuver_std[offset:end]
        ).to(selected_device)
        batch_interaction = torch.from_numpy(
            interaction_std[offset:end]
        ).to(selected_device)
        batch_route = torch.from_numpy(
            route_bev[offset:end]
        ).to(selected_device)
        result = model.scene_encoder(
            maneuver_num=batch_maneuver,
            interaction_num=batch_interaction,
            route_bev=batch_route,
        )
        for key in outputs:
            outputs[key].append(result[key].cpu().numpy().astype(np.float32))
    return {
        key: np.concatenate(values, axis=0) for key, values in outputs.items()
    }


def build_retrieval_prior(
    retrieval: dict[str, np.ndarray],
    bank_residual_norm: np.ndarray,
    query_anchor_norm: np.ndarray,
    base_norm: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build memory tokens, aggregated prior and retrieval confidence stats."""
    indices = np.asarray(retrieval["indices"], dtype=np.int64)
    scores = np.asarray(retrieval["scores"], dtype=np.float32)
    weights = np.asarray(retrieval["weights"], dtype=np.float32)
    retrieved = np.asarray(
        bank_residual_norm[indices], dtype=np.float32
    ).reshape(
        len(indices), indices.shape[1], ACTION_HORIZON, ACTION_DIM
    )
    weighted_residual = (
        weights[:, :, None, None] * retrieved
    ).sum(axis=1).astype(np.float32)
    prior_norm = (
        np.asarray(query_anchor_norm, dtype=np.float32) + weighted_residual
    ).astype(np.float32)
    prior_resid = (
        prior_norm - np.asarray(base_norm, dtype=np.float32)
    ).astype(np.float32)
    memory_tokens = np.concatenate(
        [
            retrieved.reshape(len(indices), indices.shape[1], TRAJECTORY_DIM),
            scores[:, :, None],
            weights[:, :, None],
        ],
        axis=-1,
    ).astype(np.float32)
    diff = retrieved - weighted_residual[:, None, :, :]
    dispersion = np.sqrt(
        np.sum(weights[:, :, None, None] * diff * diff, axis=(1, 2, 3))
    ).astype(np.float32)
    top1 = scores[:, 0]
    weighted_score = np.sum(weights * scores, axis=1)
    margin = scores[:, 0] - scores[:, 1] if scores.shape[1] > 1 else np.zeros_like(top1)
    retrieval_stats = np.stack(
        [top1, weighted_score, margin, dispersion], axis=-1
    ).astype(np.float32)
    return {
        "prior_norm": prior_norm,
        "prior_resid": prior_resid,
        "memory_tokens": memory_tokens,
        "retrieval_stats": retrieval_stats,
    }


def build_generator_context(
    embeddings: dict[str, np.ndarray],
    maneuver_num: np.ndarray,
    interaction_num: np.ndarray,
    stats: dict[str, np.ndarray],
    anchor_norm: np.ndarray,
    base_norm: np.ndarray,
    retrieval_stats: np.ndarray,
) -> np.ndarray:
    """Assemble the generator scene context without leaking the memory prior."""
    maneuver_std, interaction_std = normalize_scene_inputs(
        maneuver_num, interaction_num, stats
    )
    count = len(anchor_norm)
    context = np.concatenate(
        [
            np.asarray(embeddings["maneuver"], dtype=np.float32),
            np.asarray(embeddings["route"], dtype=np.float32),
            np.asarray(embeddings["interaction"], dtype=np.float32),
            maneuver_std,
            interaction_std,
            np.asarray(anchor_norm, dtype=np.float32).reshape(count, -1),
            np.asarray(base_norm, dtype=np.float32).reshape(count, -1),
            np.asarray(retrieval_stats, dtype=np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.nan_to_num(context).astype(np.float32)


def physical_trajectory_errors(
    pred_norm: np.ndarray, target_norm: np.ndarray
) -> dict[str, float]:
    pred = denormalize_action_poses(
        np.asarray(pred_norm, dtype=np.float32).reshape(
            -1, ACTION_HORIZON, ACTION_DIM
        )
    )
    target = denormalize_action_poses(
        np.asarray(target_norm, dtype=np.float32).reshape(
            -1, ACTION_HORIZON, ACTION_DIM
        )
    )
    xy_error = np.linalg.norm(pred[..., :2] - target[..., :2], axis=-1)
    heading_error = pred[..., 2] - target[..., 2]
    heading_error = np.abs(
        np.arctan2(np.sin(heading_error), np.cos(heading_error))
    )
    return {
        "ade": float(xy_error.mean()),
        "fde": float(xy_error[:, -1].mean()),
        "heading_mae": float(heading_error.mean()),
    }


def rule_maneuver_labels(target_norm: np.ndarray) -> np.ndarray:
    """Weak left/straight/right direction labels from future trajectories."""
    physical = denormalize_action_poses(
        np.asarray(target_norm, dtype=np.float32).reshape(
            -1, ACTION_HORIZON, ACTION_DIM
        )
    )
    mean_lateral = physical[:, :, 1].mean(axis=1)
    mean_heading = physical[:, :, 2].mean(axis=1)
    labels = np.zeros(len(physical), dtype=np.int64)
    labels[(mean_lateral > 0.4) | (mean_heading > 0.08)] = 1
    labels[(mean_lateral < -0.4) | (mean_heading < -0.08)] = 2
    return labels
