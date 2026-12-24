"""Tokenized trainval/navtest data loading for the memory trajectory transformer."""

from __future__ import annotations

import concurrent.futures
import os
from typing import Dict, Tuple

import numpy as np
import torch

LATENT_CHANNELS = 48
GRID_DIM = 72
LATENT_DIM = LATENT_CHANNELS * GRID_DIM
DELTA_OFFSET = LATENT_DIM
WEIGHT_OFFSET = LATENT_DIM * 2
META_OFFSET = WEIGHT_OFFSET + GRID_DIM
META_DIM = 71
FEATURE_DIM = 7055
NUM_WAYPOINTS = 8

DEFAULT_FEATURE_STATS = "outputs/memwam/memory_policy_gate/a2_refiner/fold1.pt"
DEFAULT_TRAINVAL_FEATURES = (
    "outputs/memwam/memory_policy_gate/a2_refiner/trainval_features_high.npz"
)
DEFAULT_TRAINVAL_BASE = (
    "outputs/memwam/memory_trajectory_transformer/base_data/"
    "trainval_refined_base_norm.npz"
)
DEFAULT_NAVTEST_FEATURES = "outputs/evaluation/navtest_action_features.npz"
DEFAULT_A2_ACTIONS = "outputs/memwam/rl_eval/safety_risk_gate_full/pred_actions"


def load_feature_stats(
    path: str = DEFAULT_FEATURE_STATS,
) -> Tuple[np.ndarray, np.ndarray]:
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else {}
    if "feature_mean" not in state or "feature_std" not in state:
        raise KeyError(f"feature stats not found in {path}")
    mean = np.asarray(state["feature_mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(state["feature_std"], dtype=np.float32).reshape(-1)
    if mean.size != FEATURE_DIM or std.size != FEATURE_DIM:
        raise ValueError(f"feature stats size mismatch: {mean.size} {std.size}")
    return mean, np.maximum(std, 1e-3)


def tokenize_features(
    features: np.ndarray,
    prior_norm: np.ndarray,
    prior_weights: np.ndarray,
    quality: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> Dict[str, torch.Tensor]:
    """Parse the 7055-D memory feature into structured token tensors."""
    features = np.asarray(features, dtype=np.float32)
    batch = features.shape[0]
    if features.shape[1] != FEATURE_DIM:
        raise ValueError(f"features must be [N,{FEATURE_DIM}], got {features.shape}")
    raw = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = np.clip((raw - mean[None, :]) / std[None, :], -10.0, 10.0)
    # Dimensions that are near-constant on trainval carry no supervised signal;
    # keeping them normalized by the 1e-3 std floor turns unseen navtest values
    # into +/-10 spikes, so mask them out consistently on both splits.
    constant_mask = std <= 0.02
    normalized[:, constant_mask] = 0.0
    latent = normalized[:, :LATENT_DIM].reshape(batch, LATENT_CHANNELS, GRID_DIM)
    latent = latent.transpose(0, 2, 1)
    delta = normalized[:, DELTA_OFFSET : DELTA_OFFSET + LATENT_DIM].reshape(
        batch, LATENT_CHANNELS, GRID_DIM
    )
    delta = delta.transpose(0, 2, 1)
    reliability = np.clip(raw[:, WEIGHT_OFFSET:META_OFFSET], 0.0, 2.0)
    video_tokens = np.concatenate([latent, delta, reliability[..., None]], axis=-1)
    video_tokens = video_tokens.astype(np.float32)
    meta_features = normalized[:, META_OFFSET:FEATURE_DIM].astype(np.float32)
    prior_tokens = np.concatenate(
        [
            np.asarray(prior_norm, dtype=np.float32),
            np.asarray(prior_weights, dtype=np.float32)[..., None],
        ],
        axis=-1,
    ).astype(np.float32)
    reliability_stats = np.stack(
        [
            reliability.mean(axis=1),
            reliability.std(axis=1),
            reliability.min(axis=1),
            reliability.max(axis=1),
            np.asarray(quality, dtype=np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    return {
        "video_tokens": torch.from_numpy(video_tokens),
        "meta_features": torch.from_numpy(meta_features),
        "prior_tokens": torch.from_numpy(prior_tokens),
        "reliability_stats": torch.from_numpy(reliability_stats),
    }


def load_trainval_tokens(
    *,
    features_path: str = DEFAULT_TRAINVAL_FEATURES,
    base_path: str = DEFAULT_TRAINVAL_BASE,
    stats_path: str = DEFAULT_FEATURE_STATS,
) -> Dict[str, object]:
    mean, std = load_feature_stats(stats_path)
    with np.load(features_path, allow_pickle=True) as data:
        tokens = data["tokens"].astype(str).tolist()
        logs = data["logs"].astype(str).tolist()
        features = np.asarray(data["features"], dtype=np.float32)
        prior_norm = np.asarray(data["prior_norm"], dtype=np.float32)
        prior_weights = np.asarray(data["prior_weights"], dtype=np.float32)
        target_norm = np.asarray(data["target_norm"], dtype=np.float32)
        quality = np.asarray(data["quality"], dtype=np.float32)
    with np.load(base_path, allow_pickle=True) as data:
        base_tokens = data["tokens"].astype(str).tolist()
        base_values = np.asarray(data["baseline_norm"], dtype=np.float32)
    base_index = {token: index for index, token in enumerate(base_tokens)}
    base_norm = np.zeros_like(target_norm)
    for index, token in enumerate(tokens):
        if token not in base_index:
            raise KeyError(f"missing base action for token {token}")
        base_norm[index] = base_values[base_index[token]]
    tokens_t = tokenize_features(
        features, prior_norm, prior_weights, quality, mean, std
    )
    tokens_t.update(
        {
            "base_norm": torch.from_numpy(base_norm),
            "target_norm": torch.from_numpy(target_norm),
            "tokens": tokens,
            "logs": logs,
        }
    )
    return tokens_t


def load_navtest_tokens(
    *,
    features_path: str = DEFAULT_NAVTEST_FEATURES,
    actions_dir: str = DEFAULT_A2_ACTIONS,
    stats_path: str = DEFAULT_FEATURE_STATS,
) -> Dict[str, object]:
    from memwam.injection.action_memory import normalize_action_poses

    mean, std = load_feature_stats(stats_path)
    with np.load(features_path, allow_pickle=True) as data:
        tokens = data["tokens"].astype(str).tolist()
        logs = data["logs"].astype(str).tolist()
        features = np.asarray(data["features"], dtype=np.float32)
        prior_norm = np.asarray(data["prior_norm"], dtype=np.float32)
        prior_weights = np.asarray(data["prior_weights"], dtype=np.float32)
        quality = np.asarray(data["quality"], dtype=np.float32)

    def load_one(token: str) -> np.ndarray:
        path = os.path.join(actions_dir, f"{token}.npy")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing A2 action: {path}")
        physical = np.load(path).astype(np.float32).reshape(NUM_WAYPOINTS, 3)
        return normalize_action_poses(physical)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        loaded = list(pool.map(load_one, tokens))
    base_norm = np.stack(loaded, axis=0).astype(np.float32)
    tokens_t = tokenize_features(
        features, prior_norm, prior_weights, quality, mean, std
    )
    tokens_t.update(
        {
            "base_norm": torch.from_numpy(base_norm),
            "tokens": tokens,
            "logs": logs,
        }
    )
    return tokens_t


def denormalize_poses_torch(poses: torch.Tensor) -> torch.Tensor:
    x = (poses[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
    y = (poses[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
    heading = (poses[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
    return torch.cat([x, y, heading], dim=-1)


def normalize_poses_torch(poses: torch.Tensor) -> torch.Tensor:
    x = 2.0 * (poses[..., 0:1] + 1.57) / 66.74 - 1.0
    y = 2.0 * (poses[..., 1:2] + 19.68) / 42.0 - 1.0
    heading = 2.0 * (poses[..., 2:3] + 1.67) / 3.53 - 1.0
    return torch.cat([x, y, heading], dim=-1)


class TokenTensorDataset(torch.utils.data.Dataset):
    """Subset view over aligned token tensors."""

    def __init__(self, tensors: Dict[str, object], indices=None) -> None:
        self.tensors = tensors
        if indices is None:
            self.indices = np.arange(len(tensors["base_norm"]), dtype=np.int64)
        else:
            self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        index = int(self.indices[item])
        result = {
            "video_tokens": self.tensors["video_tokens"][index],
            "meta_features": self.tensors["meta_features"][index],
            "prior_tokens": self.tensors["prior_tokens"][index],
            "reliability_stats": self.tensors["reliability_stats"][index],
            "base_norm": self.tensors["base_norm"][index],
        }
        if "target_norm" in self.tensors:
            result["target_norm"] = self.tensors["target_norm"][index]
        return result
