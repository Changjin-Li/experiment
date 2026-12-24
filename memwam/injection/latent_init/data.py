"""Joint video/action latent-initialization dataset utilities."""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from memwam.injection.latent_init.memory_prior import (
    action_precision_from_weights,
    ego_anchor_action_norm,
)
from memwam.memory3d.posterior import (
    derive_variance_from_reliability,
    spectral_precision_summary,
)

CONTEXT_DIM = 9
BEHAVIOR_DIM = 20
ACTION_HORIZON = 8
ACTION_DIM = 3
LATENT_CHANNELS = 48
LATENT_FRAMES = 3


def _abspath(path: str) -> str:
    return os.path.abspath(path) if path and not os.path.isabs(path) else str(path)


def _latent_confidence(values, latent_frames: int) -> np.ndarray:
    array = np.asarray(
        [np.nan if value is None else float(value) for value in (values or [])],
        dtype=np.float64,
    )
    if array.size == 0 or not np.any(np.isfinite(array)):
        return np.ones(int(latent_frames), dtype=np.float32)
    valid = np.isfinite(array)
    positions = np.linspace(0.0, float(array.size - 1), int(latent_frames))
    sampled = np.interp(positions, np.flatnonzero(valid), array[valid])
    return np.clip(sampled, 0.0, 1.0).astype(np.float32)


def _retime_schedule(values, retime_frames: int) -> np.ndarray:
    schedule = np.asarray(
        [float(value) for value in (values or [])], dtype=np.float32
    ).reshape(-1)
    if schedule.size == 0:
        return np.linspace(0.0, float(retime_frames - 1), retime_frames).astype(
            np.float32
        )
    if schedule.size < retime_frames:
        padded = np.empty(retime_frames, dtype=np.float32)
        padded[: schedule.size] = schedule
        padded[schedule.size :] = schedule[-1]
        return padded
    return schedule[:retime_frames]


def load_action_bank(path: str, behavior_dim: int = BEHAVIOR_DIM) -> Dict[str, object]:
    """Load the action feature cache into a token-indexed lookup bank."""
    with np.load(path, allow_pickle=True) as data:
        tokens = [str(token) for token in data["tokens"].tolist()]
        index = {token: position for position, token in enumerate(tokens)}
        arrays = {
            "prior_norm": np.asarray(data["prior_norm"], dtype=np.float32),
            "prior_weights": np.asarray(data["prior_weights"], dtype=np.float32),
            "target_norm": np.asarray(data["target_norm"], dtype=np.float32),
            "quality": (
                np.asarray(data["quality"], dtype=np.float32)
                if "quality" in data.files
                else np.ones(len(tokens), dtype=np.float32)
            ),
            "behavior": None,
        }
        if "features" in data.files:
            features = data["features"]
            behavior = np.asarray(features[:, -int(behavior_dim) :], dtype=np.float32)
            arrays["behavior"] = np.clip(
                np.nan_to_num(behavior, nan=0.0, posinf=4.0, neginf=-4.0),
                -4.0,
                4.0,
            )
    return {"tokens": tokens, "index": index, **arrays}


def build_joint_entries(
    pairs_path: str,
    action_cache_path: str,
    *,
    horizon: int = ACTION_HORIZON,
    behavior_dim: int = BEHAVIOR_DIM,
    max_records: int = 0,
    require_files: bool = True,
) -> Tuple[List[dict], Dict[str, int]]:
    """Join video retrieval pairs with the action posterior/cache by token."""
    with open(pairs_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", [])
    bank = load_action_bank(action_cache_path, behavior_dim=int(behavior_dim))
    index = bank["index"]
    skipped = {
        "no_action": 0,
        "missing_file": 0,
        "shape": 0,
    }
    entries: List[dict] = []
    for record in records:
        if max_records > 0 and len(entries) >= int(max_records):
            break
        token = str(record.get("token", ""))
        position = index.get(token)
        if position is None:
            skipped["no_action"] += 1
            continue
        memory_path = _abspath(str(record.get("memory_latent", "")))
        target_path = _abspath(str(record.get("target_latent", "")))
        if require_files and (
            not os.path.isfile(memory_path) or not os.path.isfile(target_path)
        ):
            skipped["missing_file"] += 1
            continue
        prior_norm = np.asarray(bank["prior_norm"][position], dtype=np.float32)
        weights = np.asarray(bank["prior_weights"][position], dtype=np.float32)
        target_norm = np.asarray(bank["target_norm"][position], dtype=np.float32)
        if prior_norm.shape != (int(horizon), ACTION_DIM) or target_norm.shape != (
            int(horizon),
            ACTION_DIM,
        ):
            skipped["shape"] += 1
            continue
        behavior_table = bank["behavior"]
        behavior = (
            np.asarray(behavior_table[position], dtype=np.float32)
            if behavior_table is not None
            else np.zeros(int(behavior_dim), dtype=np.float32)
        )
        proprio = record.get("proprio") or []
        entries.append(
            {
                "token": token,
                "log": str(record.get("log", token)),
                "segment_key": str(record.get("segment_key", "")),
                "memory_latent": memory_path,
                "target_latent": target_path,
                "context": np.asarray(
                    record.get("context") or [0.0] * CONTEXT_DIM, dtype=np.float32
                ).reshape(-1),
                "retime": list(record.get("retime") or []),
                "frame_confidence": list(record.get("frame_confidence") or []),
                "proprio": list(proprio),
                "action_prior_norm": prior_norm,
                "action_weights": np.clip(weights.astype(np.float32), 0.0, 1.0),
                "action_target_norm": target_norm,
                "action_anchor_norm": ego_anchor_action_norm(
                    proprio, horizon=int(horizon), frame_dt=0.5
                ),
                "behavior": behavior.astype(np.float32),
                "quality": float(bank["quality"][position]),
            }
        )
    skipped["usable"] = len(entries)
    return entries, skipped


def split_entries(
    entries: List[dict],
    val_fraction: float,
    seed: int,
) -> Tuple[List[dict], List[dict]]:
    """Group-disjoint train/validation split with log fallback to segment."""
    if float(val_fraction) <= 0.0 or len(entries) < 2:
        return list(entries), []

    def group_key(entry: dict) -> str:
        log_name = str(entry.get("log", ""))
        if log_name:
            return log_name
        return str(entry.get("segment_key") or entry.get("token", ""))

    keys = sorted({group_key(entry) for entry in entries})
    if len(keys) < 2:

        def token_key(entry: dict) -> str:
            return str(entry.get("token", ""))

        group_key = token_key
        keys = sorted({group_key(entry) for entry in entries})
    rng = np.random.default_rng(int(seed))
    shuffled = list(keys)
    rng.shuffle(shuffled)
    val_count = max(1, int(math.ceil(len(shuffled) * float(val_fraction))))
    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1
    val_keys = set(shuffled[:val_count])
    train = [entry for entry in entries if group_key(entry) not in val_keys]
    val = [entry for entry in entries if group_key(entry) in val_keys]
    if not train:
        return list(entries), []
    return train, val


def load_record_tensors(
    entry: dict,
    *,
    latent_channels: int = LATENT_CHANNELS,
    latent_frames: int = LATENT_FRAMES,
    bands: int = 4,
    retime_frames: int = 9,
    action_horizon: int = ACTION_HORIZON,
    context_dim: int = CONTEXT_DIM,
    behavior_dim: int = BEHAVIOR_DIM,
) -> Dict[str, object]:
    """Load one joint entry as tensors with posterior fields filled in."""
    with np.load(entry["memory_latent"]) as clip:
        latents = np.asarray(clip["latents"], dtype=np.float32)
        reliability = (
            np.asarray(clip["reliability"], dtype=np.float32)
            if "reliability" in clip.files
            else None
        )
        variance = (
            np.asarray(clip["variance"], dtype=np.float32)
            if "variance" in clip.files
            else None
        )
        band_precision = (
            np.asarray(clip["band_precision"], dtype=np.float32)
            if "band_precision" in clip.files
            else None
        )
    if (
        latents.ndim != 4
        or latents.shape[0] != int(latent_channels)
        or latents.shape[1] != int(latent_frames)
    ):
        raise ValueError(
            f"token {entry.get('token')} memory latent shape {latents.shape} "
            f"!= expected ({latent_channels},{latent_frames},h,w)"
        )
    frames, height, width = latents.shape[1:]
    if reliability is None:
        reliability = np.ones((frames, height, width), dtype=np.float32)
    if variance is None:
        variance = derive_variance_from_reliability(reliability)
    if band_precision is None or band_precision.shape != (int(bands), frames):
        band_precision, _ = spectral_precision_summary(
            latents, reliability, bands=int(bands)
        )
    with np.load(entry["target_latent"]) as target_data:
        target = np.asarray(target_data["latents"], dtype=np.float32)
    if target.shape != latents.shape:
        raise ValueError(
            f"token {entry.get('token')} target latent shape {target.shape} "
            f"!= memory shape {latents.shape}"
        )
    current = target[:, 0:1].copy()
    context = np.asarray(entry["context"], dtype=np.float32).reshape(-1)
    if context.size != int(context_dim):
        padded = np.zeros(int(context_dim), dtype=np.float32)
        count = min(context.size, int(context_dim))
        padded[:count] = context[:count]
        context = padded
    retime = _retime_schedule(entry.get("retime"), int(retime_frames))
    frame_confidence = _latent_confidence(
        entry.get("frame_confidence") or entry.get("confidence", {}).get("confidence"),
        frames,
    )
    weights = np.clip(
        np.asarray(entry["action_weights"], dtype=np.float32).reshape(-1), 0.0, 1.0
    )
    if weights.size != int(action_horizon):
        raise ValueError(
            f"token {entry.get('token')} action weights size {weights.size} "
            f"!= horizon {action_horizon}"
        )
    precision = action_precision_from_weights(weights)
    behavior = np.asarray(entry["behavior"], dtype=np.float32).reshape(-1)
    if behavior.size != int(behavior_dim):
        padded = np.zeros(int(behavior_dim), dtype=np.float32)
        count = min(behavior.size, int(behavior_dim))
        padded[:count] = behavior[:count]
        behavior = padded
    return {
        "video_memory": torch.from_numpy(latents),
        "video_reliability": torch.from_numpy(reliability.astype(np.float32)),
        "video_variance": torch.from_numpy(variance.astype(np.float32)),
        "video_band_precision": torch.from_numpy(
            band_precision.astype(np.float32)
        ),
        "current_latent": torch.from_numpy(current),
        "target_latent": torch.from_numpy(target),
        "context": torch.from_numpy(context),
        "retime": torch.from_numpy(retime),
        "frame_confidence": torch.from_numpy(frame_confidence),
        "action_prior_norm": torch.from_numpy(
            np.asarray(entry["action_prior_norm"], dtype=np.float32)
        ),
        "action_anchor_norm": torch.from_numpy(
            np.asarray(entry["action_anchor_norm"], dtype=np.float32)
        ),
        "action_weights": torch.from_numpy(weights),
        "action_precision": torch.from_numpy(precision),
        "action_target_norm": torch.from_numpy(
            np.asarray(entry["action_target_norm"], dtype=np.float32)
        ),
        "behavior": torch.from_numpy(behavior),
        "active": torch.tensor(1.0, dtype=torch.float32),
        "token": str(entry.get("token", "")),
    }


class JointLatentInitDataset(torch.utils.data.Dataset):
    """Lazy dataset over joined video/action memory entries."""

    def __init__(
        self,
        entries: List[dict],
        *,
        latent_channels: int = LATENT_CHANNELS,
        latent_frames: int = LATENT_FRAMES,
        bands: int = 4,
        retime_frames: int = 9,
        action_horizon: int = ACTION_HORIZON,
        context_dim: int = CONTEXT_DIM,
        behavior_dim: int = BEHAVIOR_DIM,
    ) -> None:
        self.entries = list(entries)
        self.latent_channels = int(latent_channels)
        self.latent_frames = int(latent_frames)
        self.bands = int(bands)
        self.retime_frames = int(retime_frames)
        self.action_horizon = int(action_horizon)
        self.context_dim = int(context_dim)
        self.behavior_dim = int(behavior_dim)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, item: int) -> Dict[str, object]:
        return load_record_tensors(
            self.entries[item],
            latent_channels=self.latent_channels,
            latent_frames=self.latent_frames,
            bands=self.bands,
            retime_frames=self.retime_frames,
            action_horizon=self.action_horizon,
            context_dim=self.context_dim,
            behavior_dim=self.behavior_dim,
        )
