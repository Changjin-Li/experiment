"""Dataset utilities for MAC-Flow joint video-action latent flow prior."""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import torch

from memwam.memory3d.posterior import (
    derive_variance_from_reliability,
    spectral_precision_summary,
)


def _pad_last(array: np.ndarray, size: int) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32).reshape(-1)
    if values.size == size:
        return values
    if values.size > size:
        return values[:size]
    padded = np.zeros(size, dtype=np.float32)
    padded[: values.size] = values
    return padded


def _pad_poses(array: np.ndarray, horizon: int, dim: int = 3) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(-1, dim)
    if values.shape == (horizon, dim):
        return values
    output = np.zeros((horizon, dim), dtype=np.float32)
    rows = min(horizon, values.shape[0])
    output[:rows] = values[:rows, :dim]
    return output


def _pad_weights(array: np.ndarray, horizon: int) -> np.ndarray:
    return _pad_last(array, horizon)


def _latent_confidence(values, latent_frames: int) -> np.ndarray:
    raw = np.asarray(
        [np.nan if value is None else float(value) for value in (values or [])],
        dtype=np.float64,
    )
    if raw.size == 0 or not np.any(np.isfinite(raw)):
        return np.ones(int(latent_frames), dtype=np.float32)
    valid = np.isfinite(raw)
    positions = np.linspace(0.0, float(raw.size - 1), int(latent_frames))
    sampled = np.interp(positions, np.flatnonzero(valid), raw[valid])
    return np.clip(sampled, 0.0, 1.0).astype(np.float32)


def _retime_schedule(values, retime_frames: int) -> np.ndarray:
    raw = np.asarray(
        [float(value) for value in (values or [])], dtype=np.float32
    ).reshape(-1)
    if raw.size == 0:
        return np.linspace(0.0, float(retime_frames - 1), retime_frames).astype(
            np.float32
        )
    if raw.size < retime_frames:
        padded = np.empty(retime_frames, dtype=np.float32)
        padded[: raw.size] = raw
        padded[raw.size :] = raw[-1]
        return padded
    return raw[:retime_frames]


def load_clip_posterior(
    path: str,
    bands: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        latents = np.asarray(data["latents"], dtype=np.float32)
        reliability = (
            np.asarray(data["reliability"], dtype=np.float32)
            if "reliability" in data.files
            else np.ones(latents.shape[1:], dtype=np.float32)
        )
        variance = (
            np.asarray(data["variance"], dtype=np.float32)
            if "variance" in data.files
            else derive_variance_from_reliability(reliability)
        )
        band_precision = (
            np.asarray(data["band_precision"], dtype=np.float32)
            if "band_precision" in data.files
            else spectral_precision_summary(latents, reliability, bands=int(bands))[0]
        )
    return latents, reliability, variance, band_precision


def load_joint_record(
    record: dict,
    *,
    latent_channels: int = 48,
    latent_frames: int = 3,
    action_horizon: int = 8,
    action_dim: int = 3,
    bands: int = 4,
    context_dim: int = 9,
    proprio_dim: int = 8,
    retime_frames: int = 9,
) -> Dict[str, object]:
    latents = np.asarray(
        np.load(record["target_latent"])["latents"], dtype=np.float32
    )
    if latents.shape[0] != int(latent_channels) or latents.shape[1] != int(latent_frames):
        raise ValueError(
            f"target latent shape {latents.shape} incompatible with "
            f"({latent_channels},{latent_frames})"
        )
    memory, reliability, variance, band_precision = load_clip_posterior(
        record["memory_latent"], bands=int(bands)
    )
    if memory.shape != latents.shape:
        raise ValueError(
            f"memory shape {memory.shape} != target shape {latents.shape}"
        )
    current = latents[:, 0:1].copy()
    target_action = _pad_poses(
        record["action_target_norm"], int(action_horizon), int(action_dim)
    )
    action_prior = _pad_poses(
        record.get("action_prior_norm", target_action),
        int(action_horizon),
        int(action_dim),
    )
    action_weights = _pad_weights(
        record.get("action_prior_weights", np.ones(int(action_horizon))),
        int(action_horizon),
    )
    action_quality = float(record.get("action_quality", 1.0))
    context = _pad_last(record.get("context") or [], int(context_dim))
    proprio = _pad_last(
        record.get("proprio") or [], int(proprio_dim)
    )
    retime = _retime_schedule(record.get("retime"), int(retime_frames))
    frame_confidence = _latent_confidence(
        record.get("frame_confidence"), latent_frames
    )
    return {
        "video_target": torch.from_numpy(latents),
        "memory_latent": torch.from_numpy(memory),
        "memory_reliability": torch.from_numpy(
            np.clip(reliability, 0.0, 1.0).astype(np.float32)
        ),
        "memory_variance": torch.from_numpy(
            np.maximum(variance, 1e-4).astype(np.float32)
        ),
        "memory_band_precision": torch.from_numpy(
            np.clip(band_precision, 0.0, 1.0).astype(np.float32)
        ),
        "current_latent": torch.from_numpy(current),
        "action_target": torch.from_numpy(target_action),
        "action_prior_norm": torch.from_numpy(action_prior),
        "action_prior_weights": torch.from_numpy(action_weights),
        "action_quality": torch.tensor(action_quality, dtype=torch.float32),
        "context": torch.from_numpy(context),
        "proprio": torch.from_numpy(proprio),
        "retime": torch.from_numpy(retime),
        "frame_confidence": torch.from_numpy(frame_confidence),
        "token": str(record.get("token", "")),
        "log": str(record.get("log", "")),
    }


class MemFlowDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records: List[dict],
        *,
        latent_channels: int = 48,
        latent_frames: int = 3,
        action_horizon: int = 8,
        action_dim: int = 3,
        bands: int = 4,
        context_dim: int = 9,
        proprio_dim: int = 8,
        retime_frames: int = 9,
    ) -> None:
        self.records = list(records)
        self.kwargs = {
            "latent_channels": int(latent_channels),
            "latent_frames": int(latent_frames),
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "bands": int(bands),
            "context_dim": int(context_dim),
            "proprio_dim": int(proprio_dim),
            "retime_frames": int(retime_frames),
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        return load_joint_record(self.records[index], **self.kwargs)


def load_records(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        return list(payload.get("records", []))
    return list(payload)


def split_records(
    records: List[dict], val_fraction: float, seed: int
) -> tuple[List[dict], List[dict]]:
    import numpy as np

    if float(val_fraction) <= 0.0 or len(records) < 2:
        return list(records), []
    logs = sorted({str(record.get("log", record.get("token", ""))) for record in records})
    rng = np.random.default_rng(int(seed))
    rng.shuffle(logs)
    val_count = max(1, int(round(len(logs) * float(val_fraction))))
    if val_count >= len(logs):
        val_count = len(logs) - 1
    val_logs = set(logs[:val_count])
    train = [record for record in records if str(record.get("log", "")) not in val_logs]
    val = [record for record in records if str(record.get("log", "")) in val_logs]
    if not train:
        return list(records), []
    return train, val


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
