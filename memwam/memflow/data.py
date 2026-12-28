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
from memwam.memflow.retrieval_posterior import (
    ACTION_MODE_COUNT,
    BEHAVIOR_FEATURE_DIM,
    CANDIDATE_FEATURE_DIM,
    RETRIEVAL_CANDIDATE_COUNT,
    STATIC_FEATURE_DIM,
)
from memwam.memflow.route_geometry import (
    ROUTE_BEV_CHANNELS,
    ROUTE_BEV_HEIGHT,
    ROUTE_BEV_WIDTH,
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


def load_retrieval_sidecar(path: str) -> Dict[str, np.ndarray]:
    if not path:
        return {}
    with np.load(path, allow_pickle=True) as payload:
        tokens = [str(item) for item in payload["tokens"].tolist()]
        return {
            "index": {token: i for i, token in enumerate(tokens)},
            "action_modes": np.asarray(payload["action_modes"], dtype=np.float32),
            "action_mode_weights": np.asarray(
                payload["action_mode_weights"], dtype=np.float32
            ),
            "candidate_features": np.asarray(
                payload["candidate_features"], dtype=np.float32
            ),
            "static_features": np.asarray(
                payload["static_features"], dtype=np.float32
            ),
            "behavior_features": np.asarray(
                payload["behavior_features"], dtype=np.float32
            ),
        }


def retrieval_fields(
    sidecar: Dict[str, np.ndarray], token: str
) -> Dict[str, torch.Tensor]:
    if not sidecar:
        return {}
    index = sidecar["index"].get(str(token))
    if index is None:
        return {
            "action_modes": torch.zeros(ACTION_MODE_COUNT, 8, 3),
            "action_mode_weights": torch.zeros(ACTION_MODE_COUNT),
            "candidate_features": torch.zeros(
                RETRIEVAL_CANDIDATE_COUNT, CANDIDATE_FEATURE_DIM
            ),
            "static_features": torch.zeros(STATIC_FEATURE_DIM),
            "behavior_features": torch.zeros(BEHAVIOR_FEATURE_DIM),
        }
    return {
        "action_modes": torch.from_numpy(
            np.array(sidecar["action_modes"][index], dtype=np.float32)
        ),
        "action_mode_weights": torch.from_numpy(
            np.array(sidecar["action_mode_weights"][index], dtype=np.float32)
        ),
        "candidate_features": torch.from_numpy(
            np.array(sidecar["candidate_features"][index], dtype=np.float32)
        ),
        "static_features": torch.from_numpy(
            np.array(sidecar["static_features"][index], dtype=np.float32)
        ),
        "behavior_features": torch.from_numpy(
            np.array(sidecar["behavior_features"][index], dtype=np.float32)
        ),
    }


def load_route_sidecar(path: str) -> Dict[str, np.ndarray]:
    if not path:
        return {}
    with np.load(path, allow_pickle=True) as payload:
        tokens = [str(item) for item in payload["tokens"].tolist()]
        return {
            "index": {token: i for i, token in enumerate(tokens)},
            "route_bev": np.asarray(payload["route_bev"], dtype=np.float16),
        }


def route_fields(
    sidecar: Dict[str, np.ndarray], token: str
) -> Dict[str, torch.Tensor]:
    if not sidecar:
        return {}
    index = sidecar["index"].get(str(token))
    if index is None:
        return {
            "route_bev": torch.zeros(
                ROUTE_BEV_CHANNELS, ROUTE_BEV_HEIGHT, ROUTE_BEV_WIDTH
            )
        }
    return {
        "route_bev": torch.from_numpy(
            np.asarray(sidecar["route_bev"][index], dtype=np.float32)
        )
    }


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


def load_packed_records(cache_dir: str) -> List[dict]:
    meta_path = os.path.join(os.path.abspath(cache_dir), "meta.json")
    with open(meta_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = []
    for index, record in enumerate(payload.get("records", [])):
        entry = dict(record)
        entry.setdefault("packed_index", index)
        records.append(entry)
    return records


class PackedMemFlowDataset(torch.utils.data.Dataset):
    """Read packed local memmaps with the same interface as ``MemFlowDataset``."""

    def __init__(
        self,
        records: List[dict],
        cache_dir: str,
        *,
        latent_channels: int = 48,
        latent_frames: int = 3,
        action_horizon: int = 8,
        action_dim: int = 3,
        bands: int = 4,
        context_dim: int = 9,
        proprio_dim: int = 8,
        retime_frames: int = 9,
        retrieval_sidecar: str = "",
        route_sidecar: str = "",
        action_prior_sidecar: str = "",
    ) -> None:
        self.records = list(records)
        self.cache_dir = os.path.abspath(cache_dir)
        self.retrieval_sidecar = load_retrieval_sidecar(retrieval_sidecar)
        self.route_sidecar = load_route_sidecar(route_sidecar)
        self.action_prior_sidecar = None
        if action_prior_sidecar:
            payload = np.load(action_prior_sidecar, allow_pickle=True)
            sidecar_tokens = [str(token) for token in payload["tokens"].tolist()]
            sidecar_index = {
                token: index for index, token in enumerate(sidecar_tokens)
            }
            weights = np.asarray(
                payload.get("prior_weights", np.ones((len(sidecar_tokens), action_horizon))),
                dtype=np.float32,
            )
            self.action_prior_sidecar = {
                "index": sidecar_index,
                "prior": np.asarray(payload["prior_norm"], dtype=np.float32),
                "weights": weights,
            }
        meta_path = os.path.join(self.cache_dir, "meta.json")
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        dims = meta.get("dims", {})
        expected = {
            "latent_channels": int(latent_channels),
            "latent_frames": int(latent_frames),
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "bands": int(bands),
            "context_dim": int(context_dim),
            "proprio_dim": int(proprio_dim),
            "retime_frames": int(retime_frames),
        }
        for key, value in expected.items():
            if key in dims and int(dims[key]) != value:
                raise ValueError(
                    f"packed cache dim {key}={dims[key]} != requested {value}"
                )
        names = (
            "target_latents",
            "memory_latents",
            "memory_reliability",
            "memory_variance",
            "memory_band_precision",
            "action_target",
            "action_prior",
            "action_prior_weights",
            "action_quality",
            "context",
            "proprio",
            "retime",
            "frame_confidence",
        )
        arrays = {}
        for name in names:
            path = os.path.join(self.cache_dir, f"{name}.npy")
            arrays[name] = np.load(path, mmap_mode="r")
        self.target_latents = arrays["target_latents"]
        self.memory_latents = arrays["memory_latents"]
        self.memory_reliability = arrays["memory_reliability"]
        self.memory_variance = arrays["memory_variance"]
        self.memory_band_precision = arrays["memory_band_precision"]
        self.action_target = arrays["action_target"]
        self.action_prior = arrays["action_prior"]
        self.action_prior_weights = arrays["action_prior_weights"]
        self.action_quality = arrays["action_quality"]
        self.context = arrays["context"]
        self.proprio = arrays["proprio"]
        self.retime = arrays["retime"]
        self.frame_confidence = arrays["frame_confidence"]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        row = int(record.get("packed_index", index))
        memory_row = int(record["memory_index"])
        latents = np.array(self.target_latents[row], dtype=np.float32)
        memory = np.array(self.memory_latents[memory_row], dtype=np.float32)
        if latents.shape != memory.shape:
            raise ValueError(
                f"packed target {latents.shape} != memory {memory.shape}"
            )
        action_prior = np.array(self.action_prior[row], dtype=np.float32)
        action_prior_weights = np.array(
            self.action_prior_weights[row], dtype=np.float32
        )
        if self.action_prior_sidecar is not None:
            token = str(record.get("token", ""))
            sidecar_row = self.action_prior_sidecar["index"].get(token)
            if sidecar_row is not None:
                action_prior = self.action_prior_sidecar["prior"][sidecar_row]
                action_prior_weights = self.action_prior_sidecar["weights"][
                    sidecar_row
                ]
        return {
            "video_target": torch.from_numpy(latents),
            "memory_latent": torch.from_numpy(memory),
            "memory_reliability": torch.from_numpy(
                np.clip(
                    np.array(self.memory_reliability[memory_row], dtype=np.float32),
                    0.0,
                    1.0,
                )
            ),
            "memory_variance": torch.from_numpy(
                np.maximum(
                    np.array(self.memory_variance[memory_row], dtype=np.float32),
                    1e-4,
                )
            ),
            "memory_band_precision": torch.from_numpy(
                np.clip(
                    np.array(
                        self.memory_band_precision[memory_row], dtype=np.float32
                    ),
                    0.0,
                    1.0,
                )
            ),
            "current_latent": torch.from_numpy(latents[:, 0:1].copy()),
            "action_target": torch.from_numpy(
                np.array(self.action_target[row], dtype=np.float32)
            ),
            "action_prior_norm": torch.from_numpy(action_prior),
            "action_prior_weights": torch.from_numpy(action_prior_weights),
            "action_quality": torch.tensor(
                float(self.action_quality[row]), dtype=torch.float32
            ),
            "context": torch.from_numpy(
                np.array(self.context[row], dtype=np.float32)
            ),
            "proprio": torch.from_numpy(
                np.array(self.proprio[row], dtype=np.float32)
            ),
            "retime": torch.from_numpy(
                np.array(self.retime[row], dtype=np.float32)
            ),
            "frame_confidence": torch.from_numpy(
                np.array(self.frame_confidence[row], dtype=np.float32)
            ),
            "token": str(record.get("token", "")),
            "log": str(record.get("log", "")),
            **retrieval_fields(
                self.retrieval_sidecar, str(record.get("token", ""))
            ),
            **route_fields(self.route_sidecar, str(record.get("token", ""))),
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
        retrieval_sidecar: str = "",
        route_sidecar: str = "",
        action_prior_sidecar: str = "",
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
        self.retrieval_sidecar = load_retrieval_sidecar(retrieval_sidecar)
        self.route_sidecar = load_route_sidecar(route_sidecar)
        self.action_prior_sidecar = None
        if action_prior_sidecar:
            payload = np.load(action_prior_sidecar, allow_pickle=True)
            sidecar_tokens = [str(token) for token in payload["tokens"].tolist()]
            self.action_prior_sidecar = {
                "index": {
                    token: index for index, token in enumerate(sidecar_tokens)
                },
                "prior": np.asarray(payload["prior_norm"], dtype=np.float32),
                "weights": np.asarray(
                    payload.get(
                        "prior_weights",
                        np.ones((len(sidecar_tokens), action_horizon)),
                    ),
                    dtype=np.float32,
                ),
            }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        item = load_joint_record(record, **self.kwargs)
        if self.retrieval_sidecar:
            item.update(
                retrieval_fields(
                    self.retrieval_sidecar, str(record.get("token", ""))
                )
            )
        if self.route_sidecar:
            item.update(route_fields(self.route_sidecar, str(record.get("token", ""))))
        if self.action_prior_sidecar is not None:
            sidecar_row = self.action_prior_sidecar["index"].get(
                str(record.get("token", ""))
            )
            if sidecar_row is not None:
                item["action_prior_norm"] = torch.from_numpy(
                    self.action_prior_sidecar["prior"][sidecar_row]
                )
                item["action_prior_weights"] = torch.from_numpy(
                    self.action_prior_sidecar["weights"][sidecar_row]
                )
        return item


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
