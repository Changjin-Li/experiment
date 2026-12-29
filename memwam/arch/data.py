"""Packed video-action dataset and log-disjoint splits for MemWAM."""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import torch


def load_meta(cache_dir: str) -> dict:
    with open(
        os.path.join(os.path.abspath(cache_dir), "meta.json"),
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def split_records_by_log(
    records: List[dict],
    val_fraction: float,
    seed: int,
) -> tuple[List[dict], List[dict]]:
    """Split records by log so train/validation have disjoint logs."""
    logs = sorted({str(record.get("log", record.get("token", ""))) for record in records})
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(logs))
    val_count = max(1, int(round(float(val_fraction) * len(logs))))
    if float(val_fraction) <= 0.0:
        val_count = 0
    val_logs = {logs[index] for index in order[:val_count]}
    train_records = []
    val_records = []
    for record in records:
        log = str(record.get("log", record.get("token", "")))
        if log in val_logs:
            val_records.append(record)
        else:
            train_records.append(record)
    return train_records, val_records


class _TokenFeatureStore:
    """Lazy token-keyed wrapper around packed numpy/npz scene features."""

    def __init__(self, path: str, key: str) -> None:
        self.available = bool(path) and os.path.isfile(path)
        self.index: dict[str, int] = {}
        self.values = None
        if not self.available:
            return
        if path.endswith(".npz"):
            payload = np.load(path, allow_pickle=True)
            tokens = [str(token) for token in payload["tokens"].tolist()]
            self.values = np.asarray(payload[key])
        else:
            raise ValueError(
                f"unsupported scene feature file for MemWAM: {path}"
            )
        self.index = {token: row for row, token in enumerate(tokens)}

    def get(self, token: str):
        if not self.available:
            return None
        row = self.index.get(str(token))
        if row is None:
            return None
        return self.values[row]


class _AgentFeatureStore:
    def __init__(self, path: str) -> None:
        self.available = bool(path) and os.path.isfile(path)
        self.index: dict[str, int] = {}
        self.features = None
        self.mask = None
        if not self.available:
            return
        payload = np.load(path, allow_pickle=True)
        tokens = [str(token) for token in payload["tokens"].tolist()]
        self.features = np.asarray(payload["agent_features"])
        self.mask = np.asarray(payload["agent_mask"])
        self.index = {token: row for row, token in enumerate(tokens)}

    def get(self, token: str):
        if not self.available:
            return None, None
        row = self.index.get(str(token))
        if row is None:
            return None, None
        return self.features[row], self.mask[row]


class MemWAMPackedDataset(torch.utils.data.Dataset):
    """Dataset of video latents, actions, static memory and scene inputs."""

    def __init__(
        self,
        records: List[dict],
        cache_dir: str,
        *,
        route_bev_path: str = "",
        agent_tokens_path: str = "",
        visual_features_path: str = "",
        use_route_bev: bool = True,
        use_agents: bool = True,
        use_visual: bool = True,
    ) -> None:
        self.records = list(records)
        self.cache_dir = os.path.abspath(cache_dir)
        self.target_latents = np.load(
            os.path.join(self.cache_dir, "target_latents.npy"), mmap_mode="r"
        )
        self.memory_latents = np.load(
            os.path.join(self.cache_dir, "memory_latents.npy"), mmap_mode="r"
        )
        self.action_target = np.load(
            os.path.join(self.cache_dir, "action_target.npy"), mmap_mode="r"
        )
        self.action_prior = np.load(
            os.path.join(self.cache_dir, "action_prior.npy"), mmap_mode="r"
        )
        self.action_prior_weights = np.load(
            os.path.join(self.cache_dir, "action_prior_weights.npy"),
            mmap_mode="r",
        )
        self.context = np.load(
            os.path.join(self.cache_dir, "context.npy"), mmap_mode="r"
        )
        self.proprio = np.load(
            os.path.join(self.cache_dir, "proprio.npy"), mmap_mode="r"
        )
        self.action_quality = np.load(
            os.path.join(self.cache_dir, "action_quality.npy"), mmap_mode="r"
        )
        self.route_store = (
            _TokenFeatureStore(route_bev_path, "route_bev")
            if bool(use_route_bev) and route_bev_path
            else _TokenFeatureStore("", "route_bev")
        )
        self.agent_store = (
            _AgentFeatureStore(agent_tokens_path)
            if bool(use_agents) and agent_tokens_path
            else _AgentFeatureStore("")
        )
        self.visual_store = (
            _TokenFeatureStore(visual_features_path, "features")
            if bool(use_visual) and visual_features_path
            else _TokenFeatureStore("", "features")
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        record = self.records[int(index)]
        row = int(record["packed_index"])
        memory_index = int(record["memory_index"])
        token = str(record.get("token", ""))
        sample: Dict[str, torch.Tensor | str] = {
            "token": token,
            "log": str(record.get("log", "")),
            "memory_index": torch.tensor(memory_index, dtype=torch.long),
            "video_target": torch.from_numpy(
                np.array(self.target_latents[row], dtype=np.float32, copy=True)
            ),
            "memory_latent": torch.from_numpy(
                np.array(
                    self.memory_latents[memory_index],
                    dtype=np.float32,
                    copy=True,
                )
            ),
            "action_target": torch.from_numpy(
                np.array(self.action_target[row], dtype=np.float32, copy=True)
            ),
            "action_prior": torch.from_numpy(
                np.array(self.action_prior[row], dtype=np.float32, copy=True)
            ),
            "action_prior_weights": torch.from_numpy(
                np.array(
                    self.action_prior_weights[row],
                    dtype=np.float32,
                    copy=True,
                )
            ),
            "context": torch.from_numpy(
                np.array(self.context[row], dtype=np.float32, copy=True)
            ),
            "proprio": torch.from_numpy(
                np.array(self.proprio[row], dtype=np.float32, copy=True)
            ),
            "action_quality": torch.tensor(
                float(self.action_quality[row]), dtype=torch.float32
            ),
        }
        route = self.route_store.get(token)
        if route is not None:
            sample["route_bev"] = torch.from_numpy(
                np.asarray(route, dtype=np.float32)
            )
        agent_features, agent_mask = self.agent_store.get(token)
        if agent_features is not None:
            sample["agent_features"] = torch.from_numpy(
                np.asarray(agent_features, dtype=np.float32)
            )
            sample["agent_mask"] = torch.from_numpy(
                np.asarray(agent_mask, dtype=torch.bool)
            )
        visual = self.visual_store.get(token)
        if visual is not None:
            sample["visual_features"] = torch.from_numpy(
                np.asarray(visual, dtype=np.float32)
            )
        return sample


def bank_exclusion_keys(
    bank_records,
    query_tokens: list[str],
    query_logs: list[str],
) -> list[str]:
    """Use log when available, otherwise unique token, for leakage masking."""
    bank_keys = []
    for row in bank_records:
        record = dict(row) if not isinstance(row, dict) else row
        log = str(record.get("log", ""))
        token = str(record.get("token", ""))
        bank_keys.append(log if log else token)
    return bank_keys


def build_bank_mask(
    bank_records,
    query_tokens: list[str],
    query_logs: list[str],
    device: torch.device,
) -> torch.Tensor | None:
    if bank_records is None or len(bank_records) == 0:
        return None
    bank_keys = bank_exclusion_keys(bank_records, query_tokens, query_logs)
    query_keys = [
        log if log else token
        for token, log in zip(query_tokens, query_logs)
    ]
    mask = torch.tensor(
        [
            [bank_key != query_key for bank_key in bank_keys]
            for query_key in query_keys
        ],
        device=device,
        dtype=torch.bool,
    )
    return mask


def move_batch(batch: dict, device: torch.device) -> dict:
    output = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            output[key] = value.to(device)
        elif isinstance(value, list):
            output[key] = value
        else:
            output[key] = value
    return output
