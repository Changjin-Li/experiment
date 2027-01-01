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


class _RouteCenterlineStore:
    """Token-keyed route centerline points and speed profiles."""

    def __init__(self, path: str) -> None:
        self.available = bool(path) and os.path.isfile(path)
        self.index: dict[str, int] = {}
        self.points = None
        self.speeds = None
        if not self.available:
            return
        payload = np.load(path, allow_pickle=True)
        tokens = [str(token) for token in payload["tokens"].tolist()]
        self.points = np.asarray(payload["points"])
        self.speeds = np.asarray(payload["speeds"])
        self.index = {token: row for row, token in enumerate(tokens)}

    def get(self, token: str):
        if not self.available:
            return None, None
        row = self.index.get(str(token))
        if row is None:
            return None, None
        return self.points[row], self.speeds[row]


class _RouteKeyStore:
    """Precomputed query route keys and familiarity diagnostics."""

    def __init__(self, path: str) -> None:
        self.available = bool(path) and os.path.isfile(path)
        self.index: dict[str, int] = {}
        self.keys = None
        self.familiarity = None
        self.mean_similarity = None
        if not self.available:
            return
        payload = np.load(path, allow_pickle=True)
        tokens = [str(token) for token in payload["tokens"].tolist()]
        self.keys = np.asarray(payload["keys"], dtype=np.float32)
        if "familiarity" in payload.files:
            self.familiarity = np.asarray(
                payload["familiarity"], dtype=np.float32
            )
        if "mean_similarity" in payload.files:
            self.mean_similarity = np.asarray(
                payload["mean_similarity"], dtype=np.float32
            )
        self.index = {token: row for row, token in enumerate(tokens)}

    def get(self, token: str):
        if not self.available:
            return None
        row = self.index.get(str(token))
        if row is None:
            return None
        return row

    def key(self, row: int):
        return self.keys[row]

    def familiarity_score(self, row: int) -> float:
        if self.familiarity is None:
            return 0.0
        return float(self.familiarity[row])


class _AgentFeatureStore:
    def __init__(self, path: str) -> None:
        self.available = bool(path) and os.path.isfile(path)
        self.index: dict[str, int] = {}
        self.features = None
        self.mask = None
        self.future_agents = None
        self.future_mask = None
        if not self.available:
            return
        payload = np.load(path, allow_pickle=True)
        tokens = [str(token) for token in payload["tokens"].tolist()]
        self.features = np.asarray(payload["agent_features"])
        self.mask = np.asarray(payload["agent_mask"])
        if "future_agents" in payload.files:
            self.future_agents = np.asarray(payload["future_agents"])
        if "future_mask" in payload.files:
            self.future_mask = np.asarray(payload["future_mask"])
        self.index = {token: row for row, token in enumerate(tokens)}

    def get(self, token: str):
        if not self.available:
            return None, None
        row = self.index.get(str(token))
        if row is None:
            return None, None
        return self.features[row], self.mask[row]

    def get_future(self, token: str):
        if (
            not self.available
            or self.future_agents is None
            or self.future_mask is None
        ):
            return None, None
        row = self.index.get(str(token))
        if row is None:
            return None, None
        return self.future_agents[row], self.future_mask[row]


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
        route_centerline_path: str = "",
        route_keys_path: str = "",
        base_actions_path: str = "",
        base_action_key: str = "baseline_norm",
        use_route_bev: bool = True,
        use_agents: bool = True,
        use_visual: bool = True,
        require_targets: bool = True,
        include_memory_latent: bool = True,
        include_video_target: bool = True,
        video_first_frame_only: bool = False,
    ) -> None:
        self.include_memory_latent = bool(include_memory_latent)
        self.include_video_target = bool(include_video_target)
        self.video_first_frame_only = bool(video_first_frame_only)
        self.records = list(records)
        self.cache_dir = os.path.abspath(cache_dir)
        self.base_actions = None
        self.base_action_rows = None
        if base_actions_path and os.path.isfile(base_actions_path):
            payload = np.load(base_actions_path, allow_pickle=True)
            base_tokens = [
                str(token) for token in payload["tokens"].tolist()
            ]
            base_index = {
                token: row for row, token in enumerate(base_tokens)
            }
            self.base_actions = np.asarray(
                payload[base_action_key], dtype=np.float32
            )
            self.base_action_rows = np.asarray(
                [
                    base_index.get(str(record.get("token", "")), -1)
                    for record in self.records
                ],
                dtype=np.int64,
            )
        target_path = os.path.join(self.cache_dir, "target_latents.npy")
        action_path = os.path.join(self.cache_dir, "action_target.npy")
        if os.path.isfile(target_path) and os.path.isfile(action_path):
            self.target_latents = np.load(target_path, mmap_mode="r")
            self.action_target = np.load(action_path, mmap_mode="r")
        elif bool(require_targets):
            raise FileNotFoundError(
                f"packed targets missing in {self.cache_dir}"
            )
        else:
            self.target_latents = None
            self.action_target = None
        self.memory_latents = np.load(
            os.path.join(self.cache_dir, "memory_latents.npy"), mmap_mode="r"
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
        self.memory_reliability = self._optional_array(
            "memory_reliability.npy"
        )
        self.memory_variance = self._optional_array(
            "memory_variance.npy"
        )
        self.memory_band_precision = self._optional_array(
            "memory_band_precision.npy"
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
        self.centerline_store = (
            _RouteCenterlineStore(route_centerline_path)
            if route_centerline_path
            else _RouteCenterlineStore("")
        )
        self.route_key_store = (
            _RouteKeyStore(route_keys_path)
            if route_keys_path
            else _RouteKeyStore("")
        )

    def _optional_array(self, name: str):
        path = os.path.join(self.cache_dir, name)
        if not os.path.isfile(path):
            return None
        return np.load(path, mmap_mode="r")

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
            "packed_index": torch.tensor(row, dtype=torch.long),
            "memory_index": torch.tensor(memory_index, dtype=torch.long),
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
        if self.include_memory_latent:
            sample["memory_latent"] = torch.from_numpy(
                np.array(
                    self.memory_latents[memory_index],
                    dtype=np.float32,
                    copy=True,
                )
            )
        if self.target_latents is not None and self.include_video_target:
            target_slice = self.target_latents[row]
            if self.video_first_frame_only:
                target_slice = target_slice[:, 0:1]
            sample["video_target"] = torch.from_numpy(
                np.array(target_slice, dtype=np.float32, copy=True)
            )
        if self.action_target is not None:
            sample["action_target"] = torch.from_numpy(
                np.array(self.action_target[row], dtype=np.float32, copy=True)
            )
        base_row = (
            int(self.base_action_rows[int(index)])
            if self.base_actions is not None
            else -1
        )
        if base_row >= 0:
            sample["base_action"] = torch.from_numpy(
                np.array(
                    self.base_actions[base_row],
                    dtype=np.float32,
                    copy=True,
                )
            )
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
                np.asarray(agent_mask, dtype=np.bool_)
            )
        future_agents, future_mask = self.agent_store.get_future(token)
        if future_agents is not None:
            sample["future_agents"] = torch.from_numpy(
                np.asarray(future_agents, dtype=np.float32)
            )
            sample["future_mask"] = torch.from_numpy(
                np.asarray(future_mask, dtype=np.bool_)
            )
        visual = self.visual_store.get(token)
        if visual is not None:
            sample["visual_features"] = torch.from_numpy(
                np.asarray(visual, dtype=np.float32)
            )
        route_points, route_speeds = self.centerline_store.get(token)
        if route_points is not None:
            sample["route_points"] = torch.from_numpy(
                np.asarray(route_points, dtype=np.float32)
            )
            sample["route_speeds"] = torch.from_numpy(
                np.asarray(route_speeds, dtype=np.float32)
            )
        route_row = self.route_key_store.get(token)
        if route_row is not None:
            sample["route_key"] = torch.from_numpy(
                self.route_key_store.key(route_row)
            )
            sample["familiarity"] = torch.tensor(
                self.route_key_store.familiarity_score(route_row),
                dtype=torch.float32,
            )
        for key, array in (
            ("memory_reliability", self.memory_reliability),
            ("memory_variance", self.memory_variance),
            ("memory_band_precision", self.memory_band_precision),
        ):
            if array is not None:
                sample[key] = torch.from_numpy(
                    np.array(
                        array[memory_index],
                        dtype=np.float32,
                        copy=True,
                    )
                )
        return sample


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
