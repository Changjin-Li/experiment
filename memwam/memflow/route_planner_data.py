"""Dataset utilities for the memory-route grounded trajectory planner."""

from __future__ import annotations

import json
import os
from typing import List

import numpy as np
import torch

from memwam.injection.action_memory import denormalize_action_poses


def _pad(values, size: int) -> np.ndarray:
    array = np.asarray(
        [0.0 if value is None else float(value) for value in (values or [])],
        dtype=np.float32,
    ).reshape(-1)
    if array.size == size:
        return array
    output = np.zeros(int(size), dtype=np.float32)
    count = min(int(size), array.size)
    output[:count] = array[:count]
    return output


def _load_sidecar_maps(path: str, key: str = "tokens") -> dict:
    with np.load(path, allow_pickle=True) as payload:
        tokens = [str(item) for item in payload[key].tolist()]
        arrays = {name: np.asarray(payload[name]) for name in payload.files if name != key}
    return {"index": {token: i for i, token in enumerate(tokens)}, "arrays": arrays}


class RoutePlannerDataset(torch.utils.data.Dataset):
    """Per-record planning inputs: frozen visual tokens, route candidates, context."""

    def __init__(
        self,
        records: List[dict],
        *,
        split: str = "trainval",
        visual_tokens: str = "",
        route_candidates: str = "",
        route_bev_sidecar: str = "",
        retrieval_sidecar: str = "",
        packed_cache: str = "",
        centerline_points: int = 81,
        latent_channels: int = 48,
    ) -> None:
        self.records = list(records)
        self.split = str(split)
        self.centerline_points = int(centerline_points)
        self.latent_channels = int(latent_channels)
        self.visual = (
            np.load(visual_tokens, mmap_mode="r") if visual_tokens else None
        )
        self.candidates = (
            _load_sidecar_maps(route_candidates) if route_candidates else {}
        )
        self.route_bev = (
            _load_sidecar_maps(route_bev_sidecar) if route_bev_sidecar else {}
        )
        self.retrieval = (
            _load_sidecar_maps(retrieval_sidecar) if retrieval_sidecar else {}
        )
        self.target_physical = None
        self.target_norm = None
        self.prior = None
        self.prior_weights = None
        self.quality = None
        self.context = None
        self.proprio = None
        self.packed_rows = None
        if self.split == "trainval":
            cache = os.path.abspath(packed_cache)
            self.packed_rows = np.asarray(
                [
                    int(record.get("packed_index", index))
                    for index, record in enumerate(self.records)
                ],
                dtype=np.int64,
            )
            target = np.load(
                os.path.join(cache, "action_target.npy"), mmap_mode="r"
            )
            self.target_norm = np.asarray(target[self.packed_rows], dtype=np.float32)
            self.target_physical = denormalize_action_poses(self.target_norm)
            self.prior = np.load(
                os.path.join(cache, "action_prior.npy"), mmap_mode="r"
            )
            self.prior_weights = np.load(
                os.path.join(cache, "action_prior_weights.npy"), mmap_mode="r"
            )
            self.quality = np.load(
                os.path.join(cache, "action_quality.npy"), mmap_mode="r"
            )
            self.context = np.load(
                os.path.join(cache, "context.npy"), mmap_mode="r"
            )
            self.proprio = np.load(
                os.path.join(cache, "proprio.npy"), mmap_mode="r"
            )
        else:
            count = len(self.records)
            self.prior = np.stack(
                [
                    np.asarray(
                        record["action_prior_norm"], dtype=np.float32
                    ).reshape(8, 3)
                    for record in self.records
                ],
                axis=0,
            )
            self.prior_weights = np.stack(
                [
                    _pad(record.get("action_prior_weights"), 8)
                    for record in self.records
                ],
                axis=0,
            )
            self.quality = np.asarray(
                [
                    float(record.get("action_quality", 1.0))
                    for record in self.records
                ],
                dtype=np.float32,
            )
            self.context = np.stack(
                [
                    _pad(record.get("context"), 9)
                    for record in self.records
                ],
                axis=0,
            )
            self.proprio = np.stack(
                [
                    _pad(record.get("proprio"), 8)
                    for record in self.records
                ],
                axis=0,
            )
            self.target_norm = np.zeros((count, 8, 3), dtype=np.float32)
            self.target_physical = np.zeros((count, 8, 3), dtype=np.float32)
        self.visual_order = [
            int(record.get("visual_index", record.get("packed_index", index)))
            for index, record in enumerate(self.records)
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        token = str(record.get("token", ""))
        visual_index = int(self.visual_order[index])
        visual = np.asarray(self.visual[visual_index], dtype=np.float32)
        candidate_index = self.candidates["index"].get(token)
        cand_arrays = self.candidates["arrays"]
        candidate_count = int(cand_arrays["valid"].shape[1])
        if candidate_index is None:
            points = np.zeros(
                (candidate_count, self.centerline_points, 2), dtype=np.float32
            )
            speeds = np.zeros(
                (candidate_count, self.centerline_points), dtype=np.float32
            )
            sigmas = np.zeros(
                (candidate_count, self.centerline_points), dtype=np.float32
            )
            cand_features = np.zeros((candidate_count, 8), dtype=np.float32)
            cand_valid = np.zeros((candidate_count,), dtype=bool)
        else:
            points = np.nan_to_num(
                np.asarray(
                    cand_arrays["points"][candidate_index], dtype=np.float32
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            speeds = np.nan_to_num(
                np.asarray(
                    cand_arrays["speeds"][candidate_index], dtype=np.float32
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            sigmas = np.nan_to_num(
                np.asarray(
                    cand_arrays["sigmas"][candidate_index], dtype=np.float32
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            cand_features = np.nan_to_num(
                np.asarray(
                    cand_arrays["features"][candidate_index], dtype=np.float32
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            cand_valid = np.asarray(
                cand_arrays["valid"][candidate_index], dtype=bool
            )
            finite_candidates = np.isfinite(
                cand_arrays["points"][candidate_index]
            ).all(axis=(1, 2))
            cand_valid = cand_valid & finite_candidates
        bev_index = self.route_bev.get("index", {}).get(token)
        if bev_index is None:
            route_bev = np.zeros((8, 32, 32), dtype=np.float32)
        else:
            route_bev = np.nan_to_num(
                np.asarray(
                    self.route_bev["arrays"]["route_bev"][bev_index],
                    dtype=np.float32,
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        retrieval_index = self.retrieval.get("index", {}).get(token)
        retrieval_arrays = self.retrieval.get("arrays", {})
        if retrieval_index is None:
            action_modes = np.zeros((4, 8, 3), dtype=np.float32)
            action_weights = np.zeros((4,), dtype=np.float32)
            retrieval_candidates = np.zeros((4, 8), dtype=np.float32)
            static_features = np.zeros((32,), dtype=np.float32)
            behavior_features = np.zeros((20,), dtype=np.float32)
        else:
            action_modes = np.asarray(
                retrieval_arrays["action_modes"][retrieval_index], dtype=np.float32
            )
            action_weights = np.asarray(
                retrieval_arrays["action_mode_weights"][retrieval_index],
                dtype=np.float32,
            )
            retrieval_candidates = np.asarray(
                retrieval_arrays["candidate_features"][retrieval_index],
                dtype=np.float32,
            )
            static_features = np.asarray(
                retrieval_arrays["static_features"][retrieval_index],
                dtype=np.float32,
            )
            behavior_features = np.asarray(
                retrieval_arrays["behavior_features"][retrieval_index],
                dtype=np.float32,
            )
        prior = (
            np.array(self.prior[index], dtype=np.float32)
            if self.split != "trainval"
            else np.array(self.prior[int(self.packed_rows[index])], dtype=np.float32)
        )
        prior_weights = (
            np.array(self.prior_weights[index], dtype=np.float32)
            if self.split != "trainval"
            else np.array(
                self.prior_weights[int(self.packed_rows[index])], dtype=np.float32
            )
        )
        context = (
            np.array(self.context[index], dtype=np.float32)
            if self.split != "trainval"
            else np.array(
                self.context[int(self.packed_rows[index])], dtype=np.float32
            )
        )
        proprio = (
            np.array(self.proprio[index], dtype=np.float32)
            if self.split != "trainval"
            else np.array(
                self.proprio[int(self.packed_rows[index])], dtype=np.float32
            )
        )
        return {
            "token": token,
            "visual": torch.from_numpy(np.nan_to_num(visual, nan=0.0)),
            "points": torch.from_numpy(points),
            "speeds": torch.from_numpy(speeds),
            "sigmas": torch.from_numpy(sigmas),
            "cand_features": torch.from_numpy(cand_features),
            "cand_valid": torch.from_numpy(cand_valid),
            "route_bev": torch.from_numpy(route_bev),
            "action_modes": torch.from_numpy(action_modes),
            "action_mode_weights": torch.from_numpy(action_weights),
            "retrieval_candidates": torch.from_numpy(retrieval_candidates),
            "static_features": torch.from_numpy(static_features),
            "behavior_features": torch.from_numpy(behavior_features),
            "prior": torch.from_numpy(prior),
            "prior_weights": torch.from_numpy(prior_weights),
            "quality": torch.tensor(
                float(
                    self.quality[index]
                    if self.split != "trainval"
                    else self.quality[int(self.packed_rows[index])]
                ),
                dtype=torch.float32,
            ),
            "context": torch.from_numpy(context),
            "proprio": torch.from_numpy(proprio),
            "target_physical": torch.from_numpy(
                np.nan_to_num(
                    np.array(self.target_physical[index], dtype=np.float32)
                )
            ),
            "target_norm": torch.from_numpy(
                np.nan_to_num(
                    np.array(self.target_norm[index], dtype=np.float32)
                )
            ),
        }


def split_planner_records(records: List[dict], val_fraction: float, seed: int):
    """Log-disjoint split identical to the memflow training split."""
    if float(val_fraction) <= 0.0 or len(records) < 2:
        return list(records), []
    logs = sorted({str(r.get("log", r.get("token", ""))) for r in records})
    rng = np.random.default_rng(int(seed))
    rng.shuffle(logs)
    val_count = max(1, int(round(len(logs) * float(val_fraction))))
    if val_count >= len(logs):
        val_count = len(logs) - 1
    val_logs = set(logs[:val_count])
    train = [r for r in records if str(r.get("log", "")) not in val_logs]
    val = [r for r in records if str(r.get("log", "")) in val_logs]
    if not train:
        return list(records), []
    return train, val


def load_planner_records(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        return list(payload.get("records", []))
    return list(payload)
