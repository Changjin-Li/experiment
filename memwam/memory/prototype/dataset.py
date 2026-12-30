"""Datasets for static-structure and strategy prototype memory building."""

from __future__ import annotations

import os

import numpy as np
import torch


class PrototypeDataset(torch.utils.data.Dataset):
    """Indexed access to route/static/action tensors for prototype building."""

    def __init__(
        self,
        records: list[dict],
        cache_dir: str,
        *,
        route_bev_path: str,
        agent_tokens_path: str = "",
        visual_features_path: str = "",
        mode: str = "static",
    ) -> None:
        self.records = list(records)
        self.mode = str(mode)
        self.cache_dir = os.path.abspath(cache_dir)
        route = np.load(route_bev_path, allow_pickle=True)
        route_tokens = [str(t) for t in route["tokens"].tolist()]
        self.route_index = {
            token: row for row, token in enumerate(route_tokens)
        }
        self.route = np.asarray(route["route_bev"])
        self.route_rows = np.asarray(
            [self.route_index[str(r["token"])] for r in self.records],
            dtype=np.int64,
        )
        self.memory_indices = np.asarray(
            [int(r["memory_index"]) for r in self.records], dtype=np.int64
        )
        self.packed_rows = np.asarray(
            [int(r["packed_index"]) for r in self.records], dtype=np.int64
        )
        self.memory_latents = None
        self.action_target = None
        self.proprio = None
        self.context = None
        self.agent_features = None
        self.agent_mask = None
        self.agent_rows = None
        self.visual_features = None
        self.visual_rows = None
        if self.mode == "static":
            self.memory_latents = np.load(
                os.path.join(self.cache_dir, "memory_latents.npy"),
                mmap_mode="r",
            )
        else:
            self.action_target = np.load(
                os.path.join(self.cache_dir, "action_target.npy"),
                mmap_mode="r",
            )
            self.proprio = np.load(
                os.path.join(self.cache_dir, "proprio.npy"),
                mmap_mode="r",
            )
            self.context = np.load(
                os.path.join(self.cache_dir, "context.npy"),
                mmap_mode="r",
            )
            agent = np.load(agent_tokens_path, allow_pickle=True)
            agent_tokens = [str(t) for t in agent["tokens"].tolist()]
            self.agent_index = {
                token: row for row, token in enumerate(agent_tokens)
            }
            self.agent_features = np.asarray(agent["agent_features"])
            self.agent_mask = np.asarray(agent["agent_mask"])
            self.agent_rows = np.asarray(
                [self.agent_index[str(r["token"])] for r in self.records],
                dtype=np.int64,
            )
            if visual_features_path and os.path.isfile(visual_features_path):
                visual = np.load(visual_features_path, allow_pickle=True)
                visual_tokens = [
                    str(t) for t in visual["tokens"].tolist()
                ]
                visual_index = {
                    token: row for row, token in enumerate(visual_tokens)
                }
                visual_key = (
                    "features"
                    if "features" in visual.files
                    else visual.files[-1]
                )
                self.visual_features = visual[visual_key]
                self.visual_rows = np.asarray(
                    [visual_index[str(r["token"])] for r in self.records],
                    dtype=np.int64,
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = int(index)
        sample: dict[str, torch.Tensor | str] = {
            "token": str(self.records[row].get("token", "")),
            "route_bev": torch.from_numpy(
                np.asarray(
                    self.route[self.route_rows[row]], dtype=np.float32
                )
            ),
        }
        if self.mode == "static":
            sample["static_latent"] = torch.from_numpy(
                np.array(
                    self.memory_latents[self.memory_indices[row]],
                    dtype=np.float32,
                    copy=True,
                )
            )
        else:
            agent_row = self.agent_rows[row]
            packed_row = self.packed_rows[row]
            sample["agent_features"] = torch.from_numpy(
                np.asarray(
                    self.agent_features[agent_row], dtype=np.float32
                )
            )
            sample["agent_mask"] = torch.from_numpy(
                np.asarray(self.agent_mask[agent_row], dtype=np.bool_)
            )
            sample["proprio"] = torch.from_numpy(
                np.asarray(self.proprio[packed_row], dtype=np.float32)
            )
            sample["context"] = torch.from_numpy(
                np.asarray(self.context[packed_row], dtype=np.float32)
            )
            sample["action_target"] = torch.from_numpy(
                np.asarray(
                    self.action_target[packed_row], dtype=np.float32
                )
            )
            if self.visual_features is not None:
                visual_row = self.visual_rows[row]
                sample["visual_features"] = torch.from_numpy(
                    np.asarray(
                        self.visual_features[visual_row],
                        dtype=np.float32,
                    )
                )
        return sample


class InjectionDataset(torch.utils.data.Dataset):
    """Dataset for standalone video/action memory injection training/testing."""

    def __init__(
        self,
        records: list[dict],
        cache_dir: str,
        *,
        route_bev_path: str,
        agent_tokens_path: str,
        visual_features_path: str,
        mode: str = "action",
        require_targets: bool = True,
    ) -> None:
        self.records = list(records)
        self.mode = str(mode)
        self.require_targets = bool(require_targets)
        self.cache_dir = os.path.abspath(cache_dir)
        route = np.load(route_bev_path, allow_pickle=True)
        route_tokens = [str(t) for t in route["tokens"].tolist()]
        route_index = {token: row for row, token in enumerate(route_tokens)}
        self.route = np.asarray(route["route_bev"])
        agent = np.load(agent_tokens_path, allow_pickle=True)
        agent_tokens = [str(t) for t in agent["tokens"].tolist()]
        agent_index = {token: row for row, token in enumerate(agent_tokens)}
        self.agent_features = np.asarray(agent["agent_features"])
        self.agent_mask = np.asarray(agent["agent_mask"])
        visual = np.load(visual_features_path, allow_pickle=True)
        visual_tokens = [str(t) for t in visual["tokens"].tolist()]
        visual_index = {token: row for row, token in enumerate(visual_tokens)}
        visual_key = "features" if "features" in visual.files else visual.files[-1]
        self.visual = np.asarray(visual[visual_key])
        tokens = [str(r["token"]) for r in self.records]
        self.route_rows = np.asarray(
            [route_index[t] for t in tokens], dtype=np.int64
        )
        self.agent_rows = np.asarray(
            [agent_index[t] for t in tokens], dtype=np.int64
        )
        self.visual_rows = np.asarray(
            [visual_index[t] for t in tokens], dtype=np.int64
        )
        self.packed_rows = np.asarray(
            [int(r["packed_index"]) for r in self.records], dtype=np.int64
        )
        self.memory_indices = np.asarray(
            [int(r.get("memory_index", 0)) for r in self.records], dtype=np.int64
        )
        self.proprio = np.load(
            os.path.join(self.cache_dir, "proprio.npy"), mmap_mode="r"
        )
        self.context = np.load(
            os.path.join(self.cache_dir, "context.npy"), mmap_mode="r"
        )
        self.memory_latents = (
            np.load(
                os.path.join(self.cache_dir, "memory_latents.npy"),
                mmap_mode="r",
            )
            if self.mode == "video"
            else None
        )
        self.video_target = (
            np.load(
                os.path.join(self.cache_dir, "target_latents.npy"),
                mmap_mode="r",
            )
            if self.mode == "video" and self.require_targets
            else None
        )
        self.action_target = (
            np.load(
                os.path.join(self.cache_dir, "action_target.npy"),
                mmap_mode="r",
            )
            if self.mode == "action" and self.require_targets
            else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = int(index)
        record = self.records[row]
        agent_row = self.agent_rows[row]
        packed_row = self.packed_rows[row]
        sample: dict[str, torch.Tensor | str] = {
            "token": str(record.get("token", "")),
            "log": str(record.get("log", "")),
            "route_bev": torch.from_numpy(
                np.asarray(self.route[self.route_rows[row]], dtype=np.float32)
            ),
            "agent_features": torch.from_numpy(
                np.asarray(
                    self.agent_features[agent_row], dtype=np.float32
                )
            ),
            "agent_mask": torch.from_numpy(
                np.asarray(self.agent_mask[agent_row], dtype=np.bool_)
            ),
            "proprio": torch.from_numpy(
                np.array(self.proprio[packed_row], dtype=np.float32, copy=True)
            ),
            "context": torch.from_numpy(
                np.array(self.context[packed_row], dtype=np.float32, copy=True)
            ),
            "visual_features": torch.from_numpy(
                np.asarray(self.visual[self.visual_rows[row]], dtype=np.float32)
            ),
        }
        if self.mode == "video":
            sample["memory_latent"] = torch.from_numpy(
                np.array(
                    self.memory_latents[self.memory_indices[row]],
                    dtype=np.float32,
                    copy=True,
                )
            )
            if self.video_target is not None:
                sample["video_target"] = torch.from_numpy(
                    np.array(
                        self.video_target[packed_row],
                        dtype=np.float32,
                        copy=True,
                    )
                )
        elif self.action_target is not None:
            sample["action_target"] = torch.from_numpy(
                np.array(
                    self.action_target[packed_row],
                    dtype=np.float32,
                    copy=True,
                )
            )
        return sample
