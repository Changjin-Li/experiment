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
        return sample
