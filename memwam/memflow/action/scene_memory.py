"""Maneuver-aligned scene-trajectory encoders and memory retrieval utilities.

The scene encoder factorizes each causal scene into maneuver, route and
interaction embeddings.  Training aligns the maneuver embedding with an
embedding of the human future trajectory and with discrete trajectory
prototypes, so scenes that lead to the same driving behavior (for example left
turns) form a compact region of the retrieval space.  A train-only memory bank
stores these embeddings together with trajectory residuals relative to the
kinematic anchor for retrieval at inference time.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_HORIZON = 8
ACTION_DIM = 3
TRAJECTORY_DIM = ACTION_HORIZON * ACTION_DIM
DEFAULT_RETRIEVAL_WEIGHTS = (0.6, 0.2, 0.2)


class RouteBevEncoder(nn.Module):
    """Small convolutional encoder for the 8-channel route BEV sidecar."""

    def __init__(
        self,
        in_channels: int = 8,
        hidden_dim: int = 32,
        out_dim: int = 64,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim * 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim * 2, hidden_dim * 3, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out = nn.Linear(hidden_dim * 3, out_dim)

    def forward(self, route_bev: torch.Tensor) -> torch.Tensor:
        hidden = self.conv(route_bev.float())
        return self.out(hidden.flatten(1))


class SceneEncoder(nn.Module):
    """Factorized causal scene encoder producing retrieval embeddings."""

    def __init__(
        self,
        maneuver_num_dim: int = 44,
        interaction_num_dim: int = 106,
        route_in_channels: int = 8,
        route_dim: int = 64,
        maneuver_dim: int = 128,
        interaction_dim: int = 64,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.maneuver_num_dim = int(maneuver_num_dim)
        self.interaction_num_dim = int(interaction_num_dim)
        self.route_dim = int(route_dim)
        self.maneuver_dim = int(maneuver_dim)
        self.interaction_dim = int(interaction_dim)
        self.route_encoder = RouteBevEncoder(
            in_channels=route_in_channels,
            hidden_dim=max(8, int(route_dim) // 2),
            out_dim=route_dim,
        )
        self.maneuver_encoder = nn.Sequential(
            nn.LayerNorm(self.maneuver_num_dim + self.route_dim),
            nn.Linear(self.maneuver_num_dim + self.route_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.maneuver_dim),
        )
        self.interaction_encoder = nn.Sequential(
            nn.LayerNorm(self.interaction_num_dim),
            nn.Linear(self.interaction_num_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.interaction_dim),
        )

    def forward(
        self,
        maneuver_num: torch.Tensor,
        interaction_num: torch.Tensor,
        route_bev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        route = F.normalize(self.route_encoder(route_bev), dim=-1)
        maneuver = F.normalize(
            self.maneuver_encoder(torch.cat([maneuver_num, route], dim=-1)),
            dim=-1,
        )
        interaction = F.normalize(
            self.interaction_encoder(interaction_num), dim=-1
        )
        return {
            "maneuver": maneuver,
            "route": route,
            "interaction": interaction,
        }


class TrajectoryEncoder(nn.Module):
    """Encode standardized human trajectories into the maneuver embedding space."""

    def __init__(
        self,
        trajectory_dim: int = TRAJECTORY_DIM,
        hidden_dim: int = 256,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.trajectory_dim = int(trajectory_dim)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.trajectory_dim),
            nn.Linear(self.trajectory_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(trajectory), dim=-1)


class SceneTrajectoryAligner(nn.Module):
    """Joint scene/trajectory encoder with prototypes and trajectory decoder."""

    def __init__(
        self,
        maneuver_num_dim: int = 44,
        interaction_num_dim: int = 106,
        route_in_channels: int = 8,
        route_dim: int = 64,
        maneuver_dim: int = 128,
        interaction_dim: int = 64,
        trajectory_dim: int = TRAJECTORY_DIM,
        hidden_dim: int = 256,
        prototype_count: int = 32,
    ) -> None:
        super().__init__()
        self.maneuver_num_dim = int(maneuver_num_dim)
        self.interaction_num_dim = int(interaction_num_dim)
        self.route_in_channels = int(route_in_channels)
        self.route_dim = int(route_dim)
        self.maneuver_dim = int(maneuver_dim)
        self.interaction_dim = int(interaction_dim)
        self.trajectory_dim = int(trajectory_dim)
        self.hidden_dim = int(hidden_dim)
        self.prototype_count = int(prototype_count)
        self.scene_encoder = SceneEncoder(
            maneuver_num_dim=self.maneuver_num_dim,
            interaction_num_dim=self.interaction_num_dim,
            route_in_channels=self.route_in_channels,
            route_dim=self.route_dim,
            maneuver_dim=self.maneuver_dim,
            interaction_dim=self.interaction_dim,
            hidden_dim=self.hidden_dim,
        )
        self.trajectory_encoder = TrajectoryEncoder(
            trajectory_dim=self.trajectory_dim,
            hidden_dim=self.hidden_dim,
            out_dim=self.maneuver_dim,
        )
        self.prototypes = nn.Parameter(
            torch.randn(self.prototype_count, self.maneuver_dim) * 0.02
        )
        pooled_dim = self.maneuver_dim + self.route_dim + self.interaction_dim
        self.trajectory_decoder = nn.Sequential(
            nn.Linear(pooled_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.trajectory_dim),
        )

    @property
    def scene_vector_dim(self) -> int:
        return self.maneuver_dim + self.route_dim + self.interaction_dim

    def forward(
        self,
        maneuver_num: torch.Tensor,
        interaction_num: torch.Tensor,
        route_bev: torch.Tensor,
        trajectory: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        embeddings = self.scene_encoder(
            maneuver_num=maneuver_num,
            interaction_num=interaction_num,
            route_bev=route_bev,
        )
        output = dict(embeddings)
        pooled = torch.cat(
            [
                embeddings["maneuver"],
                embeddings["route"],
                embeddings["interaction"],
            ],
            dim=-1,
        )
        output["pooled"] = pooled
        output["reconstruction"] = self.trajectory_decoder(pooled)
        if trajectory is not None:
            trajectory_embedding = self.trajectory_encoder(trajectory)
            prototypes = F.normalize(self.prototypes, dim=-1)
            output["trajectory_embedding"] = trajectory_embedding
            output["scene_prototype_logits"] = (
                embeddings["maneuver"] @ prototypes.T
            )
            output["trajectory_prototype_logits"] = (
                trajectory_embedding @ prototypes.T
            )
        return output

    def config_dict(self) -> dict:
        return {
            "maneuver_num_dim": self.maneuver_num_dim,
            "interaction_num_dim": self.interaction_num_dim,
            "route_in_channels": self.route_in_channels,
            "route_dim": self.route_dim,
            "maneuver_dim": self.maneuver_dim,
            "interaction_dim": self.interaction_dim,
            "trajectory_dim": self.trajectory_dim,
            "hidden_dim": self.hidden_dim,
            "prototype_count": self.prototype_count,
        }

    @classmethod
    def load(
        cls, path: str, device: torch.device
    ) -> "SceneTrajectoryAligner":
        payload = torch.load(path, map_location=device, weights_only=False)
        config = payload.get("model_config", payload)
        model = cls(**config)
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model


def scene_trajectory_alignment_loss(
    outputs: dict[str, torch.Tensor],
    target_trajectory: torch.Tensor,
    prototype_labels: torch.Tensor,
    *,
    temperature: float = 0.1,
    prototype_weight: float = 1.0,
    reconstruction_weight: float = 0.5,
    uniformity_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Symmetric scene-trajectory contrastive, prototype and reconstruction loss."""
    maneuver = outputs["maneuver"]
    trajectory = outputs["trajectory_embedding"]
    logits = maneuver @ trajectory.T / max(float(temperature), 1e-6)
    labels = torch.arange(len(maneuver), device=maneuver.device)
    align_loss = 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.T, labels)
    )
    proto_logits_scene = (
        outputs["scene_prototype_logits"] / max(float(temperature), 1e-6)
    )
    proto_logits_traj = (
        outputs["trajectory_prototype_logits"] / max(float(temperature), 1e-6)
    )
    proto_loss = 0.5 * (
        F.cross_entropy(proto_logits_scene, prototype_labels)
        + F.cross_entropy(proto_logits_traj, prototype_labels)
    )
    recon_loss = F.smooth_l1_loss(
        outputs["reconstruction"], target_trajectory, beta=0.05
    )
    uniform_loss = maneuver.new_zeros(())
    if len(maneuver) > 1 and float(uniformity_weight) > 0.0:
        sq_dist = torch.pdist(maneuver, p=2).pow(2)
        uniform_scene = torch.log(
            torch.exp(-2.0 * sq_dist).mean().clamp_min(1e-12)
        )
        sq_dist_traj = torch.pdist(trajectory, p=2).pow(2)
        uniform_traj = torch.log(
            torch.exp(-2.0 * sq_dist_traj).mean().clamp_min(1e-12)
        )
        uniform_loss = 0.5 * (uniform_scene + uniform_traj)
    total = (
        align_loss
        + float(prototype_weight) * proto_loss
        + float(reconstruction_weight) * recon_loss
        + float(uniformity_weight) * uniform_loss
    )
    metrics = {
        "loss": float(total.detach()),
        "align_loss": float(align_loss.detach()),
        "prototype_loss": float(proto_loss.detach()),
        "reconstruction_loss": float(recon_loss.detach()),
        "uniformity_loss": float(uniform_loss.detach()),
    }
    return total, metrics


@torch.no_grad()
def retrieve_topk(
    query: dict[str, np.ndarray | torch.Tensor],
    bank: dict[str, np.ndarray | torch.Tensor],
    *,
    weights: tuple[float, float, float] = DEFAULT_RETRIEVAL_WEIGHTS,
    top_k: int = 8,
    temperature: float = 0.1,
    query_logs: list[str] | None = None,
    bank_logs: list[str] | None = None,
    chunk_size: int = 2048,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Retrieve top-k memory entries by weighted cosine similarity.

    ``query`` and ``bank`` map ``maneuver``/``route``/``interaction`` to
    ``[N, D]`` arrays or tensors.  Same-log entries are masked when both log
    lists are supplied, implementing leave-one-log-out memory access.
    """
    selected_device = torch.device(
        device
        if device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )

    def as_tensor(values) -> torch.Tensor:
        if torch.is_tensor(values):
            return values.to(selected_device, dtype=torch.float32)
        return torch.from_numpy(
            np.asarray(values, dtype=np.float32)
        ).to(selected_device)

    keys = ("maneuver", "route", "interaction")
    bank_tensors = {
        key: F.normalize(as_tensor(bank[key]), dim=-1) for key in keys
    }
    bank_count = int(bank_tensors["maneuver"].shape[0])
    query_maneuver = query["maneuver"]
    query_count = int(
        query_maneuver.shape[0]
        if torch.is_tensor(query_maneuver)
        else np.asarray(query_maneuver).shape[0]
    )
    k = min(int(top_k), bank_count)
    index_chunks = []
    score_chunks = []
    valid_chunks = []
    mask_cache: dict[str, torch.Tensor] = {}
    if query_logs is not None and bank_logs is not None:
        bank_log_array = np.asarray([str(item) for item in bank_logs])
    for offset in range(0, query_count, max(int(chunk_size), 1)):
        end = min(offset + max(int(chunk_size), 1), query_count)
        similarity = torch.zeros(
            (end - offset, bank_count),
            device=selected_device,
            dtype=torch.float32,
        )
        for key, weight in zip(keys, weights):
            chunk_values = query[key]
            if torch.is_tensor(chunk_values):
                chunk_values = chunk_values[offset:end]
            else:
                chunk_values = np.asarray(chunk_values)[offset:end]
            query_tensor = F.normalize(
                as_tensor(chunk_values), dim=-1
            )
            similarity = similarity + float(weight) * (
                query_tensor @ bank_tensors[key].T
            )
        if query_logs is not None and bank_logs is not None:
            for row in range(end - offset):
                log_name = str(query_logs[offset + row])
                mask = mask_cache.get(log_name)
                if mask is None:
                    mask = torch.from_numpy(
                        bank_log_array == log_name
                    ).to(selected_device)
                    mask_cache[log_name] = mask
                similarity[row] = similarity[row].masked_fill(mask, -1e9)
        values, indices = similarity.topk(k, dim=-1)
        chunk_valid = values > -1e8
        index_chunks.append(indices.cpu().numpy().astype(np.int64))
        score_chunks.append(values.cpu().numpy().astype(np.float32))
        valid_chunks.append(chunk_valid.cpu().numpy().astype(bool))
        del similarity, values, indices
    indices = np.concatenate(index_chunks, axis=0)
    scores = np.concatenate(score_chunks, axis=0)
    valid = np.concatenate(valid_chunks, axis=0)
    score_tensor = torch.from_numpy(scores).to(selected_device)
    valid_tensor = torch.from_numpy(valid).to(selected_device)
    weight_tensor = torch.softmax(
        score_tensor / max(float(temperature), 1e-6), dim=-1
    )
    weight_tensor = weight_tensor * valid_tensor.float()
    weight_tensor = weight_tensor / weight_tensor.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-6)
    return {
        "indices": indices,
        "scores": scores,
        "weights": weight_tensor.cpu().numpy().astype(np.float32),
        "valid": valid,
    }


def kmeans_torch(
    values: np.ndarray,
    count: int,
    seed: int,
    device: torch.device,
    iterations: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic torch k-means returning centers and assignments."""
    array = np.asarray(values, dtype=np.float32)
    array = array.reshape(len(array), -1)
    count = max(1, min(int(count), len(array)))
    tensor = torch.from_numpy(array).to(device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    centers = tensor[
        torch.randperm(len(array), generator=generator, device=device)[:count]
    ].clone()
    assignments = torch.zeros(len(array), dtype=torch.long, device=device)
    for _ in range(max(int(iterations), 1)):
        distances = torch.cdist(tensor, centers)
        assignments = distances.argmin(dim=1)
        sums = torch.zeros_like(centers)
        counts = torch.bincount(assignments, minlength=count).float()
        sums.index_add_(0, assignments, tensor)
        centers = sums / counts.clamp_min(1.0).unsqueeze(1)
    distances = torch.cdist(tensor, centers)
    assignments = distances.argmin(dim=1)
    return (
        centers.cpu().numpy().astype(np.float32),
        assignments.cpu().numpy().astype(np.int64),
    )
