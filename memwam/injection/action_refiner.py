"""Cross-modal reliability-gated action refinement from SSM memory latents.

The retriever returns an SSM fused memory clip (latent plus per-cell static
reliability) for a route segment and a retiming schedule for the query's future
horizon.  This module converts the retimed, reliability-weighted memory latent
into a compact feature vector and uses a lightweight neural refiner to predict a
residual correction to the geometric action prior, together with a per-horizon
predictive log-variance used to gate guidance.

The refiner is reliability-routed: the residual is scaled by the scene quality
(SSM static reliability/coverage, geometry consistency and retrieval
confidence), and the training objective uses a heteroscedastic Gaussian
negative log-likelihood in physical trajectory space plus ADE/FDE/heading terms.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from memwam.injection.action_memory import BEHAVIOR_FEATURE_DIM
from memwam.injection.adapter import retime_latent

LATENT_CHANNELS = 48
LATENT_FRAMES = 3
FEATURE_GRID = (3, 4, 6)
GRID_DIM = FEATURE_GRID[0] * FEATURE_GRID[1] * FEATURE_GRID[2]
LATENT_FEATURE_DIM = LATENT_CHANNELS * GRID_DIM * 2 + GRID_DIM + LATENT_FRAMES * 5 + 2
BASE_METADATA_DIM = 5 + 9 + 12 + 8
METADATA_DIM = BASE_METADATA_DIM + BEHAVIOR_FEATURE_DIM
FEATURE_DIM = LATENT_FEATURE_DIM + METADATA_DIM


def _as_float_array(values) -> np.ndarray:
    result = []
    for value in values or []:
        try:
            result.append(np.nan if value is None else float(value))
        except (TypeError, ValueError):
            result.append(np.nan)
    return np.asarray(result, dtype=np.float64)


def _finite_stats(values: np.ndarray, prefix: str = "") -> list[float]:
    finite = values[np.isfinite(values)] if values.size else values
    if finite.size == 0:
        return [0.0, 0.0]
    return [float(finite.mean()), float(finite.max())]


def _geometry_summary(geometry: dict) -> list[float]:
    x_std = _as_float_array(geometry.get("x_std", []))
    z_std = _as_float_array(geometry.get("z_std", []))
    yaw_std = _as_float_array(geometry.get("yaw_std", []))
    speed_median = _as_float_array(geometry.get("speed_median", []))
    speed_low = _as_float_array(geometry.get("speed_q10", []))
    speed_high = _as_float_array(geometry.get("speed_q90", []))
    curvature = _as_float_array(geometry.get("curvature_mean", []))
    consistency = _as_float_array(geometry.get("consistency", []))
    confidence = _as_float_array(geometry.get("confidence", []))
    progress = _as_float_array(geometry.get("progress", []))

    def clip_value(value: float, scale: float) -> float:
        if not math.isfinite(value):
            return 0.0
        return float(value / scale)

    speed_span = speed_high - speed_low
    finite_span = speed_span[np.isfinite(speed_span)]
    finite_median = speed_median[np.isfinite(speed_median)]
    finite_curvature = curvature[np.isfinite(curvature)]
    finite_consistency = consistency[np.isfinite(consistency)]
    finite_confidence = confidence[np.isfinite(confidence)]
    finite_progress = progress[np.isfinite(progress)]
    return [
        *_finite_stats(x_std),
        *_finite_stats(z_std),
        *_finite_stats(yaw_std),
        float(finite_span.mean() / 5.0) if finite_span.size else 0.0,
        float(finite_median.mean() / 10.0) if finite_median.size else 0.0,
        float(np.abs(finite_curvature).max() * 10.0) if finite_curvature.size else 0.0,
        float(finite_consistency.mean()) if finite_consistency.size else 0.0,
        float(finite_confidence.mean()) if finite_confidence.size else 0.0,
        clip_value(
            (
                float(finite_progress.max() - finite_progress.min())
                if finite_progress.size
                else 0.0
            ),
            24.0,
        ),
    ]


def _confidence_features(confidence: dict) -> list[float]:
    def clip(name: str, low: float, high: float, default: float = 0.0) -> float:
        value = confidence.get(name)
        if value is None:
            return default
        return float(np.clip(float(value), low, high))

    return [
        clip("retrieval_score", 0.0, 1.0),
        clip("geometry_score", 0.0, 1.0),
        clip("segment_reliability", 0.0, 1.0),
        clip("progress_confidence", 0.0, 1.0),
        clip("n_valid_visits", 0.0, 24.0) / 24.0,
        clip("appearance_score", 0.0, 1.0, default=0.0),
        clip("dpos", 0.0, 5.0) / 2.0,
        clip("dyaw", -1.0, 1.0) / 0.15,
        clip("speed_ratio", 0.0, 3.0, default=1.0) / 2.0,
    ]


def _entry_features(entry: dict) -> list[float]:
    ego = [float(value) for value in entry.get("ego", [])]
    ego = (ego + [0.0, 0.0, 0.0, 0.0])[:4]
    cmd = [float(round(float(value))) for value in entry.get("cmd", [])]
    cmd = (cmd + [0.0, 0.0, 0.0, 0.0])[:4]
    return [
        float(np.clip(ego[0] / 15.0, -2.0, 4.0)),
        float(np.clip(ego[1] / 5.0, -2.0, 2.0)),
        float(np.clip(ego[2] / 5.0, -2.0, 2.0)),
        float(np.clip(ego[3] / 5.0, -2.0, 2.0)),
        *cmd,
    ]


def _sidecar_features(sidecar_stats: dict) -> list[float]:
    return [
        float(np.clip(sidecar_stats.get("mean_reliability", 0.0), 0.0, 1.0)),
        float(np.clip(sidecar_stats.get("latent_coverage", 0.0), 0.0, 1.0)),
        float(np.clip(sidecar_stats.get("static_fraction", 0.0), 0.0, 1.0)),
        float(np.clip(sidecar_stats.get("signal_scale", 0.0), 0.0, 4.0)),
        1.0 if sidecar_stats.get("applied", False) else 0.0,
    ]


def memory_latent_features(
    latents,
    reliability,
    retime=None,
    retime_frames: int = 9,
    grid: tuple[int, int, int] = FEATURE_GRID,
) -> torch.Tensor:
    """Pool a retimed, reliability-weighted SSM memory clip into features."""
    latent_tensor = torch.as_tensor(np.asarray(latents, dtype=np.float32)).unsqueeze(0)
    if latent_tensor.ndim != 5:
        raise ValueError(
            f"memory latents must be 5-D, got {tuple(latent_tensor.shape)}"
        )
    if (
        latent_tensor.shape[1] != LATENT_CHANNELS
        or latent_tensor.shape[2] != LATENT_FRAMES
    ):
        raise ValueError(
            "unexpected memory latent shape "
            f"{tuple(latent_tensor.shape)}; expected channels={LATENT_CHANNELS} "
            f"frames={LATENT_FRAMES}"
        )
    if reliability is None:
        rel_np = np.ones(
            (
                int(latent_tensor.shape[2]),
                int(latent_tensor.shape[3]),
                int(latent_tensor.shape[4]),
            ),
            dtype=np.float32,
        )
    else:
        rel_np = np.asarray(reliability, dtype=np.float32)
    reliability_tensor = torch.from_numpy(rel_np).unsqueeze(0).unsqueeze(0)
    if reliability_tensor.shape[1:] != (
        1,
        latent_tensor.shape[2],
        latent_tensor.shape[3],
        latent_tensor.shape[4],
    ):
        raise ValueError(
            f"memory reliability shape {tuple(reliability_tensor.shape)} incompatible "
            f"with latent {tuple(latent_tensor.shape)}"
        )
    reliability_tensor = torch.nan_to_num(
        reliability_tensor, nan=1.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    if retime is not None and len(retime) > 0:
        schedule = torch.as_tensor(np.asarray(retime, dtype=np.float32)).reshape(1, -1)
        latent_tensor = retime_latent(latent_tensor, schedule, int(retime_frames))
        reliability_tensor = retime_latent(
            reliability_tensor, schedule, int(retime_frames)
        ).clamp(0.0, 1.0)
    latent_tensor = torch.nan_to_num(latent_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    delta = latent_tensor - latent_tensor[:, :, 0:1]
    weights = reliability_tensor
    weight_sum = F.adaptive_avg_pool3d(weights, grid).clamp_min(1e-3)
    weighted_latent = F.adaptive_avg_pool3d(latent_tensor * weights, grid) / weight_sum
    weighted_delta = F.adaptive_avg_pool3d(delta * weights, grid) / weight_sum
    frame_reliability = reliability_tensor[:, 0]
    frame_stats = torch.stack(
        [
            frame_reliability.mean(dim=(2, 3)),
            frame_reliability.std(dim=(2, 3), unbiased=False),
            frame_reliability.amin(dim=(2, 3)),
            frame_reliability.amax(dim=(2, 3)),
            (frame_reliability > 0.05).float().mean(dim=(2, 3)),
        ],
        dim=-1,
    )
    global_stats = torch.stack(
        [
            frame_reliability.mean(),
            (frame_reliability > 0.05).float().mean(),
        ]
    )
    return torch.cat(
        [
            weighted_latent.reshape(1, -1),
            weighted_delta.reshape(1, -1),
            weight_sum.reshape(1, -1),
            frame_stats.reshape(1, -1),
            global_stats.reshape(1, -1),
        ],
        dim=-1,
    ).float()


def build_metadata_features(
    *,
    confidence: Optional[dict] = None,
    geometry: Optional[dict] = None,
    entry: Optional[dict] = None,
    sidecar_stats: Optional[dict] = None,
    behavior_features: Optional[Sequence[float]] = None,
    include_behavior: bool = True,
) -> np.ndarray:
    """Return the non-latent metadata features of shape ``[METADATA_DIM]``."""
    values = [
        *_sidecar_features(sidecar_stats or {}),
        *_confidence_features(confidence or {}),
        *_geometry_summary(geometry or {}),
        *_entry_features(entry or {}),
    ]
    if include_behavior:
        behavior = np.zeros(BEHAVIOR_FEATURE_DIM, dtype=np.float32)
        if behavior_features is not None:
            array = np.asarray(behavior_features, dtype=np.float32).reshape(-1)
            count = min(array.size, BEHAVIOR_FEATURE_DIM)
            behavior[:count] = np.nan_to_num(
                array[:count], nan=0.0, posinf=4.0, neginf=-4.0
            )
        values.extend(behavior.tolist())
    metadata = np.asarray(values, dtype=np.float32)
    expected = METADATA_DIM if include_behavior else BASE_METADATA_DIM
    if metadata.shape != (expected,):
        raise ValueError(f"metadata feature size {metadata.shape} != {expected}")
    return metadata


def aggregate_memory_latent_features(
    clips: Sequence[tuple],
    *,
    retime=None,
    retime_frames: int = 9,
) -> torch.Tensor:
    """Weighted aggregation of latent features over retrieved prototypes.

    Each clip entry is ``(latents, reliability, weight)``.
    """
    total_weight = 0.0
    aggregated = None
    for latents, reliability, weight in clips:
        value = max(float(weight), 1e-6)
        features = memory_latent_features(
            latents,
            reliability,
            retime=retime,
            retime_frames=retime_frames,
        )
        aggregated = (
            features * value if aggregated is None else aggregated + features * value
        )
        total_weight += value
    if aggregated is None:
        raise ValueError("at least one prototype clip is required")
    return aggregated / max(total_weight, 1e-6)


def build_refiner_features(
    latents,
    reliability,
    *,
    retime=None,
    retime_frames: int = 9,
    confidence: Optional[dict] = None,
    geometry: Optional[dict] = None,
    entry: Optional[dict] = None,
    sidecar_stats: Optional[dict] = None,
    behavior_features: Optional[Sequence[float]] = None,
    include_behavior: bool = True,
) -> torch.Tensor:
    """Build the fixed-size [1, FEATURE_DIM] feature vector for one scene."""
    latent_feature = memory_latent_features(
        latents, reliability, retime=retime, retime_frames=retime_frames
    )
    metadata = build_metadata_features(
        confidence=confidence,
        geometry=geometry,
        entry=entry,
        sidecar_stats=sidecar_stats,
        behavior_features=behavior_features,
        include_behavior=include_behavior,
    )
    metadata_tensor = torch.from_numpy(metadata).reshape(1, -1)
    return torch.cat([latent_feature, metadata_tensor], dim=-1)


def build_refiner_features_multi(
    clips: Sequence[tuple],
    *,
    retime=None,
    retime_frames: int = 9,
    confidence: Optional[dict] = None,
    geometry: Optional[dict] = None,
    entry: Optional[dict] = None,
    sidecar_stats: Optional[dict] = None,
    behavior_features: Optional[Sequence[float]] = None,
    include_behavior: bool = True,
) -> torch.Tensor:
    """Build features from weighted multi-prototype memory clips."""
    latent_feature = aggregate_memory_latent_features(
        clips, retime=retime, retime_frames=retime_frames
    )
    metadata = build_metadata_features(
        confidence=confidence,
        geometry=geometry,
        entry=entry,
        sidecar_stats=sidecar_stats,
        behavior_features=behavior_features,
        include_behavior=include_behavior,
    )
    metadata_tensor = torch.from_numpy(metadata).reshape(1, -1)
    return torch.cat([latent_feature, metadata_tensor], dim=-1)


def resolve_fused_clip_path(
    memory_root: str,
    clip_path: str,
    sidecar_stats: Optional[dict] = None,
    memory_config=None,
) -> Optional[str]:
    """Resolve an SSM fused clip file for a retrieved prototype."""
    candidates = []
    fused = str((sidecar_stats or {}).get("fused_path", "") or "")
    if fused:
        candidates.append(
            os.path.join(memory_root, "fused_clips", os.path.basename(fused))
        )
        candidates.append(os.path.join(memory_root, fused))
    if clip_path:
        candidates.append(os.path.join(memory_root, clip_path))
        if memory_config is not None:
            try:
                from memwam.memory.encoding import fusion_cache_name

                candidates.append(
                    os.path.join(
                        memory_root,
                        "fused_clips",
                        fusion_cache_name(clip_path, memory_config),
                    )
                )
            except (ImportError, KeyError, TypeError):
                pass
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def collect_prototype_clips(
    memory_root: str,
    prototypes: Sequence[dict],
    sidecar_quality: dict,
    memory_config=None,
    max_prototypes: int = 1,
    load_arrays: bool = True,
    clip_cache: Optional[dict] = None,
) -> list[dict]:
    """Resolve and optionally load weighted fused memory clips."""
    clips = []
    for prototype in list(prototypes)[: max(int(max_prototypes), 1)]:
        clip_path = str(prototype.get("clip_path", ""))
        if not clip_path:
            continue
        stats = sidecar_quality.get(clip_path)
        fused_path = resolve_fused_clip_path(
            memory_root, clip_path, stats, memory_config
        )
        if fused_path is None:
            continue
        latents = None
        reliability = None
        if load_arrays:
            cached = clip_cache.get(fused_path) if clip_cache is not None else None
            if cached is None:
                with np.load(fused_path) as data:
                    latents = np.asarray(data["latents"], dtype=np.float32)
                    reliability = (
                        np.asarray(data["reliability"], dtype=np.float32)
                        if "reliability" in data.files
                        else None
                    )
                if clip_cache is not None:
                    clip_cache[fused_path] = (latents, reliability)
            else:
                latents, reliability = cached
        weight = float(prototype.get("weight", 1.0)) * max(
            float(prototype.get("reliability", 0.5)), 0.05
        )
        if stats is not None:
            if stats.get("applied", False):
                weight *= 0.25 + 0.75 * float(
                    np.clip(stats.get("mean_reliability", 0.0), 0.0, 1.0)
                )
            else:
                weight *= 0.5
        clips.append(
            {
                "clip_path": clip_path,
                "fused_path": fused_path,
                "latents": latents,
                "reliability": reliability,
                "weight": round(float(weight), 6),
                "sidecar": stats,
            }
        )
    return clips


def denormalize_action_poses_torch(poses: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`memwam.injection.action_memory.normalize_action_poses`."""
    x = (poses[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
    y = (poses[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
    heading = (poses[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
    return torch.cat([x, y, heading], dim=-1)


class BaseAnchoredActionRefiner(nn.Module):
    """Refine a frozen model action proposal with reliability-gated memory residuals."""

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        horizon: int = 8,
        action_dim: int = 3,
        hidden: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.register_buffer("feature_mean", torch.zeros(self.feature_dim))
        self.register_buffer("feature_std", torch.ones(self.feature_dim))
        if self.action_dim != 3:
            raise ValueError(f"action_dim must be 3, got {self.action_dim}")
        self.register_buffer(
            "residual_bound", torch.tensor([2.0, 2.0, 0.25], dtype=torch.float32)
        )
        self.memory_encoder = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
        )
        prior_dim = self.horizon * (2 * self.action_dim) + self.horizon
        self.prior_encoder = nn.Sequential(
            nn.Linear(prior_dim, self.hidden),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.hidden * 2, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
        )
        self.residual_head = nn.Linear(self.hidden, self.horizon * self.action_dim)
        self.logvar_head = nn.Linear(self.hidden, self.horizon)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)

    def set_feature_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        mean = mean.to(device=self.feature_mean.device, dtype=torch.float32).reshape(-1)
        std = std.to(device=self.feature_std.device, dtype=torch.float32).reshape(-1)
        if mean.numel() != self.feature_dim or std.numel() != self.feature_dim:
            raise ValueError(
                f"normalization size mismatch: mean={mean.numel()} std={std.numel()} "
                f"feature_dim={self.feature_dim}"
            )
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std.clamp_min(1e-3))

    def forward(
        self,
        features: torch.Tensor,
        base_norm: torch.Tensor,
        prior_norm: torch.Tensor,
        prior_weights: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"features must be [B,{self.feature_dim}], got {tuple(features.shape)}"
            )
        for name, tensor in (("base_norm", base_norm), ("prior_norm", prior_norm)):
            if tensor.ndim != 3 or tensor.shape[1:] != (
                self.horizon,
                self.action_dim,
            ):
                raise ValueError(
                    f"{name} must be [B,{self.horizon},{self.action_dim}], "
                    f"got {tuple(tensor.shape)}"
                )
        if prior_weights.ndim != 2 or prior_weights.shape[1] != self.horizon:
            raise ValueError(
                f"prior_weights must be [B,{self.horizon}], got {tuple(prior_weights.shape)}"
            )
        batch = features.shape[0]
        normalized = (features.float() - self.feature_mean) / self.feature_std
        memory_code = self.memory_encoder(normalized)
        prior_input = torch.cat(
            [
                base_norm.float().reshape(batch, -1),
                prior_norm.float().reshape(batch, -1),
                prior_weights.float().reshape(batch, -1),
            ],
            dim=-1,
        )
        fused = self.fusion(
            torch.cat([memory_code, self.prior_encoder(prior_input)], dim=-1)
        )
        delta_raw = self.residual_head(fused).reshape(
            batch, self.horizon, self.action_dim
        )
        delta_phys = torch.tanh(delta_raw) * self.residual_bound.view(1, 1, -1)
        log_var = self.logvar_head(fused).clamp(-6.0, 4.0)
        return {"delta_phys": delta_phys, "delta_raw": delta_raw, "log_var": log_var}


def action_refiner_loss(
    out: dict[str, torch.Tensor],
    base_norm: torch.Tensor,
    target_norm: torch.Tensor,
    refine_scale: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Heteroscedastic base-anchored trajectory loss in physical coordinates."""
    base = denormalize_action_poses_torch(base_norm.float())
    pred = base + refine_scale.view(-1, 1, 1) * out["delta_phys"].float()
    target = denormalize_action_poses_torch(target_norm.float())
    xy_diff = pred[..., :2] - target[..., :2]
    error_sq = xy_diff.pow(2).sum(dim=-1)
    log_var = out["log_var"].float()
    nll = 0.5 * (torch.exp(-log_var) * error_sq + log_var).mean()
    ade = torch.sqrt(error_sq + 1e-6).mean()
    fde = torch.sqrt(error_sq[:, -1] + 1e-6).mean()
    heading_diff = pred[..., 2] - target[..., 2]
    heading_diff = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff))
    heading = heading_diff.abs().mean()
    scale = refine_scale.view(-1, 1, 1).clamp_min(1e-3)
    delta_reg = ((out["delta_phys"].float() / scale).pow(2)).mean()
    loss = 0.5 * nll + ade + 0.5 * fde + 0.5 * heading + 0.01 * delta_reg
    metrics = {
        "loss": float(loss.detach()),
        "nll": float(nll.detach()),
        "ade": float(ade.detach()),
        "fde": float(fde.detach()),
        "heading": float(heading.detach()),
    }
    return loss, metrics


def save_action_refiner(
    path: str,
    model: BaseAnchoredActionRefiner,
    config: dict,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "config": dict(config),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_action_refiner(
    path: str,
    device: str = "cpu",
) -> tuple[BaseAnchoredActionRefiner, dict]:
    checkpoint = torch.load(path, map_location=device)
    config = dict(checkpoint["config"])
    model = BaseAnchoredActionRefiner(
        feature_dim=int(config.get("feature_dim", FEATURE_DIM)),
        horizon=int(config.get("horizon", 8)),
        action_dim=int(config.get("action_dim", 3)),
        hidden=int(config.get("hidden", 256)),
        dropout=float(config.get("dropout", 0.05)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), config
