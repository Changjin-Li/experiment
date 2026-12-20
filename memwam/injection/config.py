"""Configuration and context schema for video memory injection."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

CONTEXT_FEATURES = [
    "retrieval_score",
    "geometry_score",
    "segment_reliability",
    "progress_confidence",
    "n_valid_visits",
    "appearance_score",
    "dpos",
    "dyaw",
    "speed_ratio",
]


@dataclass(frozen=True)
class AdapterConfig:
    """Parameters of the spectral memory adapter and injection operator."""

    latent_channels: int = 48
    latent_frames: int = 3
    grid_h: int = 4
    grid_w: int = 6
    bands: int = 4
    hidden: int = 128
    rank: int = 8
    beta_min: float = 0.0
    beta_max: float = 0.8
    band_prior_end: float = 1.5
    guidance_enabled: int = 1
    sigma_stop: float = 0.0
    spatial_gains: int = 0

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "AdapterConfig":
        known = {item.name for item in fields(cls)}
        kwargs = {key: value for key, value in values.items() if key in known}
        return cls(**kwargs)


def context_vector(confidence: dict) -> list[float]:
    """Flatten a retrieval confidence block into the fixed adapter context."""
    values = []
    for name in CONTEXT_FEATURES:
        value = confidence.get(name)
        if value is None:
            values.append(0.0)
        else:
            values.append(float(value))
    return values
