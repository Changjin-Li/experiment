"""Configuration shared by memory construction and retrieval."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class MemoryConfig:
    """Parameters of the layered route-memory schema and retrieval policy."""

    frames: int = 9
    frame_dt: float = 0.5
    segment_length_m: float = 24.0
    cell_size: float = 20.0
    heading_bins: int = 16
    min_entry_speed: float = 1.0
    min_progress_coverage: float = 0.8
    min_visits_per_segment: int = 1
    max_visits_per_segment: int = 24
    max_prototypes: int = 3
    max_visual_candidates: int = 12
    max_structure_visits: int = 8
    structure_bands: int = 4
    structure_weight: float = 0.9
    structure_band_decay: float = 1.0
    structure_variance_tau: float = 4.0
    structure_consistency_tau: float = 4.0
    visual_storage: str = "latent"
    appearance_pool: int = 8
    appearance_threshold: float = 0.85
    huber_scale: float = 1.0
    consistency_sigma_x: float = 1.0
    consistency_sigma_yaw: float = 0.15
    consistency_sigma_speed: float = 0.5
    min_visits_for_confidence: float = 2.0
    single_visit_std_x: float = 0.75
    single_visit_std_z: float = 0.75
    single_visit_std_yaw: float = 0.10
    single_visit_std_curvature: float = 0.03
    single_visit_speed_sigma: float = 1.0
    single_visit_score_reliability: float = 0.5
    single_visit_score_progress: float = 0.25
    trajectory_modes: int = 4
    trajectory_mode_distance: float = 1.0
    trajectory_mode_speed_weight: float = 0.5
    sigma_pos: float = 2.0
    sigma_yaw: float = 0.15
    sigma_speed: float = 0.5
    min_retrieval_score: float = 0.35
    top_k_prototypes: int = 2
    max_segment_candidates: int = 1
    visual_enabled: int = 1

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "MemoryConfig":
        """Build a config from a flat mapping, ignoring unrelated keys."""
        known = {item.name for item in fields(cls)}
        kwargs = {key: value for key, value in values.items() if key in known}
        return cls(**kwargs)
