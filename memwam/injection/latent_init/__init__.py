"""Dual-branch memory posterior and coupled latent initialization."""

from memwam.injection.latent_init.memory_prior import (
    action_posterior_from_result,
    action_precision_from_weights,
    behavior_from_feature_row,
    build_joint_memory_prior,
    ego_anchor_action_norm,
    load_clip_posterior,
    video_posterior_from_clip,
)
from memwam.injection.latent_init.network import (
    CoupledLatentInitializer,
    coupled_initialization_loss,
    denormalize_action_poses,
)

__all__ = [
    "CoupledLatentInitializer",
    "action_posterior_from_result",
    "action_precision_from_weights",
    "behavior_from_feature_row",
    "build_joint_memory_prior",
    "coupled_initialization_loss",
    "denormalize_action_poses",
    "ego_anchor_action_norm",
    "load_clip_posterior",
    "video_posterior_from_clip",
]
