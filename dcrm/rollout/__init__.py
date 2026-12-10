"""Torch rollout primitives for the frozen SimWAM backend."""

from dcrm.rollout.joint import denoise_joint_with_memory, infer_action_with_prior
from dcrm.rollout.kv import VideoKV, denoise_video, prefill_video_kv
from dcrm.rollout.video_adapter import VideoCrossAttentionAdapter

__all__ = [
    "VideoCrossAttentionAdapter",
    "VideoKV",
    "denoise_joint_with_memory",
    "denoise_video",
    "infer_action_with_prior",
    "prefill_video_kv",
]
