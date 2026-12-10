"""Legacy lightweight reader for raw NAVSIM/OpenScene frame pickles.

New code should use :mod:`dcrm.data.navsim`, which wraps the official devkit
loaders for both NAVSIM v1 and v2. This reader is kept because a few rollout
scripts only need raw observations without the devkit or maps.
"""

from __future__ import annotations

import glob
import os
import pickle
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class ObservedFrame:
    log_name: str
    frame_id: str
    image_path: str
    ego: np.ndarray  # (8,) velocity(2), acceleration(2), command one-hot(4)
    pose: np.ndarray  # (4,) x, y, sin(yaw), cos(yaw)
    timestamp: int

    def __post_init__(self) -> None:
        ego = np.asarray(self.ego, dtype=np.float32)
        pose = np.asarray(self.pose, dtype=np.float32)
        if ego.shape != (8,):
            raise ValueError(f"ego expected (8,), got {ego.shape}")
        if pose.shape != (4,):
            raise ValueError(f"pose expected (4,), got {pose.shape}")
        object.__setattr__(self, "ego", ego)
        object.__setattr__(self, "pose", pose)


def _yaw_from_quaternion(q: Sequence[float]) -> float:
    """nuPlan ego2global_rotation is [w, x, y, z]."""
    w, x, y, z = (float(v) for v in q[:4])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class OpenSceneSource:
    def __init__(self, meta_root: str, sensor_root: str) -> None:
        self.meta_root = meta_root
        self.sensor_root = sensor_root
        self._meta_paths = sorted(glob.glob(os.path.join(meta_root, "*.pkl")))

    def logs(self) -> List[str]:
        return [os.path.splitext(os.path.basename(p))[0] for p in self._meta_paths]

    def _records(self, meta_path: str):
        with open(meta_path, "rb") as f:
            return pickle.load(f)

    def _to_frame(self, rec: dict) -> Optional[ObservedFrame]:
        cam = rec.get("cams", {}).get("CAM_F0")
        if cam is None:
            return None
        image_path = os.path.join(self.sensor_root, cam["data_path"])
        if not os.path.exists(image_path):
            return None

        dynamic = np.asarray(rec.get("ego_dynamic_state", []), dtype=np.float32).reshape(-1)
        if dynamic.size < 4:
            return None
        command = np.asarray(rec.get("driving_command", []), dtype=np.float32).reshape(-1)
        if command.size != 4:
            return None
        ego = np.concatenate([dynamic[:2], dynamic[2:4], command]).astype(np.float32)

        yaw = _yaw_from_quaternion(rec.get("ego2global_rotation", [1.0, 0.0, 0.0, 0.0]))
        translation = np.asarray(rec.get("ego2global_translation", [0.0, 0.0, 0.0]), dtype=np.float32)
        pose = np.array([translation[0], translation[1], np.sin(yaw), np.cos(yaw)], dtype=np.float32)

        log_name = str(rec.get("log_name") or "")
        return ObservedFrame(
            log_name=log_name,
            frame_id=str(rec.get("token")),
            image_path=image_path,
            ego=ego,
            pose=pose,
            timestamp=int(rec.get("timestamp", 0)),
        )

    def iter_frames(
        self,
        max_frames: Optional[int] = None,
        log_limit: Optional[int] = None,
        stride: int = 1,
    ) -> Iterator[ObservedFrame]:
        seen = 0
        for log_index, meta_path in enumerate(self._meta_paths):
            if log_limit is not None and log_index >= log_limit:
                break
            records = self._records(meta_path)
            for idx, rec in enumerate(records):
                if idx % stride != 0:
                    continue
                frame = self._to_frame(rec)
                if frame is None:
                    continue
                yield frame
                seen += 1
                if max_frames is not None and seen >= max_frames:
                    return
