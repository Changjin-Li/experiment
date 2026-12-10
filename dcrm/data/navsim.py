"""Unified NAVSIM v1 / v2 scene access built on the official devkit loaders.

The official ``SceneLoader`` already implements log discovery, scene filtering,
history/future slicing, synthetic-scene support and camera decoding. This module
only normalizes the resulting ``Scene`` objects into :class:`FrameView` records
that the RF-WM pipeline consumes.
"""

from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass, replace
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm import paths
from dcrm.data.devkit import (
    NavsimVersion,
    SplitSpec,
    devkit_root,
    load_scene_filter,
    make_scene_filter,
    make_scene_loader,
    make_sensor_config,
    normalize_version,
)


@dataclass(frozen=True)
class FrameView:
    """Normalized observation of one NAVSIM frame."""

    scene_token: str
    token: str
    log_name: str
    stream_id: str
    timestamp_us: int
    ordinal: int
    ego: np.ndarray  # (4,) vx, vy, ax, ay
    command: tuple[int, ...]  # 4 values
    pose: np.ndarray  # (3,) x, y, yaw
    pose_is_global: bool
    image_path: str | None
    roadblock_ids: tuple[str, ...]
    source: str  # "log" or "synthetic"


def split_spec(name: str = "mini", version: str | NavsimVersion | None = None) -> SplitSpec:
    """Resolve a logical split name to concrete v1/v2 directories."""
    resolved = normalize_version(version) if version is not None else NavsimVersion(
        paths.default_version(name)
    )
    if name in ("navhard", "navhard_two_stage") and resolved is NavsimVersion.V1:
        raise ValueError("navhard splits are only available in NAVSIM v2")
    log_dir, sensor_dir = paths.navsim_split_dirs(name, resolved.value)
    synthetic_scene_dir = None
    synthetic_sensor_dir = None
    if resolved is NavsimVersion.V2 and name in ("navhard", "navhard_two_stage"):
        synthetic_scene_dir, synthetic_sensor_dir = paths.navsim_synthetic_dirs(
            resolved.value
        )
    return SplitSpec(
        name=name,
        version=resolved,
        data_split=paths.navsim_data_split(name, resolved.value),
        log_dir=log_dir,
        sensor_dir=sensor_dir,
        synthetic_scene_dir=synthetic_scene_dir,
        synthetic_sensor_dir=synthetic_sensor_dir,
        devkit_root=devkit_root(resolved),
    )


def yaw_from_quaternion(quaternion: Sequence[float]) -> float:
    values = [float(value) for value in quaternion[:4]]
    while len(values) < 4:
        values.append(0.0)
    w, x, y, z = values
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def resolve_camera_path(camera_path: Any, sensor_root: str | None) -> str | None:
    if camera_path is None:
        return None
    value = str(camera_path)
    if not value:
        return None
    if os.path.isabs(value):
        return value
    if sensor_root:
        return os.path.join(sensor_root, value)
    return value


def _as_vector(value: Any, size: int) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        array = np.zeros(size, dtype=np.float64)
    if array.size < size:
        padded = np.zeros(size, dtype=np.float64)
        padded[: array.size] = array
        return padded
    return array[:size]


def load_camera_paths(log_path: str, camera: str = "CAM_F0") -> dict[str, str]:
    """Read ``token -> relative camera path`` from a NAVSIM log pickle.

    The v1 devkit decodes camera images but drops the source path, so the path
    has to be recovered from the raw log to build an image index.
    """
    try:
        with open(log_path, "rb") as handle:
            frames = pickle.load(handle)
    except (OSError, pickle.UnpicklingError):
        return {}
    if not isinstance(frames, list):
        return {}
    paths: dict[str, str] = {}
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        token = str(frame.get("token", "") or "")
        cameras = frame.get("cams") or {}
        info = cameras.get(camera) if isinstance(cameras, dict) else None
        if token and isinstance(info, dict):
            data_path = info.get("data_path")
            if data_path:
                paths[token] = str(data_path)
    return paths


def frame_views(
    scene: Any,
    sensor_dir: str | None,
    synthetic_sensor_dir: str | None = None,
    ordinal_by_token: dict[str, int] | None = None,
    camera_paths: dict[str, str] | None = None,
) -> list[FrameView]:
    """Convert one official ``Scene`` into normalized frame records."""
    metadata = getattr(scene, "scene_metadata", None)
    log_name = str(getattr(metadata, "log_name", "") or "")
    scene_token = str(getattr(metadata, "scene_token", "") or "")
    initial_token = str(getattr(metadata, "initial_token", "") or scene_token)
    is_synthetic = getattr(metadata, "corresponding_original_scene", None) is not None
    stream_id = f"{log_name}::{scene_token}" if is_synthetic else log_name
    camera_root = synthetic_sensor_dir if is_synthetic and synthetic_sensor_dir else sensor_dir

    views: list[FrameView] = []
    frames = list(getattr(scene, "frames", []) or [])
    for index, frame in enumerate(frames):
        token = str(getattr(frame, "token", "") or "")
        timestamp_us = int(getattr(frame, "timestamp", 0) or 0)
        status = getattr(frame, "ego_status", None)
        pose = _as_vector(getattr(status, "ego_pose", None), 3)
        velocity = _as_vector(getattr(status, "ego_velocity", None), 2)
        acceleration = _as_vector(getattr(status, "ego_acceleration", None), 2)
        command_values = _as_vector(getattr(status, "driving_command", None), 4)
        pose_is_global = bool(getattr(status, "in_global_frame", False))

        cameras = getattr(frame, "cameras", None)
        camera = getattr(cameras, "cam_f0", None)
        image_path = resolve_camera_path(
            getattr(camera, "camera_path", None), camera_root
        )
        if image_path is None and camera_paths is not None:
            data_path = camera_paths.get(token)
            if data_path:
                image_path = os.path.join(camera_root, data_path) if camera_root else data_path

        ordinal = index
        if ordinal_by_token is not None:
            ordinal = int(ordinal_by_token.get(token, index))

        views.append(
            FrameView(
                scene_token=initial_token or scene_token,
                token=token,
                log_name=log_name,
                stream_id=stream_id,
                timestamp_us=timestamp_us,
                ordinal=ordinal,
                ego=np.concatenate([velocity, acceleration]).astype(np.float32),
                command=tuple(int(round(value)) for value in command_values),
                pose=pose.astype(np.float32),
                pose_is_global=pose_is_global,
                image_path=image_path,
                roadblock_ids=tuple(getattr(frame, "roadblock_ids", ()) or ()),
                source="synthetic" if is_synthetic else "log",
            )
        )
    return views


def dedupe_frames(frames: Iterable[FrameView]) -> list[FrameView]:
    """Deduplicate overlapping scene windows and assign per-stream ordinals."""
    unique: dict[str, FrameView] = {}
    for frame in frames:
        current = unique.get(frame.token)
        if current is None or (current.image_path is None and frame.image_path is not None):
            unique[frame.token] = frame

    ordered = sorted(
        unique.values(),
        key=lambda item: (item.stream_id, item.timestamp_us, item.token),
    )
    counters: dict[str, int] = {}
    result: list[FrameView] = []
    for frame in ordered:
        ordinal = counters.get(frame.stream_id, 0)
        counters[frame.stream_id] = ordinal + 1
        result.append(replace(frame, ordinal=ordinal))
    return result


class NavsimSceneSource:
    """Thin wrapper around the official ``SceneLoader``.

    ``SceneLoader`` keeps every filtered log in memory. The default mode builds
    one loader per log file so the main indexing scripts stay bounded in memory;
    an explicit ``loader`` can still be injected for tests or small splits.
    """

    def __init__(
        self,
        spec: SplitSpec,
        load_cameras: bool = False,
        scene_filter: Any | None = None,
        loader: Any | None = None,
        frame_interval: int = 1,
        num_history_frames: int = 4,
        num_future_frames: int = 10,
        has_route: bool = False,
        log_names: Sequence[str] | None = None,
        tokens: Sequence[str] | None = None,
    ) -> None:
        self.spec = spec
        self.load_cameras = bool(load_cameras)
        self._log_filter = list(log_names) if log_names is not None else None
        if scene_filter is None:
            scene_filter = make_scene_filter(
                spec.version,
                log_names=log_names,
                tokens=tokens,
                num_history_frames=num_history_frames,
                num_future_frames=num_future_frames,
                frame_interval=frame_interval,
                has_route=has_route,
            )
        self.scene_filter = scene_filter
        self._loader = loader
        self._sensor_config = None

    @property
    def num_history_frames(self) -> int:
        return int(getattr(self.scene_filter, "num_history_frames", 4))

    @property
    def num_future_frames(self) -> int:
        return int(getattr(self.scene_filter, "num_future_frames", 10))

    def _sensor(self) -> Any:
        if self._sensor_config is None:
            cam_iterations = (
                (self.num_history_frames - 1,) if self.load_cameras else None
            )
            self._sensor_config = make_sensor_config(
                self.spec.version,
                load_cameras=self.load_cameras,
                cam_iterations=cam_iterations,
            )
        return self._sensor_config

    def _full_loader(self) -> Any:
        if self._loader is None:
            self._loader = make_scene_loader(
                self.spec.version, self.spec, self.scene_filter, self._sensor()
            )
        return self._loader

    def _loader_for_log(self, log_name: str) -> Any:
        scene_filter = replace(self.scene_filter, log_names=[log_name])
        return make_scene_loader(self.spec.version, self.spec, scene_filter, self._sensor())

    def log_names(self) -> list[str]:
        if not os.path.isdir(self.spec.log_dir):
            return []
        names = sorted(
            name[: -len(".pkl")]
            for name in os.listdir(self.spec.log_dir)
            if name.endswith(".pkl")
        )
        if self._log_filter is not None:
            allowed = set(self._log_filter)
            names = [name for name in names if name in allowed]
        return names

    def iter_log_units(self) -> Iterator[tuple[str, Any]]:
        if self._loader is not None:
            yield "", self._loader
            return
        for log_name in self.log_names():
            yield log_name, self._loader_for_log(log_name)

    def scene_tokens(self) -> list[str]:
        return list(self._full_loader().tokens)

    def scene(self, token: str) -> Any:
        return self._full_loader().get_scene_from_token(token)

    def scenes(self) -> Iterator[Any]:
        for token in self.scene_tokens():
            yield self.scene(token)

    def _views(self, loader: Any, log_name: str = "") -> list[FrameView]:
        camera_paths = None
        if self.load_cameras and log_name:
            log_path = os.path.join(self.spec.log_dir, f"{log_name}.pkl")
            camera_paths = load_camera_paths(log_path)
        views: list[FrameView] = []
        for token in loader.tokens:
            views.extend(
                frame_views(
                    loader.get_scene_from_token(token),
                    self.spec.sensor_dir,
                    self.spec.synthetic_sensor_dir,
                    camera_paths=camera_paths,
                )
            )
        return views

    def frames_by_scene(self) -> dict[str, list[FrameView]]:
        result: dict[str, list[FrameView]] = {}
        for log_name, loader in self.iter_log_units():
            camera_paths = None
            if self.load_cameras and log_name:
                camera_paths = load_camera_paths(
                    os.path.join(self.spec.log_dir, f"{log_name}.pkl")
                )
            for token in loader.tokens:
                result[token] = frame_views(
                    loader.get_scene_from_token(token),
                    self.spec.sensor_dir,
                    self.spec.synthetic_sensor_dir,
                    camera_paths=camera_paths,
                )
        return result

    def frames(self, dedupe: bool = True) -> list[FrameView]:
        collected: list[FrameView] = []
        for log_name, loader in self.iter_log_units():
            collected.extend(self._views(loader, log_name))
        if dedupe:
            return dedupe_frames(collected)
        return collected

    def frames_by_log(self, dedupe: bool = True) -> dict[str, list[FrameView]]:
        grouped: dict[str, list[FrameView]] = {}
        for log_name, loader in self.iter_log_units():
            views = self._views(loader, log_name)
            frames = dedupe_frames(views) if dedupe else views
            if log_name:
                grouped[log_name] = frames
            else:
                for frame in frames:
                    grouped.setdefault(frame.stream_id, []).append(frame)
        for frames in grouped.values():
            frames.sort(key=lambda item: item.timestamp_us)
        return grouped

    def frame_index(self, dedupe: bool = True) -> dict[str, FrameView]:
        return {frame.token: frame for frame in self.frames(dedupe=dedupe)}
