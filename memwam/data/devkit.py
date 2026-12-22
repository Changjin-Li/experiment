"""Version-isolated access to the official NAVSIM devkits.

NAVSIM v1 and v2 both ship a top-level package named ``navsim``, so only one
version can be loaded per Python process. This module selects the devkit root,
sets the environment variables that the devkit reads at import time, and builds
the official ``SceneFilter`` / ``SensorConfig`` / ``SceneLoader`` /
``MetricCacheLoader`` objects used by :mod:`memwam.data.navsim`.

Nothing here imports ``navsim`` at module import time: the import happens on
first use so that path and split utilities stay usable on machines without the
devkit dependencies.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Sequence

from memwam import paths


class NavsimVersion(str, Enum):
    V1 = "v1"
    V2 = "v2"


@dataclass(frozen=True)
class SplitSpec:
    """Resolved on-disk locations for one NAVSIM split."""

    name: str
    version: NavsimVersion
    data_split: str
    log_dir: str
    sensor_dir: str
    synthetic_scene_dir: str | None
    synthetic_sensor_dir: str | None
    devkit_root: str


def normalize_version(version: str | NavsimVersion | None) -> NavsimVersion:
    if isinstance(version, NavsimVersion):
        return version
    if version is None:
        return NavsimVersion.V1
    value = str(version).lower()
    if value == "v1":
        return NavsimVersion.V1
    if value == "v2":
        return NavsimVersion.V2
    raise ValueError(f"unknown NAVSIM version: {version}")


def devkit_root(version: str | NavsimVersion | None = None) -> str:
    resolved = normalize_version(version)
    sub = "navsim_v2" if resolved is NavsimVersion.V2 else "navsim"
    return os.path.join(paths.SIMWAM_ROOT, sub)


def _loaded_version(module: ModuleType) -> NavsimVersion | None:
    location = os.path.realpath(str(getattr(module, "__file__", "") or ""))
    if not location:
        return None
    if os.path.realpath(os.path.join(paths.SIMWAM_ROOT, "navsim_v2")) in location:
        return NavsimVersion.V2
    if os.path.realpath(os.path.join(paths.SIMWAM_ROOT, "navsim")) in location:
        return NavsimVersion.V1
    return None


def load_devkit(version: str | NavsimVersion | None = None) -> ModuleType:
    """Import the requested devkit, enforcing one version per process."""
    resolved = normalize_version(version)
    root = devkit_root(resolved)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"NAVSIM devkit root not found: {root}")

    data_root = paths.navsim_data_root(resolved.value)
    os.environ.setdefault("OPENSCENE_DATA_ROOT", data_root)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(data_root, "maps"))

    existing = sys.modules.get("navsim")
    if existing is not None:
        loaded = _loaded_version(existing)
        if loaded is None:
            raise RuntimeError(
                "navsim is already imported from an unknown location; "
                "start a clean process with the requested devkit on sys.path"
            )
        if loaded is not resolved:
            raise RuntimeError(
                f"navsim {loaded.value} is already imported in this process; "
                f"run {resolved.value} experiments in a separate process"
            )
        return existing

    other = devkit_root(
        NavsimVersion.V1 if resolved is NavsimVersion.V2 else NavsimVersion.V2
    )
    for entry in (root, other):
        while entry in sys.path:
            sys.path.remove(entry)
    sys.path.insert(0, root)

    return importlib.import_module("navsim")


def _dataclasses_module(version: str | NavsimVersion | None = None) -> ModuleType:
    load_devkit(version)
    return importlib.import_module("navsim.common.dataclasses")


def _dataloader_module(version: str | NavsimVersion | None = None) -> ModuleType:
    load_devkit(version)
    return importlib.import_module("navsim.common.dataloader")


def make_scene_filter(
    version: str | NavsimVersion | None,
    log_names: Sequence[str] | None = None,
    tokens: Sequence[str] | None = None,
    num_history_frames: int = 4,
    num_future_frames: int = 10,
    frame_interval: int = 1,
    has_route: bool = True,
    max_scenes: int | None = None,
    include_synthetic_scenes: bool = False,
    synthetic_scene_tokens: Sequence[str] | None = None,
    reactive_synthetic_initial_tokens: Sequence[str] | None = None,
) -> Any:
    """Build the official ``SceneFilter`` with explicit, version-safe fields."""
    module = _dataclasses_module(version)
    kwargs: dict[str, Any] = {
        "num_history_frames": int(num_history_frames),
        "num_future_frames": int(num_future_frames),
        "frame_interval": int(frame_interval),
        "has_route": bool(has_route),
        "max_scenes": max_scenes,
        "log_names": list(log_names) if log_names is not None else None,
        "tokens": list(tokens) if tokens is not None else None,
    }
    fields = {field.name for field in dataclasses.fields(module.SceneFilter)}
    if "include_synthetic_scenes" in fields:
        kwargs["include_synthetic_scenes"] = bool(include_synthetic_scenes)
        kwargs["synthetic_scene_tokens"] = (
            list(synthetic_scene_tokens) if synthetic_scene_tokens is not None else None
        )
        kwargs["reactive_synthetic_initial_tokens"] = (
            list(reactive_synthetic_initial_tokens)
            if reactive_synthetic_initial_tokens is not None
            else None
        )
    return module.SceneFilter(**kwargs)


def load_scene_filter(
    version: str | NavsimVersion | None,
    yaml_path: str,
) -> Any:
    """Load an official scene-filter yaml file into ``SceneFilter``."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "pyyaml is required to read official scene-filter files"
        ) from exc
    with open(yaml_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"scene filter file does not contain a mapping: {yaml_path}")
    module = _dataclasses_module(version)
    fields = {field.name for field in dataclasses.fields(module.SceneFilter)}
    kwargs = {key: value for key, value in data.items() if key in fields}
    return module.SceneFilter(**kwargs)


def make_sensor_config(
    version: str | NavsimVersion | None = None,
    load_cameras: bool = False,
    cam_iterations: Iterable[int] | None = None,
) -> Any:
    """Return a sensor config that either loads no sensors or only ``cam_f0``."""
    module = _dataclasses_module(version)
    if not load_cameras:
        return module.SensorConfig.build_no_sensors()
    include: bool | list[int] = True
    if cam_iterations is not None:
        include = sorted({int(value) for value in cam_iterations})
    return module.SensorConfig(
        cam_f0=include,
        cam_l0=False,
        cam_l1=False,
        cam_l2=False,
        cam_r0=False,
        cam_r1=False,
        cam_r2=False,
        cam_b0=False,
        lidar_pc=False,
    )


def make_scene_loader(
    version: str | NavsimVersion | None,
    spec: SplitSpec,
    scene_filter: Any,
    sensor_config: Any,
) -> Any:
    """Instantiate the official ``SceneLoader`` for v1 or v2."""
    module = _dataloader_module(version)
    log_dir = Path(spec.log_dir)
    sensor_dir = Path(spec.sensor_dir)
    if spec.version is NavsimVersion.V2:
        synthetic_sensor = (
            Path(spec.synthetic_sensor_dir) if spec.synthetic_sensor_dir else None
        )
        synthetic_scenes = (
            Path(spec.synthetic_scene_dir) if spec.synthetic_scene_dir else None
        )
        return module.SceneLoader(
            log_dir,
            sensor_dir,
            scene_filter,
            synthetic_sensor_path=synthetic_sensor,
            synthetic_scenes_path=synthetic_scenes,
            sensor_config=sensor_config,
        )
    return module.SceneLoader(log_dir, sensor_dir, scene_filter, sensor_config)


def make_metric_cache_loader(
    version: str | NavsimVersion | None = None,
    cache_root: str | None = None,
) -> Any:
    """Instantiate the official ``MetricCacheLoader``."""
    module = _dataloader_module(version)
    root = cache_root or paths.navsim_metric_cache(normalize_version(version).value)
    return module.MetricCacheLoader(Path(root))
