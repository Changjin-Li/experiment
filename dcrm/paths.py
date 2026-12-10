"""Centralised path configuration for RF-WM experiments.

Every path is environment-variable overridable so the same scripts run on the
lab AMAX server (code and data under ``/opt/data/private``), the previous
autodl machine, or a local checkout without editing the source.

Server example::

    export NAVSIM_DATA_ROOT=/opt/data/private/navsim_workspace/dataset
    export RFWM_CACHE_ROOT=/opt/data/private/navsim_workspace/rfwm_cache
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = os.environ.get(
    "RFWM_PROJECT_ROOT", str(Path(__file__).resolve().parents[1])
)

SIMWAM_ROOT = os.environ.get("SIMWAM_ROOT", os.path.join(PROJECT_ROOT, "third_party", "SimWAM"))
SIMWAM_SRC = os.path.join(SIMWAM_ROOT, "src")
NAVSIM_V1_ROOT = os.environ.get("NAVSIM_V1_ROOT", os.path.join(SIMWAM_ROOT, "navsim"))
NAVSIM_V2_ROOT = os.environ.get("NAVSIM_V2_ROOT", os.path.join(SIMWAM_ROOT, "navsim_v2"))

OUTPUTS_ROOT = os.environ.get("RFWM_OUTPUTS_ROOT", os.path.join(PROJECT_ROOT, "outputs"))
RFWM_RESULTS = os.environ.get("RFWM_RESULTS_ROOT", os.path.join(OUTPUTS_ROOT, "rfwm", "results"))
RFWM_DATA = os.environ.get("RFWM_DATA_ROOT", os.path.join(OUTPUTS_ROOT, "rfwm", "data"))

# NAVSIM dataset root; the workspace parent holds metric cache / eval / caches.
NAVSIM_DATA_ROOT = os.environ.get(
    "NAVSIM_DATA_ROOT", "/opt/data/private/navsim_workspace/dataset"
)
_NAVSIM_WORKSPACE = os.path.dirname(NAVSIM_DATA_ROOT.rstrip("/\\"))
NAVSIM_METRIC_CACHE = os.environ.get(
    "NAVSIM_METRIC_CACHE", os.path.join(_NAVSIM_WORKSPACE, "metric_cache")
)
NAVSIM_V2_DATA_ROOT = os.environ.get("NAVSIM_V2_DATA_ROOT", NAVSIM_DATA_ROOT)
_NAVSIM_V2_WORKSPACE = os.path.dirname(NAVSIM_V2_DATA_ROOT.rstrip("/\\"))
NAVSIM_V2_METRIC_CACHE = os.environ.get(
    "NAVSIM_V2_METRIC_CACHE", os.path.join(_NAVSIM_V2_WORKSPACE, "metric_cache")
)
NAVSIM_EXP_ROOT = os.environ.get(
    "NAVSIM_EXP_ROOT", os.path.join(_NAVSIM_WORKSPACE, "eval")
)

# Heavy intermediates belong on the data disk, not in the code checkout.
RFWM_CACHE_ROOT = os.environ.get(
    "RFWM_CACHE_ROOT", os.path.join(_NAVSIM_WORKSPACE, "rfwm_cache")
)
VIDEO_MEMORY_DIR = os.environ.get(
    "RFWM_VIDEO_MEMORY", os.path.join(RFWM_CACHE_ROOT, "dcrm_video_memory")
)
PLACE_LATENTS_DIR = os.environ.get(
    "RFWM_PLACE_LATENTS", os.path.join(RFWM_CACHE_ROOT, "dcrm_place_latents")
)
SIMWAM_ASSETS = os.environ.get(
    "SIMWAM_ASSETS", os.path.join(RFWM_CACHE_ROOT, "simwam_assets")
)
SIMWAM_CHECKPOINT = os.environ.get(
    "SIMWAM_CHECKPOINT", os.path.join(RFWM_CACHE_ROOT, "simwam_ckpt", "SimWAM.pt")
)
QUAL_DIR = os.environ.get("RFWM_QUAL_DIR", os.path.join(RFWM_CACHE_ROOT, "rfwm_qual"))


_V1_DATA_SPLITS = {
    "mini": "mini",
    "trainval": "trainval",
    "navtrain": "trainval",
    "navtest": "test",
}
_V2_DATA_SPLITS = {
    "navtest": "test",
    "navhard": "test",
    "navhard_two_stage": "test",
}
_V2_ONLY_SPLITS = {"navhard", "navhard_two_stage"}


def normalize_version(version: str | None = None) -> str:
    """Return ``v1`` or ``v2``; ``None`` keeps the historical v1 default."""
    if version is None:
        return "v1"
    value = str(version).lower()
    if value not in ("v1", "v2"):
        raise ValueError(f"unknown NAVSIM version: {version}")
    return value


def default_version(split: str) -> str:
    """Return the default NAVSIM version for a split name."""
    return "v2" if split in _V2_ONLY_SPLITS else "v1"


def navsim_data_root(version: str | None = None) -> str:
    return NAVSIM_V2_DATA_ROOT if normalize_version(version) == "v2" else NAVSIM_DATA_ROOT


def navsim_data_split(split: str, version: str | None = None) -> str:
    """Map a logical split name to the on-disk ``data_split`` directory."""
    resolved = normalize_version(version) if version is not None else default_version(split)
    table = _V2_DATA_SPLITS if resolved == "v2" else _V1_DATA_SPLITS
    return table.get(split, split)


def navsim_split_dirs(split: str, version: str | None = None) -> tuple[str, str]:
    """Return ``(metadata_dir, sensor_blob_dir)`` for a NAVSIM v1/v2 split."""
    resolved = normalize_version(version) if version is not None else default_version(split)
    root = navsim_data_root(resolved)
    data_split = navsim_data_split(split, resolved)
    return (
        os.path.join(root, "navsim_logs", data_split),
        os.path.join(root, "sensor_blobs", data_split),
    )


def navsim_synthetic_dirs(version: str | None = None) -> tuple[str, str]:
    """Return ``(synthetic_scene_dir, synthetic_sensor_dir)`` for v2 navhard."""
    root = navsim_data_root(normalize_version(version or "v2"))
    base = os.path.join(root, "navhard_two_stage")
    return (
        os.path.join(base, "synthetic_scene_pickles"),
        os.path.join(base, "sensor_blobs"),
    )


def navsim_metric_cache(version: str | None = None) -> str:
    return NAVSIM_V2_METRIC_CACHE if normalize_version(version) == "v2" else NAVSIM_METRIC_CACHE


def _index_name(prefix: str, split: str, version: str | None) -> str:
    resolved = normalize_version(version) if version is not None else default_version(split)
    if resolved == "v1":
        if split == "mini":
            return f"{prefix}.json"
        return f"{prefix}_{split}.json"
    return f"{prefix}_{split}_v2.json"


def clip_index_path(split: str, version: str | None = None) -> str:
    """Clip index for ``mini`` / ``trainval`` / ``navtrain`` / ``navtest`` / ``navhard``."""
    return os.path.join(OUTPUTS_ROOT, _index_name("clip_index", split, version))


def place_index_path(split: str, version: str | None = None) -> str:
    """Place index for ``mini`` / ``trainval`` / ``navtrain`` / ``navtest`` / ``navhard``."""
    return os.path.join(OUTPUTS_ROOT, "rfwm", _index_name("place_index", split, version))


def result_path(name: str, version: str | None = None) -> str:
    """Absolute path under the RF-WM results directory, version aware."""
    if normalize_version(version) == "v2":
        stem, ext = os.path.splitext(name)
        if not stem.endswith("_v2"):
            name = f"{stem}_v2{ext}"
    return os.path.join(RFWM_RESULTS, name)
