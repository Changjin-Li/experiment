"""Version-aware NAVSIM metric-cache access.

v1 stores caches as ``<root>/<log>/<scenario>/<token>/metric_cache.pkl`` while
v2 ships a ``metadata/*.csv`` index next to the cache tree. Both formats are
lzma-compressed pickles. The official ``MetricCacheLoader`` is used when it can
be imported; otherwise the cache tree is scanned directly so path utilities and
offline tests keep working without the devkit.
"""

from __future__ import annotations

import glob
import lzma
import os
import pickle
from enum import Enum
from typing import Any

from dcrm.data.devkit import normalize_version


class CacheLayout(str, Enum):
    V1_TREE = "v1_tree"
    V2_METADATA = "v2_metadata"


V1_METRIC_NAMES = ("NC", "DAC", "TTC", "EP", "DDC", "COMFORT")
V2_METRIC_NAMES = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "traffic_light_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "lane_keeping",
    "history_comfort",
)


def metric_names(version: str | None = None) -> tuple[str, ...]:
    return V2_METRIC_NAMES if normalize_version(version).value == "v2" else V1_METRIC_NAMES


def detect_layout(root: str) -> CacheLayout:
    metadata_dir = os.path.join(root, "metadata")
    if os.path.isdir(metadata_dir) and glob.glob(os.path.join(metadata_dir, "*.csv")):
        return CacheLayout.V2_METADATA
    return CacheLayout.V1_TREE


class MetricCacheIndex:
    """Lazy token -> path index with official-loader first and scan fallback."""

    def __init__(self, root: str, version: str | None = None) -> None:
        self.root = root
        self.version = normalize_version(version)
        self.layout = detect_layout(root)
        self._official: Any | None = None
        self._tokens: list[str] | None = None
        self._paths: dict[str, str] | None = None

    def _official_loader(self) -> Any:
        if self._official is None:
            from dcrm.data.devkit import make_metric_cache_loader

            self._official = make_metric_cache_loader(self.version, self.root)
        return self._official

    def _scan(self) -> None:
        paths: dict[str, str] = {}
        pattern = os.path.join(self.root, "**", "metric_cache.pkl")
        for path in glob.glob(pattern, recursive=True):
            token = os.path.basename(os.path.dirname(path))
            paths.setdefault(token, path)
        self._paths = paths
        self._tokens = sorted(paths)

    def tokens(self) -> list[str]:
        if self._tokens is not None:
            return list(self._tokens)
        try:
            self._tokens = [str(token) for token in self._official_loader().tokens]
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, IndexError):
            self._scan()
        return list(self._tokens or [])

    def path_for(self, token: str) -> str | None:
        if self._paths is None:
            self.tokens()
        if self._paths is None:
            self._scan()
        return (self._paths or {}).get(str(token))

    def load(self, token: str) -> dict[str, Any] | None:
        try:
            return self._official_loader().get_from_token(str(token))
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, IndexError):
            path = self.path_for(token)
            if not path:
                return None
            with lzma.open(path, "rb") as handle:
                return pickle.load(handle)
