"""Official navtest scene enumeration shared by the scoring and cache scripts.

The navtest split is defined by the scene-filter log list intersected with the
split's ``test_logs``, and a scene token belongs to the log of its first frame.
Both scripts that touch the official metric cache need that mapping, so it lives
here instead of inside one entry point.
"""

from __future__ import annotations

import yaml

from memwam.data import devkit


def navtest_log_names(
    split_config: str, split_logs_key: str, scene_filter: str
) -> list[str]:
    """Official navtest log list (scene-filter logs intersected with the split)."""
    with open(scene_filter, "r", encoding="utf-8") as handle:
        filter_logs = list(yaml.safe_load(handle).get("log_names") or [])
    with open(split_config, "r", encoding="utf-8") as handle:
        split_logs = list(yaml.safe_load(handle).get(split_logs_key) or [])
    allowed = set(split_logs)
    return [name for name in filter_logs if name in allowed]


def token_to_log(
    log_dir: str, log_names: list[str], scene_filter_path: str
) -> dict[str, str]:
    """Map every navtest scene token to its log using the official SceneLoader."""
    scene_filter = devkit.load_scene_filter("v1", scene_filter_path)
    scene_filter.log_names = log_names
    loader = devkit.make_scene_loader(
        "v1",
        devkit.SplitSpec(
            name="navtest",
            version=devkit.NavsimVersion.V1,
            data_split="test",
            log_dir=log_dir,
            sensor_dir=log_dir,
            synthetic_scene_dir=None,
            synthetic_sensor_dir=None,
            devkit_root=devkit.devkit_root("v1"),
        ),
        scene_filter,
        devkit.make_sensor_config("v1", load_cameras=False),
    )
    mapping = {}
    for token in loader.tokens:
        mapping[token] = loader.scene_frames_dicts[token][0]["log_name"]
    return mapping
