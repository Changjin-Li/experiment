"""Offline tests for the NAVSIM v1/v2 dataset interface."""

from __future__ import annotations

import lzma
import os
import pickle
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from dcrm import paths
from dcrm.data import devkit, navsim
from dcrm.data.metric_cache import CacheLayout, MetricCacheIndex, detect_layout


@dataclass
class _EgoStatus:
    ego_pose: list[float]
    ego_velocity: list[float]
    ego_acceleration: list[float]
    driving_command: list[int]
    in_global_frame: bool = True


@dataclass
class _Camera:
    camera_path: str | None


@dataclass
class _Cameras:
    cam_f0: _Camera


@dataclass
class _Frame:
    token: str
    timestamp: int
    roadblock_ids: list[str]
    cameras: _Cameras
    ego_status: _EgoStatus


@dataclass
class _Meta:
    log_name: str
    scene_token: str
    initial_token: str
    corresponding_original_scene: str | None = None


@dataclass
class _Scene:
    scene_metadata: _Meta
    frames: list[_Frame]


def _frame(token: str, timestamp: int, camera_path: str | None, x: float) -> _Frame:
    return _Frame(
        token=token,
        timestamp=timestamp,
        roadblock_ids=["rb-1"],
        cameras=_Cameras(cam_f0=_Camera(camera_path=camera_path)),
        ego_status=_EgoStatus(
            ego_pose=[x, 1.0, 0.1],
            ego_velocity=[2.0, 0.5],
            ego_acceleration=[0.3, -0.1],
            driving_command=[1, 0, 0, 0],
        ),
    )


def _scene(log_name: str = "log-a", synthetic: bool = False) -> _Scene:
    meta = _Meta(
        log_name=log_name,
        scene_token="scene-1",
        initial_token="scene-1",
        corresponding_original_scene="orig-1" if synthetic else None,
    )
    frames = [_frame("tok-1", 100, "CAM_F0/tok-1.jpg", 10.0)]
    return _Scene(scene_metadata=meta, frames=frames)


def test_frame_views_maps_ego_pose_and_camera(tmp_path):
    view = navsim.frame_views(_scene(), str(tmp_path))[0]
    assert view.log_name == "log-a"
    assert view.stream_id == "log-a"
    assert view.token == "tok-1"
    assert view.source == "log"
    assert np.allclose(view.ego, [2.0, 0.5, 0.3, -0.1])
    assert view.command == (1, 0, 0, 0)
    assert np.allclose(view.pose, [10.0, 1.0, 0.1])
    assert view.pose_is_global is True
    assert view.image_path == os.path.join(str(tmp_path), "CAM_F0/tok-1.jpg")


def test_frame_views_handles_synthetic_scene(tmp_path):
    view = navsim.frame_views(
        _scene(synthetic=True),
        sensor_dir=str(tmp_path / "original"),
        synthetic_sensor_dir=str(tmp_path / "synthetic"),
    )[0]
    assert view.source == "synthetic"
    assert view.stream_id == "log-a::scene-1"
    assert view.image_path == os.path.join(str(tmp_path / "synthetic"), "CAM_F0/tok-1.jpg")


def test_dedupe_prefers_frame_with_image_and_orders_ordinals():
    first = navsim.frame_views(_scene(), sensor_dir="/sensor")[0]
    duplicate = navsim.frame_views(_scene(), sensor_dir="/sensor")[0]
    without_image = navsim.FrameView(
        scene_token=duplicate.scene_token,
        token=duplicate.token,
        log_name=duplicate.log_name,
        stream_id=duplicate.stream_id,
        timestamp_us=duplicate.timestamp_us,
        ordinal=0,
        ego=duplicate.ego,
        command=duplicate.command,
        pose=duplicate.pose,
        pose_is_global=True,
        image_path=None,
        roadblock_ids=duplicate.roadblock_ids,
        source="log",
    )
    later = navsim.FrameView(
        scene_token="scene-2",
        token="tok-2",
        log_name="log-a",
        stream_id="log-a",
        timestamp_us=200,
        ordinal=0,
        ego=first.ego,
        command=first.command,
        pose=first.pose,
        pose_is_global=True,
        image_path="/sensor/CAM_F0/tok-2.jpg",
        roadblock_ids=(),
        source="log",
    )
    ordered = navsim.dedupe_frames([without_image, first, later])
    assert [frame.token for frame in ordered] == ["tok-1", "tok-2"]
    assert ordered[0].image_path == os.path.join("/sensor", "CAM_F0/tok-1.jpg")
    assert [frame.ordinal for frame in ordered] == [0, 1]


def test_split_paths_v1_and_v2(monkeypatch):
    monkeypatch.setattr(paths, "NAVSIM_DATA_ROOT", "/data/v1")
    monkeypatch.setattr(paths, "NAVSIM_V2_DATA_ROOT", "/data/v2")
    assert paths.navsim_split_dirs("mini") == (
        os.path.join("/data/v1", "navsim_logs", "mini"),
        os.path.join("/data/v1", "sensor_blobs", "mini"),
    )
    assert paths.navsim_split_dirs("navtrain") == (
        os.path.join("/data/v1", "navsim_logs", "trainval"),
        os.path.join("/data/v1", "sensor_blobs", "trainval"),
    )
    assert paths.navsim_split_dirs("navtest", "v2") == (
        os.path.join("/data/v2", "navsim_logs", "test"),
        os.path.join("/data/v2", "sensor_blobs", "test"),
    )
    assert paths.navsim_synthetic_dirs("v2") == (
        os.path.join("/data/v2", "navhard_two_stage", "synthetic_scene_pickles"),
        os.path.join("/data/v2", "navhard_two_stage", "sensor_blobs"),
    )


def test_output_names_are_version_aware(monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS_ROOT", "/outputs")
    monkeypatch.setattr(paths, "RFWM_RESULTS", "/results")
    assert paths.clip_index_path("mini").endswith("clip_index.json")
    assert paths.clip_index_path("navtest", "v2").endswith("clip_index_navtest_v2.json")
    assert paths.place_index_path("navhard").endswith("place_index_navhard_v2.json")
    assert paths.result_path("eval.json").endswith("eval.json")
    assert paths.result_path("eval.json", "v2").endswith("eval_v2.json")


def test_split_spec_resolves_synthetic_dirs(monkeypatch):
    monkeypatch.setattr(paths, "NAVSIM_DATA_ROOT", "/data/v1")
    monkeypatch.setattr(paths, "NAVSIM_V2_DATA_ROOT", "/data/v2")
    spec = navsim.split_spec("navhard", "v2")
    assert spec.data_split == "test"
    assert spec.synthetic_scene_dir == os.path.join(
        "/data/v2", "navhard_two_stage", "synthetic_scene_pickles"
    )
    assert spec.synthetic_sensor_dir == os.path.join(
        "/data/v2", "navhard_two_stage", "sensor_blobs"
    )


def test_load_camera_paths_from_log(tmp_path):
    frames = [
        {"token": "tok-1", "cams": {"CAM_F0": {"data_path": "log-a/CAM_F0/a.jpg"}}},
        {"token": "tok-2", "cams": {}},
        {"token": "tok-3"},
    ]
    path = tmp_path / "log-a.pkl"
    with open(path, "wb") as handle:
        pickle.dump(frames, handle)
    assert navsim.load_camera_paths(str(path)) == {"tok-1": "log-a/CAM_F0/a.jpg"}


def test_frame_views_recovers_path_without_camera_path(tmp_path):
    scene = _scene()
    scene.frames[0].cameras = _Cameras(cam_f0=_Camera(camera_path=None))
    view = navsim.frame_views(
        scene,
        str(tmp_path),
        camera_paths={"tok-1": "log-a/CAM_F0/a.jpg"},
    )[0]
    assert view.image_path == os.path.join(str(tmp_path), "log-a/CAM_F0/a.jpg")


def test_log_name_filter_is_respected(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "NAVSIM_DATA_ROOT", str(tmp_path / "data"))
    log_dir = tmp_path / "data" / "navsim_logs" / "mini"
    log_dir.mkdir(parents=True)
    for name in ("a.pkl", "b.pkl", "c.pkl"):
        (log_dir / name).write_bytes(b"")

    spec = navsim.split_spec("mini", "v1")
    stub_filter = types.SimpleNamespace(num_history_frames=4, num_future_frames=10)
    filtered = navsim.NavsimSceneSource(spec, scene_filter=stub_filter, log_names=["b"])
    assert filtered.log_names() == ["b"]
    source_all = navsim.NavsimSceneSource(spec, scene_filter=stub_filter)
    assert source_all.log_names() == ["a", "b", "c"]


def test_metric_cache_fallback_scans_tree(tmp_path):
    token_dir = tmp_path / "log" / "scene_type" / "tok-1"
    token_dir.mkdir(parents=True)
    with lzma.open(token_dir / "metric_cache.pkl", "wb") as handle:
        pickle.dump({"score": 1.0}, handle)

    index = MetricCacheIndex(str(tmp_path), "v1")
    assert detect_layout(str(tmp_path)) is CacheLayout.V1_TREE
    assert index.tokens() == ["tok-1"]
    assert index.load("tok-1") == {"score": 1.0}
    assert index.load("missing") is None


def test_metric_cache_detects_metadata_layout(tmp_path):
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "cache.csv").write_text("path\n", encoding="utf-8")
    assert detect_layout(str(tmp_path)) is CacheLayout.V2_METADATA


def test_devkit_rejects_cross_version_import(monkeypatch):
    original = sys.modules.get("navsim")
    fake_file = os.path.join(paths.SIMWAM_ROOT, "navsim_v2", "navsim", "__init__.py")
    monkeypatch.setitem(sys.modules, "navsim", types.SimpleNamespace(__file__=fake_file))
    try:
        with pytest.raises(RuntimeError):
            devkit.load_devkit("v1")
        assert devkit.load_devkit("v2").__file__ == fake_file
    finally:
        if original is None:
            sys.modules.pop("navsim", None)
        else:
            sys.modules["navsim"] = original
