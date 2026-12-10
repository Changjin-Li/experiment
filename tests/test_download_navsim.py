"""Offline tests for the NAVSIM download helper."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import tarfile
from pathlib import Path

import pytest


def _load_module():
    path = Path(__file__).resolve().parents[1] / "data" / "download_navsim.py"
    spec = importlib.util.spec_from_file_location("download_navsim", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


download_navsim = _load_module()


def test_plan_mini_camera_only():
    files = download_navsim.plan_files("mini")
    assert len(files) == 33
    assert files[0].name == "openscene_metadata_mini.tgz"
    assert files[1].name == "openscene_sensor_mini_camera_0.tgz"
    assert files[-1].name == "openscene_sensor_mini_camera_31.tgz"
    assert all(file.url.startswith("https://huggingface.co/") for file in files)


def test_plan_mini_with_lidar_and_mirror():
    files = download_navsim.plan_files("mini", source="hf-mirror", with_lidar=True)
    assert len(files) == 65
    assert all(file.url.startswith("https://hf-mirror.com/") for file in files)


def test_plan_modelscope_urls():
    files = download_navsim.plan_files("mini", source="modelscope")
    assert len(files) == 33
    assert all(file.url.startswith(download_navsim.MODELSCOPE_REPO) for file in files)
    assert "FilePath=openscene-v1.1/openscene_metadata_mini.tgz" in files[0].url
    assert "FilePath=openscene-v1.1/openscene_sensor_mini_camera/" in files[1].url
    navhard = download_navsim.plan_files("navhard_two_stage", source="modelscope")
    assert "FilePath=navsim-v2/navsim_v2.2_navhard_two_stage_hist_sensors.tar.gz" in navhard[1].url


def test_plan_test_and_navhard_and_navtrain():
    assert len(download_navsim.plan_files("test")) == 33
    navhard = download_navsim.plan_files("navhard_two_stage")
    assert [file.name for file in navhard] == [
        "navsim_v2.2_navhard_two_stage_curr_sensors.tar.gz",
        "navsim_v2.2_navhard_two_stage_hist_sensors.tar.gz",
        "navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz",
    ]
    navtrain = download_navsim.plan_files("navtrain")
    assert len(navtrain) == 65
    assert navtrain[-1].name == "navtrain_history_32.tgz"


def _write_tar(path: Path, members: dict[str, str]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def test_assemble_mini_layout(tmp_path):
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    _write_tar(
        download_dir / "openscene_metadata_mini.tgz",
        {"openscene-v1.1/meta_datas/mini/log_a.pkl": "log"},
    )
    _write_tar(
        download_dir / "openscene_sensor_mini_camera_0.tgz",
        {"openscene-v1.1/sensor_blobs/mini/log_a/CAM_F0/tok.jpg": "image"},
    )
    dest = tmp_path / "dataset"
    dest.mkdir()

    download_navsim.assemble("mini", str(download_dir), str(dest), keep_tmp=False)

    assert (dest / "navsim_logs" / "mini" / "log_a.pkl").is_file()
    assert (dest / "sensor_blobs" / "mini" / "log_a" / "CAM_F0" / "tok.jpg").is_file()
    download_navsim.validate("mini", str(dest))


def test_assemble_navtrain_layout(tmp_path):
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    _write_tar(
        download_dir / "openscene_metadata_trainval.tgz",
        {"openscene-v1.1/meta_datas/trainval/log_a.pkl": "log"},
    )
    _write_tar(
        download_dir / "navtrain_current_1.tgz",
        {"navtrain_current_1/log_a/CAM_F0/cur.jpg": "image"},
    )
    _write_tar(
        download_dir / "navtrain_history_1.tgz",
        {"navtrain_history_1/log_b/CAM_F0/hist.jpg": "image"},
    )
    dest = tmp_path / "dataset"
    dest.mkdir()

    download_navsim.assemble("navtrain", str(download_dir), str(dest), keep_tmp=False)

    assert (dest / "navsim_logs" / "trainval" / "log_a.pkl").is_file()
    assert (dest / "sensor_blobs" / "trainval" / "log_a" / "CAM_F0" / "cur.jpg").is_file()
    assert (dest / "sensor_blobs" / "trainval" / "log_b" / "CAM_F0" / "hist.jpg").is_file()
    download_navsim.validate("navtrain", str(dest))


def test_assemble_navhard_layout(tmp_path):
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    _write_tar(
        download_dir / "navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz",
        {"navhard_two_stage/synthetic_scene_pickles/scene.pkl": "scene"},
    )
    dest = tmp_path / "dataset"
    dest.mkdir()

    download_navsim.assemble("navhard_two_stage", str(download_dir), str(dest), keep_tmp=False)

    assert (dest / "navhard_two_stage" / "synthetic_scene_pickles" / "scene.pkl").is_file()
    download_navsim.validate("navhard_two_stage", str(dest))


def test_assemble_parallel_extraction(tmp_path):
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    _write_tar(
        download_dir / "openscene_metadata_mini.tgz",
        {"openscene-v1.1/meta_datas/mini/log_a.pkl": "log"},
    )
    for index in range(2):
        _write_tar(
            download_dir / f"openscene_sensor_mini_camera_{index}.tgz",
            {
                f"openscene-v1.1/sensor_blobs/mini/log_{index}/CAM_F0/{index}.jpg": "image"
            },
        )
    dest = tmp_path / "dataset"
    dest.mkdir()

    download_navsim.assemble(
        "mini", str(download_dir), str(dest), keep_tmp=False, extract_jobs=2
    )

    assert (dest / "sensor_blobs" / "mini" / "log_0" / "CAM_F0" / "0.jpg").is_file()
    assert (dest / "sensor_blobs" / "mini" / "log_1" / "CAM_F0" / "1.jpg").is_file()


def test_download_lock_blocks_second_run(tmp_path):
    directory = str(tmp_path)
    lock = download_navsim._acquire_lock(directory)
    with pytest.raises(RuntimeError):
        download_navsim._acquire_lock(directory)
    os.remove(lock)
    assert download_navsim._acquire_lock(directory)


def test_download_lock_recovers_stale_pid(tmp_path):
    directory = str(tmp_path)
    lock = os.path.join(directory, ".lock")
    with open(lock, "w", encoding="ascii") as handle:
        handle.write("99999999")
    assert download_navsim._acquire_lock(directory) == lock


def test_assemble_camera_filter(tmp_path):
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    _write_tar(
        download_dir / "openscene_metadata_mini.tgz",
        {"openscene-v1.1/meta_datas/mini/log_a.pkl": "log"},
    )
    _write_tar(
        download_dir / "openscene_sensor_mini_camera_0.tgz",
        {
            "openscene-v1.1/sensor_blobs/mini/log_a/CAM_F0/front.jpg": "front",
            "openscene-v1.1/sensor_blobs/mini/log_a/CAM_B0/back.jpg": "back",
        },
    )
    dest = tmp_path / "dataset"
    dest.mkdir()

    download_navsim.assemble(
        "mini", str(download_dir), str(dest), keep_tmp=False, cameras=["CAM_F0"]
    )

    assert (dest / "sensor_blobs" / "mini" / "log_a" / "CAM_F0" / "front.jpg").is_file()
    assert not (dest / "sensor_blobs" / "mini" / "log_a" / "CAM_B0").exists()
    assert (dest / "navsim_logs" / "mini" / "log_a.pkl").is_file()


def test_concurrent_assembles_use_isolated_tmp(tmp_path):
    import threading

    download_dirs = {}
    for split in ("mini", "test"):
        directory = tmp_path / f"downloads_{split}"
        directory.mkdir()
        _write_tar(
            directory / f"openscene_metadata_{split}.tgz",
            {f"openscene-v1.1/meta_datas/{split}/log.pkl": "log"},
        )
        _write_tar(
            directory / f"openscene_sensor_{split}_camera_0.tgz",
            {f"openscene-v1.1/sensor_blobs/{split}/log/CAM_F0/a.jpg": "image"},
        )
        download_dirs[split] = directory

    dest = tmp_path / "dataset"
    dest.mkdir()
    errors: list[BaseException] = []

    def run(split: str) -> None:
        try:
            download_navsim.assemble(split, str(download_dirs[split]), str(dest), keep_tmp=False)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(split,)) for split in download_dirs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert (dest / "navsim_logs" / "mini" / "log.pkl").is_file()
    assert (dest / "navsim_logs" / "test" / "log.pkl").is_file()
    assert (dest / "sensor_blobs" / "mini" / "log" / "CAM_F0" / "a.jpg").is_file()
    assert (dest / "sensor_blobs" / "test" / "log" / "CAM_F0" / "a.jpg").is_file()
    assert not (dest / ".navsim_download_tmp").exists()
