"""Tests for YAML presets and result provenance."""

from __future__ import annotations

import argparse
import json
import os

import pytest

from dcrm import paths
from dcrm.experiments.config import apply_defaults, load_config
from dcrm.experiments.provenance import dataset_summary, git_state, save_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="mini")
    parser.add_argument("--max-mem", type=int, default=4)
    parser.add_argument("--exclude-same-log", action="store_true")
    return parser


def test_config_defaults_and_cli_override(tmp_path):
    path = tmp_path / "preset.yaml"
    path.write_text("split: trainval\nmax_mem: 12\nexclude_same_log: true\n", encoding="utf-8")

    parser = _parser()
    assert load_config(str(path))["max_mem"] == 12
    apply_defaults(parser, str(path))
    args = parser.parse_args([])
    assert (args.split, args.max_mem, args.exclude_same_log) == ("trainval", 12, True)

    args = parser.parse_args(["--max-mem", "3"])
    assert args.max_mem == 3


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "preset.yaml"
    path.write_text("unknown_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        apply_defaults(_parser(), str(path))


def test_git_state_reports_commit():
    state = git_state()
    assert isinstance(state["commit"], str)
    assert state["commit"]


def test_dataset_summary_counts_split(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "NAVSIM_DATA_ROOT", str(tmp_path / "data"))
    log_dir = tmp_path / "data" / "navsim_logs" / "mini"
    sensor_dir = tmp_path / "data" / "sensor_blobs" / "mini"
    log_dir.mkdir(parents=True)
    sensor_dir.mkdir(parents=True)
    for name in ("a.pkl", "b.pkl"):
        (log_dir / name).write_bytes(b"")
    (sensor_dir / "a").mkdir()

    summary = dataset_summary("mini", "v1")
    assert summary["logs"] == 2
    assert summary["sensor_logs"] == 1


def test_save_json_writes_meta(tmp_path):
    path = tmp_path / "result.json"
    save_json(str(path), {"value": 1}, config={"split": "mini"}, split="mini", version="v1")

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["value"] == 1
    assert data["meta"]["config"]["split"] == "mini"
    assert "commit" in data["meta"]["git"]
    assert data["meta"]["dataset"]["split"] == "mini"
    assert data["meta"]["dataset"]["logs"] >= -1
