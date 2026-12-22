"""Provenance metadata written next to every result JSON."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Mapping

from memwam import paths


def git_state(root: str | None = None) -> dict[str, Any]:
    """Return the current commit and whether the worktree is dirty."""
    root = root or paths.PROJECT_ROOT
    try:
        commit = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "-C", root, "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None}
    return {
        "commit": commit.stdout.strip() or "unknown",
        "dirty": bool(status.stdout.strip()),
    }


def runtime_info() -> dict[str, Any]:
    """Collect interpreter, host and optional CUDA information."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch"] = torch.__version__
    info["cuda"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def dataset_summary(split: str, version: str | None = None) -> dict[str, Any]:
    """Count logs and sensor directories for the resolved split."""
    from memwam.data.navsim import split_spec

    spec = split_spec(split, version)

    def count(path: str, suffix: str = "") -> int:
        try:
            return len([name for name in os.listdir(path) if name.endswith(suffix)])
        except FileNotFoundError:
            return -1

    return {
        "split": split,
        "version": spec.version.value,
        "data_split": spec.data_split,
        "logs": count(spec.log_dir, ".pkl"),
        "sensor_logs": count(spec.sensor_dir),
        "log_dir": spec.log_dir,
        "sensor_dir": spec.sensor_dir,
    }


def result_metadata(
    config: Mapping[str, Any] | None = None,
    split: str | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Assemble the metadata block stored under ``meta`` in result files."""
    meta: dict[str, Any] = {
        "git": git_state(),
        "runtime": runtime_info(),
        "config": dict(config or {}),
    }
    if split:
        meta["dataset"] = dataset_summary(split, version)
    return meta


def save_json(
    path: str,
    payload: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    split: str | None = None,
    version: str | None = None,
) -> None:
    """Write a result JSON with a ``meta`` block for reproducibility."""
    data = dict(payload)
    data["meta"] = result_metadata(config, split, version)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1)
