"""YAML experiment presets merged into argparse defaults."""

from __future__ import annotations

import argparse
from typing import Any


def load_config(path: str) -> dict[str, Any]:
    """Read one YAML preset as a flat mapping."""
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return dict(data)


def apply_defaults(parser: argparse.ArgumentParser, path: str) -> dict[str, Any]:
    """Apply YAML values as parser defaults; explicit CLI flags still win."""
    config = load_config(path)
    known = {action.dest for action in parser._actions}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(f"unknown config keys for this script: {', '.join(unknown)}")
    parser.set_defaults(**config)
    return config
