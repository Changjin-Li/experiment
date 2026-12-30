"""Helpers for official NAVSIM navtest prediction files and PDM reports."""

from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

FRAME_SIZE = (672, 384)
METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def read_frame(path: str) -> torch.Tensor:
    """Read and normalize one NAVSIM camera frame for SimWAM."""
    image = Image.open(path).convert("RGB").resize(
        FRAME_SIZE, Image.BILINEAR
    )
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def link_baseline_actions(
    baseline_dir: str, pred_dir: str, active_tokens: set[str]
) -> int:
    """Link baseline prediction files for inactive tokens."""
    names = [
        name
        for name in sorted(os.listdir(baseline_dir))
        if name.endswith(".npy") and name[:-4] not in active_tokens
    ]

    def link_one(name: str) -> int:
        target = os.path.join(pred_dir, name)
        if os.path.exists(target):
            return 0
        source = os.path.join(baseline_dir, name)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        return 1

    if not names:
        return 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        return int(sum(pool.map(link_one, names)))


def load_rows(path: str) -> dict[str, dict]:
    """Load official PDM rows keyed by token."""
    rows = {}
    if not path or not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["token"])] = row
    return rows


def summarize_metrics(rows: list[dict]) -> dict[str, float]:
    """Average official PDM metrics over rows."""
    summary = {}
    for key in METRIC_KEYS:
        values = []
        for row in rows:
            value = row.get(f"eval_{key}", row.get(key))
            if value is None:
                continue
            value = float(value)
            if np.isfinite(value):
                values.append(value)
        summary[key] = round(float(np.mean(values)), 5) if values else 0.0
    return summary


def paired_metrics(new_rows: list[dict], base_rows: list[dict]) -> dict:
    """Paired metric deltas with standard errors and win counts."""
    output = {}
    for key in METRIC_KEYS:
        deltas = []
        for row, base in zip(new_rows, base_rows):
            new_value = row.get(f"eval_{key}", row.get(key))
            base_value = base.get(f"eval_{key}", base.get(key))
            if new_value is None or base_value is None:
                continue
            deltas.append(float(new_value) - float(base_value))
        if not deltas:
            output[key] = {}
            continue
        array = np.asarray(deltas, dtype=np.float64)
        output[key] = {
            "delta": round(float(array.mean()), 6),
            "se": round(
                float(array.std(ddof=1) / np.sqrt(len(array))), 6
            )
            if len(array) > 1
            else 0.0,
            "wins": int((array > 1e-9).sum()),
            "losses": int((array < -1e-9).sum()),
            "ties": int((np.abs(array) <= 1e-9).sum()),
        }
    return output
