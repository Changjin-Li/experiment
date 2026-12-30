"""Storage, validation and leakage masking for episodic memory banks."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch


def record_exclusion_keys(records) -> list[str]:
    """Use log when available, otherwise token, as the leakage unit."""
    keys = []
    for row in records:
        record = dict(row) if not isinstance(row, dict) else row
        log = str(record.get("log", ""))
        token = str(record.get("token", ""))
        keys.append(log if log else token)
    return keys


def pairwise_exclusion_mask(
    tokens,
    logs,
    device: torch.device,
) -> torch.Tensor:
    """Mask same-log or same-token negatives inside a training batch."""
    tokens = list(tokens or [])
    logs = list(logs or [])
    if len(logs) < len(tokens):
        logs = logs + [""] * (len(tokens) - len(logs))
    keys = [
        log if log else token
        for token, log in zip(tokens, logs)
    ]
    mask = torch.tensor(
        [
            [left != right for right in keys]
            for left in keys
        ],
        device=device,
        dtype=torch.bool,
    )
    mask.fill_diagonal_(True)
    return mask


def build_bank_mask(
    bank_records,
    query_tokens: list[str],
    query_logs: list[str],
    device: torch.device,
) -> torch.Tensor | None:
    """Mask bank entries sharing a log/token with each query."""
    if bank_records is None or len(bank_records) == 0:
        return None
    bank_keys = record_exclusion_keys(bank_records)
    query_keys = [
        log if log else token
        for token, log in zip(query_tokens, query_logs)
    ]
    positions: dict[str, list[int]] = {}
    for index, key in enumerate(bank_keys):
        positions.setdefault(key, []).append(index)
    mask = torch.ones(
        len(query_keys),
        len(bank_keys),
        device=device,
        dtype=torch.bool,
    )
    for row, key in enumerate(query_keys):
        matched = positions.get(key)
        if matched:
            mask[row, matched] = False
    return mask


def validate_memory_bank(
    keys: np.ndarray,
    values: np.ndarray,
    records: list[dict] | None = None,
) -> dict[str, Any]:
    """Validate shapes and finite values before saving or training."""
    keys = np.asarray(keys, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    if keys.ndim != 2 or values.ndim != 2:
        raise ValueError(
            f"expected 2D bank tensors, got {keys.shape} and {values.shape}"
        )
    if keys.shape[0] != values.shape[0]:
        raise ValueError(
            f"bank entry mismatch: keys={keys.shape[0]} values={values.shape[0]}"
        )
    if not np.isfinite(keys).all():
        raise ValueError("memory bank keys contain non-finite values")
    if not np.isfinite(values).all():
        raise ValueError("memory bank values contain non-finite values")
    if records is not None and len(records) != keys.shape[0]:
        raise ValueError(
            f"records={len(records)} does not match entries={keys.shape[0]}"
        )
    return {
        "entries": int(keys.shape[0]),
        "key_dim": int(keys.shape[1]),
        "value_dim": int(values.shape[1]),
        "key_norm_mean": float(np.linalg.norm(keys, axis=-1).mean())
        if keys.shape[0] > 0
        else 0.0,
        "value_norm_mean": float(np.linalg.norm(values, axis=-1).mean())
        if values.shape[0] > 0
        else 0.0,
    }


def save_memory_bank(
    path: str,
    keys: np.ndarray,
    values: np.ndarray,
    records: list[dict],
) -> dict[str, Any]:
    """Validate and save an episodic memory bank as compressed NPZ."""
    stats = validate_memory_bank(keys, values, records)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        keys=np.asarray(keys, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        records=np.array(list(records), dtype=object),
    )
    stats["bank_file"] = path
    return stats


def load_memory_bank(path: str) -> dict[str, Any]:
    """Load a bank NPZ and return numpy arrays plus record metadata."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"missing memory bank: {path}")
    payload = np.load(path, allow_pickle=True)
    keys = np.asarray(payload["keys"], dtype=np.float32)
    values = np.asarray(payload["values"], dtype=np.float32)
    records = (
        [dict(row) for row in payload["records"].tolist()]
        if "records" in payload
        else None
    )
    stats = validate_memory_bank(keys, values, records)
    return {
        "keys": keys,
        "values": values,
        "records": records,
        "stats": stats,
    }


def load_memory_bank_tensors(
    path: str, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor, list[dict] | None]:
    """Load a bank directly to torch tensors for training or evaluation."""
    bank = load_memory_bank(path)
    keys = torch.from_numpy(bank["keys"]).to(device)
    values = torch.from_numpy(bank["values"]).to(device)
    return keys, values, bank["records"]
