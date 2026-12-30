"""Storage and validation for static-structure and strategy memory banks."""

from __future__ import annotations

import os
from typing import Any

import numpy as np


def _validate_common(
    keys: np.ndarray,
    prototype_usage: np.ndarray,
    member_tokens,
    member_logs,
    member_proto,
) -> dict[str, Any]:
    keys = np.asarray(keys, dtype=np.float32)
    prototype_usage = np.asarray(prototype_usage, dtype=np.float32)
    if keys.ndim != 2:
        raise ValueError(f"expected 2D prototype keys, got {keys.shape}")
    if not np.isfinite(keys).all():
        raise ValueError("prototype keys contain non-finite values")
    if prototype_usage.shape != (keys.shape[0],):
        raise ValueError(
            f"usage shape {prototype_usage.shape} != {keys.shape[0]}"
        )
    if len(member_tokens) != len(member_proto):
        raise ValueError("member token/prototype length mismatch")
    if len(member_logs) != len(member_proto):
        raise ValueError("member log/prototype length mismatch")
    return {
        "prototypes": int(keys.shape[0]),
        "key_dim": int(keys.shape[1]),
        "members": int(len(member_proto)),
        "active_prototypes": int((prototype_usage > 0).sum()),
    }


def save_static_structure_bank(
    path: str,
    *,
    keys: np.ndarray,
    tokens: np.ndarray,
    prototype_latents: np.ndarray,
    prototype_usage: np.ndarray,
    member_tokens,
    member_logs,
    member_proto,
) -> dict[str, Any]:
    stats = _validate_common(
        keys, prototype_usage, member_tokens, member_logs, member_proto
    )
    if tokens.ndim != 3 or prototype_latents.ndim != 5:
        raise ValueError(
            f"invalid static memory shapes: {tokens.shape}, {prototype_latents.shape}"
        )
    if not np.isfinite(tokens).all() or not np.isfinite(
        prototype_latents
    ).all():
        raise ValueError("static structure memory contains non-finite values")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        keys=np.asarray(keys, dtype=np.float32),
        tokens=np.asarray(tokens, dtype=np.float16),
        prototype_latents=np.asarray(
            prototype_latents, dtype=np.float16
        ),
        prototype_usage=np.asarray(prototype_usage, dtype=np.float32),
        member_tokens=np.asarray(list(member_tokens), dtype=object),
        member_logs=np.asarray(list(member_logs), dtype=object),
        member_proto=np.asarray(member_proto, dtype=np.int32),
    )
    stats.update(
        {
            "tokens_shape": list(tokens.shape),
            "prototype_latents_shape": list(prototype_latents.shape),
            "bank_file": path,
        }
    )
    return stats


def save_strategy_bank(
    path: str,
    *,
    keys: np.ndarray,
    strategy_probs: np.ndarray,
    strategy_trajectories: np.ndarray,
    prototype_usage: np.ndarray,
    member_tokens,
    member_logs,
    member_proto,
) -> dict[str, Any]:
    stats = _validate_common(
        keys, prototype_usage, member_tokens, member_logs, member_proto
    )
    if strategy_probs.ndim != 2 or strategy_trajectories.ndim != 3:
        raise ValueError(
            f"invalid strategy memory shapes: "
            f"{strategy_probs.shape}, {strategy_trajectories.shape}"
        )
    if not np.isfinite(strategy_probs).all() or not np.isfinite(
        strategy_trajectories
    ).all():
        raise ValueError("strategy memory contains non-finite values")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        keys=np.asarray(keys, dtype=np.float32),
        strategy_probs=np.asarray(strategy_probs, dtype=np.float32),
        strategy_trajectories=np.asarray(
            strategy_trajectories, dtype=np.float32
        ),
        prototype_usage=np.asarray(prototype_usage, dtype=np.float32),
        member_tokens=np.asarray(list(member_tokens), dtype=object),
        member_logs=np.asarray(list(member_logs), dtype=object),
        member_proto=np.asarray(member_proto, dtype=np.int32),
    )
    stats.update(
        {
            "strategy_probs_shape": list(strategy_probs.shape),
            "strategy_trajectories_shape": list(
                strategy_trajectories.shape
            ),
            "bank_file": path,
        }
    )
    return stats


def load_static_structure_bank(path: str) -> dict[str, Any]:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"missing static structure bank: {path}")
    payload = np.load(path, allow_pickle=True)
    return {
        "keys": np.asarray(payload["keys"], dtype=np.float32),
        "tokens": np.asarray(payload["tokens"], dtype=np.float16),
        "prototype_latents": np.asarray(
            payload["prototype_latents"], dtype=np.float16
        ),
        "prototype_usage": np.asarray(
            payload["prototype_usage"], dtype=np.float32
        ),
        "member_tokens": [
            str(token) for token in payload["member_tokens"].tolist()
        ],
        "member_logs": [
            str(log) for log in payload["member_logs"].tolist()
        ],
        "member_proto": np.asarray(payload["member_proto"], dtype=np.int32),
    }


def load_strategy_bank(path: str) -> dict[str, Any]:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"missing strategy bank: {path}")
    payload = np.load(path, allow_pickle=True)
    return {
        "keys": np.asarray(payload["keys"], dtype=np.float32),
        "strategy_probs": np.asarray(
            payload["strategy_probs"], dtype=np.float32
        ),
        "strategy_trajectories": np.asarray(
            payload["strategy_trajectories"], dtype=np.float32
        ),
        "prototype_usage": np.asarray(
            payload["prototype_usage"], dtype=np.float32
        ),
        "member_tokens": [
            str(token) for token in payload["member_tokens"].tolist()
        ],
        "member_logs": [
            str(log) for log in payload["member_logs"].tolist()
        ],
        "member_proto": np.asarray(payload["member_proto"], dtype=np.int32),
    }


def save_action_prior_bank(
    path: str,
    *,
    keys: np.ndarray,
    mode_trajectories: np.ndarray,
    mode_probs: np.ndarray,
    prototype_usage: np.ndarray,
    member_tokens,
    member_logs,
    member_proto,
) -> dict[str, Any]:
    stats = _validate_common(
        keys, prototype_usage, member_tokens, member_logs, member_proto
    )
    if mode_trajectories.ndim != 4 or mode_probs.ndim != 2:
        raise ValueError(
            f"invalid action-prior memory shapes: "
            f"{mode_trajectories.shape}, {mode_probs.shape}"
        )
    if keys.shape[0] != mode_trajectories.shape[0] or (
        mode_probs.shape != mode_trajectories.shape[:2]
    ):
        raise ValueError("action-prior prototype/mode shape mismatch")
    if not (
        np.isfinite(mode_trajectories).all()
        and np.isfinite(mode_probs).all()
    ):
        raise ValueError("action-prior memory contains non-finite values")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        keys=np.asarray(keys, dtype=np.float32),
        mode_trajectories=np.asarray(mode_trajectories, dtype=np.float32),
        mode_probs=np.asarray(mode_probs, dtype=np.float32),
        prototype_usage=np.asarray(prototype_usage, dtype=np.float32),
        member_tokens=np.asarray(list(member_tokens), dtype=object),
        member_logs=np.asarray(list(member_logs), dtype=object),
        member_proto=np.asarray(member_proto, dtype=np.int32),
    )
    stats.update(
        {
            "mode_trajectories_shape": list(mode_trajectories.shape),
            "mode_probs_shape": list(mode_probs.shape),
            "bank_file": path,
        }
    )
    return stats


def load_action_prior_bank(path: str) -> dict[str, Any]:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"missing action-prior bank: {path}")
    payload = np.load(path, allow_pickle=True)
    return {
        "keys": np.asarray(payload["keys"], dtype=np.float32),
        "mode_trajectories": np.asarray(
            payload["mode_trajectories"], dtype=np.float32
        ),
        "mode_probs": np.asarray(payload["mode_probs"], dtype=np.float32),
        "prototype_usage": np.asarray(
            payload["prototype_usage"], dtype=np.float32
        ),
        "member_tokens": [
            str(token) for token in payload["member_tokens"].tolist()
        ],
        "member_logs": [
            str(log) for log in payload["member_logs"].tolist()
        ],
        "member_proto": np.asarray(payload["member_proto"], dtype=np.int32),
    }
