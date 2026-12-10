"""Data contract.

Every upper-level module depends only on the structures defined here. To plug in
real data, implement a ``FrameSource`` (see cache.py) that translates raw
records into ``FrameRecord``; nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import numpy as np

RESULT_NAMES: Tuple[str, ...] = ("NC", "DAC", "TTC", "EP", "DDC", "COMFORT")
EGO_DIM = 8
DESC_DIM = 8
RESULT_DIM = len(RESULT_NAMES)
AUX_DIM = 3  # nearby agents / min TTC / candidate-to-GT distance


def _check(
    value: object,
    shape: Tuple[int, ...],
    name: str,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != shape:
        raise ValueError(f"{name} expected shape {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    if lo is not None and float(arr.min()) < lo:
        raise ValueError(f"{name} has values below {lo}")
    if hi is not None and float(arr.max()) > hi:
        raise ValueError(f"{name} has values above {hi}")
    return arr


@dataclass(frozen=True, eq=False)
class Candidate:
    """One candidate trajectory with its offline evaluation result."""

    cand_id: int
    waypoints: np.ndarray  # (K, 2) waypoints in ego frame
    desc: np.ndarray  # (DESC_DIM,) maneuver descriptor
    base_score: float  # raw score from the frozen scorer
    result: np.ndarray  # (RESULT_DIM,) metrics normalized to [0, 1]
    passed: bool
    aux: np.ndarray  # (AUX_DIM,)

    def __post_init__(self) -> None:
        waypoints = np.asarray(self.waypoints, dtype=np.float32)
        if waypoints.ndim != 2 or waypoints.shape[1] != 2 or waypoints.shape[0] < 2:
            raise ValueError(f"waypoints expected (K>=2, 2), got {waypoints.shape}")
        object.__setattr__(self, "waypoints", waypoints)
        object.__setattr__(self, "desc", _check(self.desc, (DESC_DIM,), "desc"))
        object.__setattr__(self, "result", _check(self.result, (RESULT_DIM,), "result", 0.0, 1.0))
        object.__setattr__(self, "aux", _check(self.aux, (AUX_DIM,), "aux"))
        object.__setattr__(self, "base_score", float(self.base_score))
        object.__setattr__(self, "passed", bool(self.passed))
        if self.cand_id < 0:
            raise ValueError("cand_id must be >= 0")


@dataclass(frozen=True, eq=False)
class FrameRecord:
    """Full observation of one frame: scene tokens, ego state, candidates."""

    scene_id: str
    frame_id: str
    split: str
    pose: np.ndarray  # (4,) x, y, sin(yaw), cos(yaw)
    ego: np.ndarray  # (EGO_DIM,)
    scene_tokens: np.ndarray  # (N, d) frozen encoder output
    command: int
    candidates: Sequence[Candidate]

    def __post_init__(self) -> None:
        tokens = np.asarray(self.scene_tokens, dtype=np.float32)
        if tokens.ndim != 2 or tokens.shape[0] < 1:
            raise ValueError(f"scene_tokens expected (N>=1, d), got {tokens.shape}")
        object.__setattr__(self, "scene_tokens", tokens)
        object.__setattr__(self, "pose", _check(self.pose, (4,), "pose"))
        object.__setattr__(self, "ego", _check(self.ego, (EGO_DIM,), "ego"))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        if not self.candidates:
            raise ValueError("candidate list must not be empty")
        ids = [c.cand_id for c in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("cand_id must be unique within a frame")
        object.__setattr__(self, "command", int(self.command))

    @property
    def n_candidates(self) -> int:
        return len(self.candidates)


@dataclass(frozen=True, eq=False)
class FrameKeys:
    """Encoded keys of one frame on each index column.

    scene         : pooled scene vector, diagnostics only
    pose_frame    : frame-level pose key (used when pose_query is ego/scene)
    decision      : (C, D) per-candidate decision key
    pose_endpoint : (C, D) per-candidate endpoint-pose key (pose_query=endpoint)
    """

    scene: np.ndarray
    pose_frame: np.ndarray
    decision: np.ndarray
    pose_endpoint: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        scene = np.asarray(self.scene, dtype=np.float32)
        pose = np.asarray(self.pose_frame, dtype=np.float32)
        decision = np.asarray(self.decision, dtype=np.float32)
        if scene.ndim != 1 or pose.ndim != 1:
            raise ValueError("scene / pose_frame must be 1-D")
        if decision.ndim != 2 or decision.shape[0] < 1:
            raise ValueError(f"decision expected (C>=1, D), got {decision.shape}")
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "pose_frame", pose)
        object.__setattr__(self, "decision", decision)
        if self.pose_endpoint is not None:
            endpoint = np.asarray(self.pose_endpoint, dtype=np.float32)
            if endpoint.shape[0] != decision.shape[0]:
                raise ValueError("pose_endpoint and decision have different candidate counts")
            object.__setattr__(self, "pose_endpoint", endpoint)

    @property
    def n_candidates(self) -> int:
        return self.decision.shape[0]


@dataclass(frozen=True, eq=False)
class MemoryEntry:
    """One memory record: a (frame, candidate) pair.

    ``n`` and ``sigma`` are the effective sample size and result dispersion after
    deduplication. ``sigma`` is a scalar approximation: the mean of per-dimension
    standard deviations. Merging uses the total-variance formula.
    """

    entry_id: int
    scene_id: str
    frame_id: str
    cand_id: int
    key_dec: np.ndarray
    key_pos: np.ndarray
    desc: np.ndarray
    result: np.ndarray
    n: int
    sigma: float
    struct_id: int
    bucket_id: int

    def __post_init__(self) -> None:
        key_dec = np.asarray(self.key_dec, dtype=np.float32)
        key_pos = np.asarray(self.key_pos, dtype=np.float32)
        if key_dec.ndim != 1 or key_pos.ndim != 1:
            raise ValueError("key_dec / key_pos must be 1-D")
        object.__setattr__(self, "key_dec", key_dec)
        object.__setattr__(self, "key_pos", key_pos)
        object.__setattr__(self, "desc", _check(self.desc, (DESC_DIM,), "desc"))
        object.__setattr__(self, "result", _check(self.result, (RESULT_DIM,), "result", 0.0, 1.0))
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "sigma", float(self.sigma))
        object.__setattr__(self, "struct_id", int(self.struct_id))
        object.__setattr__(self, "bucket_id", int(self.bucket_id))
        if self.n < 1:
            raise ValueError("n must be >= 1")
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")

    def with_updates(self, **kwargs: object) -> "MemoryEntry":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class RetrievedEntry:
    """One retrieval hit."""

    entry_id: int
    sim: float
    weight: float
    result: np.ndarray
    n: int
    sigma: float
