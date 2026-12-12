"""Host adapters: how the frozen world-action model enters the pipeline.

``MockHost`` uses the synthetic frame itself, so the whole pipeline runs with no
GPU and no checkpoint. The real backbone adapter lives in :mod:`dcrm.host.simwam`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Protocol, Sequence

import numpy as np

from .schema import Candidate, FrameRecord


@dataclass
class HostOutput:
    scene_tokens: np.ndarray  # (M, scene_dim)
    ego: np.ndarray  # (ego_dim,)
    candidates: Sequence[Candidate]

    def __post_init__(self) -> None:
        self.scene_tokens = np.asarray(self.scene_tokens, dtype=np.float32)
        self.ego = np.asarray(self.ego, dtype=np.float32)
        self.candidates = tuple(self.candidates)


class HostAdapter(Protocol):
    def run(self, frame: FrameRecord) -> HostOutput: ...


class MockHost:
    """Returns the synthetic frame unchanged; optional Gaussian perturbation."""

    def __init__(self, noise_std: float = 0.0, seed: int = 0) -> None:
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)

    def run(self, frame: FrameRecord) -> HostOutput:
        tokens = frame.scene_tokens
        ego = frame.ego
        if self.noise_std > 0:
            tokens = tokens + self._rng.normal(0.0, self.noise_std, size=tokens.shape).astype(
                np.float32
            )
            ego = ego + self._rng.normal(0.0, self.noise_std, size=ego.shape).astype(np.float32)
        return HostOutput(scene_tokens=tokens, ego=ego, candidates=frame.candidates)


def describe_host(output: HostOutput) -> Dict[str, Any]:
    """Small helper used by the demo script and tests."""
    return {
        "scene_tokens": tuple(output.scene_tokens.shape),
        "ego": tuple(output.ego.shape),
        "n_candidates": len(output.candidates),
    }
