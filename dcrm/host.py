"""Host adapters: how the frozen world-action model enters the pipeline.

``MockHost`` uses the synthetic frame itself, so the whole pipeline runs with no
GPU and no checkpoint. ``SimWAMHost`` documents the integration points for the
real backbone; it deliberately imports nothing heavy until implemented.

To wire SimWAM:
  1. clone https://github.com/H-EmbodVis/SimWAM and install navsim / navsim_v2;
  2. download the released weights (HuggingFace H-EmbodVis/SimWAM);
  3. expose (a) the action DiT's current-observation hidden states as
     ``scene_tokens`` and (b) N SDE-sampled trajectories as ``candidates``;
  4. compute per-candidate outcomes with the NAVSIM metric cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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


class SimWAMHost:
    """Adapter stub for the real backbone.

    The real implementation should:
      * load the frozen checkpoint once and put it in eval mode;
      * run the action expert to obtain observation hidden states;
      * sample N trajectories with the marginal-preserving SDE sampler used by
        FlowGRPO (group size is a config knob there);
      * attach offline outcomes from the NAVSIM metric cache.

    Keeping this class free of imports means the rest of the project stays
    runnable on machines without the backbone installed.
    """

    def __init__(
        self,
        repo_root: str | None = None,
        checkpoint: str | None = None,
        n_samples: int = 8,
        device: str = "cuda",
    ) -> None:
        if repo_root is None:
            raise ValueError("repo_root is required, e.g. 'third_party/SimWAM'")
        self.repo_root = repo_root
        self.checkpoint = checkpoint
        self.n_samples = int(n_samples)
        self.device = device

    def run(self, frame: FrameRecord) -> HostOutput:
        raise NotImplementedError(
            "Wire the frozen SimWAM action expert here: return observation hidden "
            "states and N SDE-sampled candidates. See the module docstring."
        )


def describe_host(output: HostOutput) -> Dict[str, Any]:
    """Small helper used by the demo script and tests."""
    return {
        "scene_tokens": tuple(output.scene_tokens.shape),
        "ego": tuple(output.ego.shape),
        "n_candidates": len(output.candidates),
    }
