"""Output of one host call: scene tokens, ego state and scored candidates.

The real backbone adapter lives in :mod:`dcrm.host.simwam`; this module only
holds the data contract it returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .schema import Candidate


@dataclass
class HostOutput:
    scene_tokens: np.ndarray  # (M, scene_dim)
    ego: np.ndarray  # (ego_dim,)
    candidates: Sequence[Candidate]

    def __post_init__(self) -> None:
        self.scene_tokens = np.asarray(self.scene_tokens, dtype=np.float32)
        self.ego = np.asarray(self.ego, dtype=np.float32)
        self.candidates = tuple(self.candidates)
