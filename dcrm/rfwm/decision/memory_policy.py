"""Memory-augmented planning policy.

The planner fuses place-memory statistics with the current-motion (constant
velocity) prediction through a small learned residual model:

    tau = tau_cv + Delta_theta(memory features, current state)

Memory features are the consolidated (weighted mean / std / mode) future
trajectories of previous visits to the same place, transplanted statistics and
their pose/time compatibility with the current visit.  A single remembered
trajectory is *not* executed directly: experiments show that blind retrieval or
selection is unreliable, while learned fusion beats the motion baseline by a
wide margin.

Low-exposure places fall back to the motion prediction, which implements the
"familiarity" side of the gate in its simplest form.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

TRAJ_DIM = 16  # 8 waypoints x 2


def _vector(sample: dict) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(sample["cv"], dtype=np.float32),
            np.asarray(sample.get("mean_res", np.zeros(TRAJ_DIM)), dtype=np.float32),
            np.asarray(sample.get("std_res", np.zeros(TRAJ_DIM)), dtype=np.float32),
            np.asarray(sample.get("mode", np.zeros(TRAJ_DIM)), dtype=np.float32),
            np.asarray(
                [
                    sample.get("speed", 0.0),
                    sample.get("accel", 0.0),
                    sample.get("n_mem", 0.0),
                    sample.get("log_dt", 0.0),
                    sample.get("pose_dpos", 0.0),
                    sample.get("pose_dyaw", 0.0),
                    sample.get("mode_prob", 0.0),
                    sample.get("mode_spread", 0.0),
                    sample.get("mem_hard_brakes", 0.0),
                    sample.get("mem_min_accel", 0.0),
                    float(sample.get("exposure", 0)),
                    float(bool(sample.get("has_memory", False))),
                ],
                dtype=np.float32,
            ),
            np.asarray(sample.get("command", np.zeros(4)), dtype=np.float32),
        ]
    )


class MemoryPolicy:
    """Learned fusion of place memory with the current-motion prediction."""

    def __init__(self, alpha: float = 10.0, min_exposure: int = 2) -> None:
        self.alpha = float(alpha)
        self.min_exposure = int(min_exposure)
        self._model = None
        self._scaler = None

    def features(self, samples: Sequence[dict]) -> np.ndarray:
        return np.stack([_vector(s) for s in samples]).astype(np.float32)

    def fit(self, samples: Sequence[dict]) -> "MemoryPolicy":
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        X = self.features(samples)
        target = np.stack([np.asarray(s["target"], dtype=np.float32) for s in samples])
        cv = np.stack([np.asarray(s["cv"], dtype=np.float32) for s in samples])
        self._scaler = StandardScaler().fit(X)
        self._model = Ridge(alpha=self.alpha).fit(self._scaler.transform(X), target - cv)
        return self

    def predict(self, samples: Sequence[dict]) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("call fit() before predict()")
        X = self._scaler.transform(self.features(samples))
        residual = self._model.predict(X)
        pred = np.stack([np.asarray(s["cv"], dtype=np.float32) for s in samples]) + residual
        for i, s in enumerate(samples):
            if int(s.get("exposure", 10**9)) < self.min_exposure:
                pred[i] = np.asarray(s["cv"], dtype=np.float32)
        return pred

    def predict_trajectories(self, samples: Sequence[dict]) -> List[np.ndarray]:
        return [p.reshape(-1, 2) for p in self.predict(samples)]
