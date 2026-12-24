"""Per-token batched PDM scoring for candidate trajectory labelling.

The generic ``PdmPool`` reloads and decompresses the metric cache for every
trajectory option. Training data for the counterfactual PDM verifier needs the
same token scored for several candidate trajectories, so this module scores a
whole option group per token with a single metric cache load.
"""

from __future__ import annotations

import lzma
import multiprocessing as mp
import os
import pickle
import sys
from typing import Dict, List, Sequence

import numpy as np

from memwam.paths import NAVSIM_DATA_ROOT, NAVSIM_METRIC_CACHE, NAVSIM_V1_ROOT

METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")
DEFAULT_POSES = 8
DEFAULT_INTERVAL = 0.5
DEFAULT_PROPOSAL_POSES = 40
DEFAULT_PROPOSAL_INTERVAL = 0.1


def _empty_scores() -> Dict[str, float]:
    return {key: float("nan") for key in METRIC_KEYS}


def _build_scorer():
    if NAVSIM_V1_ROOT not in sys.path:
        sys.path.insert(0, NAVSIM_V1_ROOT)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(NAVSIM_DATA_ROOT, "maps"))

    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        PDMScorer,
    )
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )

    sampling = TrajectorySampling(
        num_poses=DEFAULT_POSES, interval_length=DEFAULT_INTERVAL
    )
    proposal = TrajectorySampling(
        num_poses=DEFAULT_PROPOSAL_POSES, interval_length=DEFAULT_PROPOSAL_INTERVAL
    )
    simulator = PDMSimulator(proposal)
    scorer = PDMScorer(proposal)

    class TokenBatchScorer:
        def score_group(
            self,
            log_name: str,
            token: str,
            poses_list: Sequence[np.ndarray],
        ) -> List[Dict[str, float]]:
            cache_path = os.path.join(
                NAVSIM_METRIC_CACHE, log_name, "unknown", token, "metric_cache.pkl"
            )
            try:
                with open(cache_path, "rb") as handle:
                    metric_cache = pickle.loads(lzma.decompress(handle.read()))
                results = []
                for poses in poses_list:
                    trajectory = Trajectory(
                        poses=np.asarray(poses, dtype=np.float32),
                        trajectory_sampling=sampling,
                    )
                    result = pdm_score(
                        metric_cache, trajectory, proposal, simulator, scorer
                    )
                    results.append(
                        {
                            "pdms": float(result.score),
                            "nc": float(result.no_at_fault_collisions),
                            "dac": float(result.drivable_area_compliance),
                            "ep": float(result.ego_progress),
                            "ttc": float(result.time_to_collision_within_bound),
                            "comfort": float(result.comfort),
                        }
                    )
                return results
            except Exception as error:
                print(
                    f"[batch-pdm] {token} unscored: {type(error).__name__}: {error}",
                    flush=True,
                )
                return [_empty_scores() for _ in poses_list]

    return TokenBatchScorer()


_WORKER_SCORER = None


def _init_worker() -> None:
    global _WORKER_SCORER
    _WORKER_SCORER = _build_scorer()


def _score_group(item) -> List[Dict[str, float]]:
    log_name, token, poses_list = item
    return _WORKER_SCORER.score_group(log_name, token, poses_list)


class TokenBatchPdmPool:
    """Process pool scoring ``(log_name, token, poses_list)`` groups.

    Each group loads the token metric cache once and scores every trajectory
    in ``poses_list`` with the same cache, simulator and scorer.
    """

    def __init__(self, workers: int = 8) -> None:
        self.workers = max(1, int(workers))
        self._pool = mp.get_context("spawn").Pool(
            self.workers, initializer=_init_worker
        )

    def score_groups(self, groups: Sequence[tuple]) -> List[List[Dict[str, float]]]:
        groups = list(groups)
        if not groups:
            return []
        chunksize = max(1, len(groups) // (self.workers * 4))
        return self._pool.map(_score_group, groups, chunksize=chunksize)

    def close(self) -> None:
        self._pool.close()
        self._pool.join()

    def __enter__(self) -> "TokenBatchPdmPool":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
