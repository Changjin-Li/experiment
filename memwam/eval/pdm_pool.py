"""PDM scoring for rollout experiments, optionally distributed over workers.

PDM scoring runs the nuPlan planner simulation on CPU and dominates the wall
clock of every gate experiment while the GPU idles between samples. ``PdmPool``
keeps a few worker processes with their own scene loaders so scoring overlaps
with GPU sampling; ``build_pdm_scorer`` is the single-process fallback used when
a caller needs to warm a metric cache before parallel scoring.
"""

from __future__ import annotations

import lzma
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from memwam.paths import NAVSIM_DATA_ROOT, NAVSIM_METRIC_CACHE, NAVSIM_V1_ROOT

DEFAULT_POSES = 8
DEFAULT_INTERVAL = 0.5
# The model emits 8 poses at 0.5 s, but the official PDM evaluation simulates and
# scores at 40 poses at 0.1 s and passes that sampling as ``future_sampling``
# (see navsim_v2 run_pdm_score: ``future_sampling=simulator.proposal_sampling``).
# Using the 8/0.5 grid for the simulator truncates the closed-loop rollout and
# makes every PDMS number incomparable with the published results.
DEFAULT_PROPOSAL_POSES = 40
DEFAULT_PROPOSAL_INTERVAL = 0.1


def waypoints_to_poses(waypoints: np.ndarray) -> np.ndarray:
    """Metric waypoints [T, 2] -> poses [T, 3] with heading from the deltas."""
    w = np.asarray(waypoints, dtype=np.float64)
    prev = np.vstack([np.zeros((1, 2)), w[:-1]])
    delta = w - prev
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    return np.concatenate([w, heading[:, None]], axis=1).astype(np.float32)


def build_pdm_scorer(
    split: str,
    num_poses: int = DEFAULT_POSES,
    interval_length: float = DEFAULT_INTERVAL,
    proposal_poses: int = DEFAULT_PROPOSAL_POSES,
    proposal_interval: float = DEFAULT_PROPOSAL_INTERVAL,
):
    """Return an object with ``score(log_name, token, waypoints) -> float``."""
    if NAVSIM_V1_ROOT not in sys.path:
        sys.path.insert(0, NAVSIM_V1_ROOT)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(NAVSIM_DATA_ROOT, "maps"))

    from navsim.common.dataclasses import SceneFilter, SensorConfig, Trajectory
    from navsim.common.dataloader import SceneLoader
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.metric_caching.metric_cache_processor import (
        MetricCacheProcessor,
    )
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        PDMScorer,
    )
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )

    meta = os.path.join(NAVSIM_DATA_ROOT, "navsim_logs", split)
    maps = os.path.join(NAVSIM_DATA_ROOT, "maps")
    sampling = TrajectorySampling(num_poses=num_poses, interval_length=interval_length)
    proposal = TrajectorySampling(
        num_poses=proposal_poses, interval_length=proposal_interval
    )
    simulator = PDMSimulator(proposal)
    scorer = PDMScorer(proposal)
    processor = MetricCacheProcessor(
        cache_path=NAVSIM_METRIC_CACHE, force_feature_computation=False
    )

    class Scorer:
        def __init__(self):
            self._loader = None
            self._tokens = set()
            self._cache_index: dict[str, Path] | None = None

        def _metric_cache_path(
            self, token: str, log_name: str | None = None
        ) -> Path | None:
            """Return ``<cache>/<log>/unknown/<token>/metric_cache.pkl`` if present."""
            if log_name:
                direct = (
                    Path(NAVSIM_METRIC_CACHE)
                    / log_name
                    / "unknown"
                    / token
                    / "metric_cache.pkl"
                )
                if direct.is_file():
                    return direct
            if self._cache_index is None:
                self._cache_index = {
                    path.parent.name: path
                    for path in Path(NAVSIM_METRIC_CACHE).rglob("metric_cache.pkl")
                }
            return self._cache_index.get(token)

        def _ensure(self, log_name: str, token: str):
            if self._loader is None or log_name not in self._loader_logs:
                scene_filter = SceneFilter(
                    num_history_frames=4,
                    num_future_frames=10,
                    frame_interval=1,
                    has_route=True,
                    log_names=[log_name],
                )
                self._loader = SceneLoader(
                    data_path=Path(meta),
                    sensor_blobs_path=None,
                    scene_filter=scene_filter,
                    sensor_config=SensorConfig.build_no_sensors(),
                )
                self._loader_logs = {log_name}
                self._tokens = set(self._loader.tokens)

        def score(self, log_name: str, token: str, waypoints: np.ndarray) -> float:
            return self.score_details(log_name, token, waypoints)["pdms"]

        def _load_metric_cache(self, log_name: str, token: str):
            cache_path = self._metric_cache_path(token, log_name)
            if cache_path is None:
                self._ensure(log_name, token)
                if token not in self._tokens:
                    raise KeyError(token)
                scene = self._loader.get_scene_from_token(token)
                scenario = NavSimScenario(
                    scene, map_root=maps, map_version="nuplan-maps-v1.0"
                )
                processor.compute_metric_cache(scenario)
                direct = (
                    Path(NAVSIM_METRIC_CACHE)
                    / log_name
                    / "unknown"
                    / token
                    / "metric_cache.pkl"
                )
                if direct.is_file():
                    cache_path = direct
                else:
                    cache_path = next(
                        Path(NAVSIM_METRIC_CACHE).rglob(f"{token}/metric_cache.pkl"),
                        None,
                    )
                if cache_path is None:
                    raise RuntimeError(f"metric cache missing for {token}")
                if self._cache_index is not None:
                    self._cache_index[token] = cache_path
            with open(cache_path, "rb") as handle:
                return pickle.loads(lzma.decompress(handle.read()))

        @staticmethod
        def _score_metric_cache(metric_cache, poses, sampling, proposal, simulator, scorer):
            result = pdm_score(
                metric_cache,
                Trajectory(poses=poses, trajectory_sampling=sampling),
                proposal,
                simulator,
                scorer,
            )
            return {
                "pdms": float(result.score),
                "nc": float(result.no_at_fault_collisions),
                "dac": float(result.drivable_area_compliance),
                "ep": float(result.ego_progress),
                "ttc": float(result.time_to_collision_within_bound),
                "comfort": float(result.comfort),
                "ddc": float(result.driving_direction_compliance),
            }

        def score_details(
            self,
            log_name: str,
            token: str,
            waypoints: np.ndarray | None = None,
            poses: np.ndarray | None = None,
        ) -> dict:
            """Official PDM sub-scores for one trajectory.

            ``poses`` ([T, 3] x, y, heading) is used as-is when given; otherwise
            the heading is derived from the ``waypoints`` ([T, 2]) deltas.
            """
            metric_cache = self._load_metric_cache(log_name, token)
            poses = (
                waypoints_to_poses(np.asarray(waypoints, dtype=np.float32))
                if poses is None
                else np.asarray(poses, dtype=np.float32)
            )
            return self._score_metric_cache(
                metric_cache, poses, sampling, proposal, simulator, scorer
            )

        def score_details_many(
            self,
            log_name: str,
            token: str,
            poses_list: list[np.ndarray],
        ) -> list[dict]:
            """Score several trajectories for the same scene with one cache load."""
            if not poses_list:
                return []
            metric_cache = self._load_metric_cache(log_name, token)
            output = []
            for poses in poses_list:
                output.append(
                    self._score_metric_cache(
                        metric_cache,
                        np.asarray(poses, dtype=np.float32),
                        sampling,
                        proposal,
                        simulator,
                        scorer,
                    )
                )
            return output

    return Scorer()


_WORKER_SCORER = None


def _init_worker(
    split: str,
    num_poses: int,
    interval_length: float,
    proposal_poses: int,
    proposal_interval: float,
) -> None:
    global _WORKER_SCORER
    _WORKER_SCORER = build_pdm_scorer(
        split, num_poses, interval_length, proposal_poses, proposal_interval
    )


def _score_item(item) -> dict:
    log_name, token = item[0], item[1]
    waypoints = item[2] if len(item) > 2 else None
    poses = item[3] if len(item) > 3 else None
    try:
        return _WORKER_SCORER.score_details(
            log_name, token, waypoints=waypoints, poses=poses
        )
    except KeyError:
        print(f"[pdm] {token} not in the scene filter of {log_name}", flush=True)
        return _empty_scores()
    except Exception as error:
        # A single damaged scene file (e.g. a corrupt map gpkg) previously raised
        # through mp.Pool.map and aborted a whole evaluation, so it is reported
        # and scored as NaN instead.
        print(f"[pdm] {token} unscored: {type(error).__name__}: {error}", flush=True)
        return _empty_scores()


def _score_many_item(item) -> list[dict]:
    log_name, token = item[0], item[1]
    poses_list = item[2]
    try:
        return _WORKER_SCORER.score_details_many(log_name, token, poses_list)
    except KeyError:
        print(f"[pdm] {token} not in the scene filter of {log_name}", flush=True)
        return [_empty_scores() for _ in poses_list]
    except Exception as error:
        print(f"[pdm] {token} unscored: {type(error).__name__}: {error}", flush=True)
        return [_empty_scores() for _ in poses_list]


def _empty_scores() -> dict:
    return {
        "pdms": float("nan"),
        "nc": float("nan"),
        "dac": float("nan"),
        "ep": float("nan"),
        "ttc": float("nan"),
        "comfort": float("nan"),
        "ddc": float("nan"),
    }


class PdmPool:
    """Process pool of PDM scorers.

    Items are ``(log_name, token, waypoints)``; invalid PDM tokens come back as
    NaN so callers can drop them. Metric caches are warmed lazily, so avoid
    sending the same token to two workers at once (score it sequentially first).
    """

    def __init__(
        self,
        split: str,
        workers: int = 4,
        num_poses: int = DEFAULT_POSES,
        proposal_poses: int = DEFAULT_PROPOSAL_POSES,
        proposal_interval: float = DEFAULT_PROPOSAL_INTERVAL,
    ):
        self.workers = max(1, int(workers))
        self._pool = mp.get_context("spawn").Pool(
            self.workers,
            initializer=_init_worker,
            initargs=(
                split,
                num_poses,
                DEFAULT_INTERVAL,
                proposal_poses,
                proposal_interval,
            ),
        )
        # ``mp.Pool`` hides the process handles behind ``_pool``; the PIDs are
        # only used to report the resident memory of the scoring side.
        self.pids = [int(process.pid) for process in self._pool._pool]

    def score(self, items: Sequence[tuple]) -> list[dict]:
        items = list(items)
        if not items:
            return []
        chunksize = max(1, len(items) // (self.workers * 4))
        return self._pool.map(_score_item, items, chunksize=chunksize)

    def score_many(self, items: Sequence[tuple]) -> list[list[dict]]:
        """Score multiple trajectories per scene: ``(log, token, poses_list)``."""
        items = list(items)
        if not items:
            return []
        chunksize = max(1, len(items) // (self.workers * 4))
        return self._pool.map(_score_many_item, items, chunksize=chunksize)

    def close(self) -> None:
        self._pool.close()
        self._pool.join()

    def __enter__(self) -> "PdmPool":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
