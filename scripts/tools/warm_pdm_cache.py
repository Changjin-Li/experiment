"""Pre-build the official NAVSIM metric cache for a split.

PDM scoring needs one ``metric_cache.pkl`` per scene, and building it dominates the
wall clock (~6-12 s/scene here, mostly map features on the shared filesystem).
Scenes are grouped by log so each worker loads a given map once, and logs are
distributed over workers; existing caches are skipped so the job resumes.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import multiprocessing as mp
import time
from pathlib import Path

from memwam.data.navtest import navtest_log_names, token_to_log
from memwam.paths import NAVSIM_DATA_ROOT, NAVSIM_METRIC_CACHE, NAVSIM_V1_ROOT

_PROCESSOR = None
_META = None
_MAPS = None

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

def _init_worker(meta: str, maps: str, cache: str) -> None:
    global _PROCESSOR, _META, _MAPS
    os.environ.setdefault("NUPLAN_MAPS_ROOT", maps)
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    from memwam.data import devkit

    devkit.load_devkit("v1")
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor

    _META = meta
    _MAPS = maps
    _PROCESSOR = MetricCacheProcessor(cache_path=cache, force_feature_computation=False)

def _warm_log(task: tuple) -> tuple:
    log_name, tokens, cache = task
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    loader = SceneLoader(
        data_path=Path(_META),
        sensor_blobs_path=None,
        scene_filter=SceneFilter(
            num_history_frames=4,
            num_future_frames=10,
            frame_interval=1,
            has_route=True,
            log_names=[log_name],
        ),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    built = skipped = failed = 0
    cache_root = Path(cache)
    for token in tokens:
        if any(cache_root.glob(f"*/{token}/metric_cache.pkl")):
            skipped += 1
            continue
        try:
            scene = loader.get_scene_from_token(token)
            scenario = NavSimScenario(scene, map_root=_MAPS, map_version="nuplan-maps-v1.0")
            _PROCESSOR.compute_metric_cache(scenario)
            built += 1
        except Exception as error:  # a single damaged scene must not kill the worker
            failed += 1
            print(f"[warm] {token} failed: {type(error).__name__}: {error}", flush=True)
    return log_name, built, skipped, failed

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-name", default="navtest")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--cache", default=NAVSIM_METRIC_CACHE)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="max logs (debug)")
    args = parser.parse_args()

    scene_cfg = os.path.join(
        NAVSIM_V1_ROOT, "navsim", "planning", "script", "config"
    )
    scene_filter = os.path.join(
        scene_cfg, "common", "train_test_split", "scene_filter", f"{args.split_name}.yaml"
    )
    split_config = os.path.join(scene_cfg, "training", "default_train_val_test_log_split.yaml")
    log_dir = os.path.join(args.data_root, "navsim_logs", args.split)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(args.data_root, "maps"))

    log_names = navtest_log_names(split_config, "test_logs", scene_filter)
    mapping = token_to_log(log_dir, log_names, scene_filter)
    per_log: dict[str, list[str]] = {}
    for token, log_name in mapping.items():
        per_log.setdefault(log_name, []).append(token)
    tasks = [(name, tokens, args.cache) for name, tokens in per_log.items()]
    if args.limit:
        tasks = tasks[: args.limit]
    total = sum(len(t[1]) for t in tasks)
    log(f"logs={len(tasks)} scenes={total} workers={args.workers} cache={args.cache}")

    started = time.time()
    done = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        args.workers,
        initializer=_init_worker,
        initargs=(os.path.join(args.data_root, "navsim_logs", args.split), os.path.join(args.data_root, "maps"), args.cache),
    ) as pool:
        for log_name, built, skipped, failed in pool.imap_unordered(_warm_log, tasks):
            done += 1
            log(
                f"{done}/{len(tasks)} logs | {log_name} built={built} skipped={skipped} "
                f"failed={failed} | elapsed={time.time() - started:.0f}s"
            )

if __name__ == "__main__":
    main()
