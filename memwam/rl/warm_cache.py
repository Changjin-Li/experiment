"""Robustly warm PDM metric caches for many hard NAVSIM trainval scenes.

The stock :class:`memwam.eval.pdm_pool.PdmPool` blocks forever when one scene's
metric-cache computation stalls on a damaged map record.  This module keeps a
persistent pool of single-scene worker processes, dispatches one task at a time
with a per-task timeout and replaces any hung worker.  It only computes the
metric cache (not the full PDMS rollout), writes train/validation SceneFilter
files from the cached hard scenes and records selection metadata.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.paths import NAVSIM_DATA_ROOT, NAVSIM_METRIC_CACHE, NAVSIM_V1_ROOT


class _QuotedDumper(yaml.SafeDumper):
    pass


_QuotedDumper.add_representer(
    str,
    lambda dumper, data: dumper.represent_scalar(
        "tag:yaml.org,2002:str", data, style="'"
    ),
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def cache_path(log_name: str, token: str) -> str:
    return os.path.join(
        NAVSIM_METRIC_CACHE, log_name, "unknown", token, "metric_cache.pkl"
    )


def _worker_loop(task_queue, result_queue, split: str, data_root: str) -> None:
    if NAVSIM_V1_ROOT not in sys.path:
        sys.path.insert(0, NAVSIM_V1_ROOT)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(data_root, "maps"))
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.metric_caching.metric_cache_processor import (
        MetricCacheProcessor,
    )
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    from pathlib import Path

    meta = Path(data_root) / "navsim_logs" / split
    maps = os.path.join(data_root, "maps")
    processor = MetricCacheProcessor(
        cache_path=NAVSIM_METRIC_CACHE, force_feature_computation=False
    )
    loader = None
    loader_log = None
    tokens = set()
    while True:
        try:
            task_id, log_name, token = task_queue.get()
        except Exception:
            break
        if task_id is None:
            break
        started = time.time()
        try:
            if loader is None or loader_log != log_name:
                scene_filter = SceneFilter(
                    num_history_frames=4,
                    num_future_frames=10,
                    frame_interval=1,
                    has_route=True,
                    log_names=[log_name],
                )
                loader = SceneLoader(
                    data_path=meta,
                    sensor_blobs_path=None,
                    scene_filter=scene_filter,
                    sensor_config=SensorConfig.build_no_sensors(),
                )
                loader_log = log_name
                tokens = set(loader.tokens)
            if token not in tokens:
                result_queue.put(
                    (task_id, log_name, token, "missing", 0.0, "not in scene filter")
                )
                continue
            scene = loader.get_scene_from_token(token)
            scenario = NavSimScenario(
                scene, map_root=maps, map_version="nuplan-maps-v1.0"
            )
            processor.compute_metric_cache(scenario)
            ok = os.path.isfile(cache_path(log_name, token))
            result_queue.put(
                (
                    task_id,
                    log_name,
                    token,
                    "ok" if ok else "no_cache",
                    time.time() - started,
                    "",
                )
            )
        except Exception as error:
            result_queue.put(
                (
                    task_id,
                    log_name,
                    token,
                    "error",
                    time.time() - started,
                    f"{type(error).__name__}: {error}",
                )
            )


def _spawn_worker(task_queue, result_queue, split, data_root):
    context = mp.get_context("spawn")
    process = context.Process(
        target=_worker_loop,
        args=(task_queue, result_queue, split, data_root),
        daemon=True,
    )
    process.start()
    return process


def warm_tokens(
    tasks: list[tuple[str, str]],
    *,
    workers: int = 8,
    timeout: float = 120.0,
    data_root: str = NAVSIM_DATA_ROOT,
) -> dict:
    pending_tasks = list(tasks)
    context = mp.get_context("spawn")
    task_queue = context.Queue()
    result_queue = context.Queue()
    worker_processes = {}
    next_worker_id = 0
    for _ in range(max(int(workers), 1)):
        worker_processes[next_worker_id] = _spawn_worker(
            task_queue, result_queue, "trainval", data_root
        )
        next_worker_id += 1
    in_flight: dict[int, tuple[int, str, str, float]] = {}
    task_counter = 0
    completed = 0
    ok = 0
    failed = []
    hung = []
    started = time.time()

    def dispatch():
        nonlocal task_counter
        while pending_tasks and len(in_flight) < len(worker_processes):
            log_name, token = pending_tasks.pop(0)
            task_id = task_counter
            task_counter += 1
            task_queue.put((task_id, log_name, token))
            in_flight[task_id] = (0, log_name, token, time.time())

    dispatch()
    while in_flight or pending_tasks:
        try:
            task_id, log_name, token, status, seconds, message = result_queue.get(
                timeout=1.0
            )
        except queue.Empty:
            now = time.time()
            hung_workers = []
            for task_id, (worker_slot, l_name, tok, stamp) in list(in_flight.items()):
                if now - stamp > float(timeout):
                    hung_workers.append((task_id, worker_slot, l_name, tok))
            for task_id, worker_slot in (
                (item[0], item[1]) for item in hung_workers
            ):
                # Kill whichever worker holds this slot's process; slots are
                # replaced wholesale below because task assignment is opaque.
                pass
            if hung_workers:
                for task_id, _, l_name, tok in hung_workers:
                    in_flight.pop(task_id, None)
                    hung.append((l_name, tok))
                    failed.append((l_name, tok, "timeout"))
                # terminate every worker and restart fresh ones to clear hangs
                for process in worker_processes.values():
                    process.terminate()
                for process in worker_processes.values():
                    process.join(timeout=5)
                worker_processes.clear()
                for _ in range(max(int(workers), 1)):
                    worker_processes[next_worker_id] = _spawn_worker(
                        task_queue, result_queue, "trainval", data_root
                    )
                    next_worker_id += 1
                in_flight.clear()
                log(
                    f"timeout skipped={len(hung)} completed={completed}/{len(tasks)}"
                )
                dispatch()
            continue
        in_flight.pop(task_id, None)
        completed += 1
        if status == "ok":
            ok += 1
        else:
            failed.append((log_name, token, f"{status}: {message}"))
        if completed % 50 == 0 or completed == len(tasks):
            elapsed = time.time() - started
            log(
                f"warm {completed}/{len(tasks)} ok={ok} failed={len(failed)} "
                f"elapsed={elapsed:.0f}s rate={completed / max(elapsed, 1e-9):.2f}/s"
            )
        dispatch()
    for process in worker_processes.values():
        try:
            task_queue.put((None, "", ""))
        except Exception:
            pass
        process.join(timeout=2)
        if process.is_alive():
            process.terminate()
    return {
        "tasks": len(tasks),
        "ok": ok,
        "failed": len(failed),
        "failures": failed[:50],
        "hung": hung[:50],
        "seconds": round(time.time() - started, 1),
    }


def write_filter(path: str, tokens_by_log: dict[str, list[str]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    logs = sorted(tokens_by_log)
    tokens = []
    for log_name in logs:
        tokens.extend(sorted(tokens_by_log[log_name]))
    payload = {
        "_target_": "navsim.common.dataclasses.SceneFilter",
        "_convert_": "all",
        "num_history_frames": 4,
        "num_future_frames": 10,
        "frame_interval": 1,
        "has_route": True,
        "max_scenes": None,
        "log_names": logs,
        "tokens": tokens,
    }
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(payload, handle, Dumper=_QuotedDumper, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--token-map", default="outputs/dcrm_test/rl_data/token_log_map.json"
    )
    parser.add_argument("--out-dir", default="outputs/dcrm_test/rl_data_expanded")
    parser.add_argument("--num-train", type=int, default=2200)
    parser.add_argument("--num-warm", type=int, default=1800)
    parser.add_argument("--max-per-log", type=int, default=35)
    parser.add_argument("--max-logs", type=int, default=60)
    parser.add_argument("--val-logs", type=int, default=15)
    parser.add_argument("--val-per-log", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.token_map, "r", encoding="utf-8") as handle:
        token_log = json.load(handle)
    cached_by_log: dict[str, list[str]] = {}
    uncached_by_log: dict[str, list[str]] = {}
    for token, log_name in token_log.items():
        if os.path.isfile(cache_path(log_name, token)):
            cached_by_log.setdefault(log_name, []).append(token)
        else:
            uncached_by_log.setdefault(log_name, []).append(token)
    log(
        f"hard tokens={len(token_log)} cached={sum(len(v) for v in cached_by_log.values())} "
        f"cached_logs={len(cached_by_log)}"
    )
    rng = np.random.default_rng(int(args.seed))
    # Held-out validation tokens from cached hard scenes of logs with enough visits.
    val_candidates = [
        log_name
        for log_name, tokens in cached_by_log.items()
        if len(tokens) >= 2
    ]
    rng.shuffle(val_candidates)
    val_logs = set(val_candidates[: int(args.val_logs)])
    val_by_log: dict[str, list[str]] = {}
    for log_name in sorted(val_logs):
        tokens = sorted(cached_by_log[log_name])
        rng.shuffle(tokens)
        val_by_log[log_name] = tokens[: int(args.val_per_log)]
    val_tokens = {t for tokens in val_by_log.values() for t in tokens}
    log(f"validation tokens={len(val_tokens)} logs={len(val_by_log)}")

    train_cached_by_log: dict[str, list[str]] = {}
    for log_name, tokens in cached_by_log.items():
        kept = [t for t in tokens if t not in val_tokens]
        if kept:
            train_cached_by_log[log_name] = kept
    train_cached = {t for tokens in train_cached_by_log.values() for t in tokens}
    log(f"existing train cached tokens={len(train_cached)}")
    # Select additional uncached tokens across non-validation logs, favouring
    # logs with multiple uncached hard scenes.
    warm_logs = [
        log_name
        for log_name, tokens in uncached_by_log.items()
        if log_name not in val_logs and len(tokens) >= 2
    ]
    warm_logs.sort(key=lambda name: (-len(uncached_by_log[name]), name))
    if int(args.max_logs) > 0:
        warm_logs = warm_logs[: int(args.max_logs)]
    for log_name in warm_logs:
        tokens = sorted(uncached_by_log[log_name])
        rng.shuffle(tokens)
        uncached_by_log[log_name] = tokens
    warm_quota = {name: 0 for name in warm_logs}
    warm_selected: list[tuple[str, str]] = []
    cursor = {name: 0 for name in warm_logs}
    while len(warm_selected) < int(args.num_warm):
        progressed = False
        for log_name in warm_logs:
            if len(warm_selected) >= int(args.num_warm):
                break
            tokens = uncached_by_log[log_name]
            index = cursor[log_name]
            if index >= len(tokens) or warm_quota[log_name] >= int(args.max_per_log):
                continue
            warm_selected.append((log_name, tokens[index]))
            warm_quota[log_name] += 1
            cursor[log_name] = index + 1
            progressed = True
        if not progressed:
            break
    warm_selected.sort()
    log(
        f"warming target={len(warm_selected)} across "
        f"{len({log for log, _ in warm_selected})} logs"
    )
    warm_report = warm_tokens(
        warm_selected,
        workers=int(args.workers),
        timeout=float(args.timeout),
        data_root=NAVSIM_DATA_ROOT,
    )
    log(f"warm report ok={warm_report['ok']} failed={warm_report['failed']}")
    # Build final train filter from cached tokens in train logs, capped.
    train_by_log: dict[str, list[str]] = {}
    cached_after = 0
    all_train_by_log: dict[str, list[str]] = {}
    for token, log_name in token_log.items():
        if log_name in val_logs or token in val_tokens:
            continue
        if os.path.isfile(cache_path(log_name, token)):
            all_train_by_log.setdefault(log_name, []).append(token)
            cached_after += 1
    # keep a compact, diverse subset: up to max_per_log per log then shuffle cap
    for log_name in sorted(all_train_by_log):
        tokens = sorted(all_train_by_log[log_name])
        rng.shuffle(tokens)
        train_by_log[log_name] = tokens[: max(int(args.max_per_log), 1)]
    all_train_tokens = [
        (log_name, token)
        for log_name, tokens in train_by_log.items()
        for token in tokens
    ]
    if len(all_train_tokens) > int(args.num_train):
        rng.shuffle(all_train_tokens)
        all_train_tokens = all_train_tokens[: int(args.num_train)]
    train_by_log = {}
    for log_name, token in all_train_tokens:
        train_by_log.setdefault(log_name, []).append(token)
    log(
        f"final train tokens={len(all_train_tokens)} logs={len(train_by_log)} "
        f"cached_hard_total={cached_after}"
    )
    train_filter = os.path.join(args.out_dir, "train_filter.yaml")
    val_filter = os.path.join(args.out_dir, "val_filter.yaml")
    write_filter(train_filter, train_by_log)
    write_filter(val_filter, val_by_log)
    summary = {
        "warm": warm_report,
        "train_tokens": len(all_train_tokens),
        "train_logs": len(train_by_log),
        "val_tokens": len(val_tokens),
        "val_logs": len(val_by_log),
        "train_filter": train_filter,
        "val_filter": val_filter,
        "val_scenes": [
            {"log": log_name, "token": token}
            for log_name in sorted(val_by_log)
            for token in val_by_log[log_name]
        ],
        "config": vars(args),
    }
    save_json(os.path.join(args.out_dir, "expand_summary.json"), summary, config=vars(args))
    log("done")


if __name__ == "__main__":
    main()
