"""Prepare a hard NAVSIM trainval subset for action-expert PDM LoRA training.

The official GRPO recipe trains on ``navtrain_pdm_score_below0p9.yaml`` tokens,
but the server metric cache only covers a tiny fraction of them.  This script
maps sampled hard tokens to their trainval logs, writes a compact SceneFilter
YAML with a diverse scene subset, and optionally warms the missing PDM metric
caches so the GRPO PDM reward can score every sampled rollout.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.paths import NAVSIM_DATA_ROOT, NAVSIM_METRIC_CACHE

HARD_FILTER_DEFAULT = os.path.join(
    REPO_ROOT,
    "third_party",
    "SimWAM",
    "navsim",
    "navsim",
    "planning",
    "script",
    "config",
    "common",
    "train_test_split",
    "scene_filter",
    "navtrain_pdm_score_below0p9.yaml",
)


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


def _scan_log_chunk(task):
    log_paths, wanted = task
    found = {}
    for log_path in log_paths:
        if not os.path.isfile(log_path):
            continue
        try:
            with open(log_path, "rb") as handle:
                frames = pickle.load(handle)
        except Exception:
            continue
        log_name = os.path.basename(log_path)[:-4]
        for frame in frames:
            token = str(frame.get("token", ""))
            if token and token in wanted:
                found[token] = log_name
    return found


def map_tokens_to_logs(
    data_root: str, tokens: set[str], workers: int = 8
) -> dict[str, str]:
    log_root = os.path.join(data_root, "navsim_logs", "trainval")
    log_names = sorted(
        name[:-4] for name in os.listdir(log_root) if name.endswith(".pkl")
    )
    log(f"scanning trainval logs={len(log_names)} tokens={len(tokens)}")
    worker_count = max(int(workers), 1)
    chunks = [log_names[i::worker_count] for i in range(worker_count)]
    tasks = [
        ([os.path.join(log_root, f"{name}.pkl") for name in chunk], set(tokens))
        for chunk in chunks
    ]
    mapping: dict[str, str] = {}
    started = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count) as pool:
        for position, result in enumerate(pool.map(_scan_log_chunk, tasks)):
            mapping.update(result)
            log(
                f"scanned workers={position + 1}/{len(tasks)} "
                f"matched={len(mapping)} elapsed={time.time() - started:.0f}s"
            )
    return mapping


def select_scenes(
    mapping: dict[str, str],
    num_scenes: int,
    max_per_log: int,
    seed: int,
    max_logs: int = 0,
) -> list[tuple[str, str]]:
    by_log: dict[str, list[str]] = {}
    for token, log_name in mapping.items():
        by_log.setdefault(log_name, []).append(token)
    rng = np.random.default_rng(int(seed))
    logs = sorted(by_log)
    rng.shuffle(logs)
    if int(max_logs) > 0:
        logs = logs[: int(max_logs)]
    for log_name in logs:
        tokens = sorted(by_log[log_name])
        rng.shuffle(tokens)
        by_log[log_name] = tokens
    selected: list[tuple[str, str]] = []
    cursor = {log_name: 0 for log_name in logs}
    while len(selected) < int(num_scenes):
        progressed = False
        for log_name in logs:
            if len(selected) >= int(num_scenes):
                break
            index = cursor[log_name]
            tokens = by_log[log_name]
            if index >= len(tokens) or index >= int(max_per_log):
                continue
            selected.append((log_name, tokens[index]))
            cursor[log_name] = index + 1
            progressed = True
        if not progressed:
            break
    return selected


def write_filter(
    path: str,
    selected: list[tuple[str, str]],
    template: dict,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    logs = sorted({log_name for log_name, _ in selected})
    tokens = [token for _, token in selected]
    payload = {
        "_target_": template.get("_target_", "navsim.common.dataclasses.SceneFilter"),
        "_convert_": template.get("_convert_", "all"),
        "num_history_frames": int(template.get("num_history_frames", 4)),
        "num_future_frames": int(template.get("num_future_frames", 10)),
        "frame_interval": int(template.get("frame_interval", 1)),
        "has_route": bool(template.get("has_route", True)),
        "max_scenes": None,
        "log_names": logs,
        "tokens": tokens,
    }
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(payload, handle, Dumper=_QuotedDumper, sort_keys=False)


def warm_metric_cache(
    selected: list[tuple[str, str]],
    metric_cache_root: str,
    workers: int,
    batch_size: int = 16,
) -> dict:
    from memwam.eval.pdm_pool import PdmPool

    missing = []
    for log_name, token in selected:
        direct = os.path.join(
            metric_cache_root, log_name, "unknown", token, "metric_cache.pkl"
        )
        if not os.path.isfile(direct):
            missing.append((log_name, token))
    missing.sort()
    log(f"metric cache missing={len(missing)}/{len(selected)}")
    if not missing:
        return {"missing_before": 0, "warmed": 0}
    zero_poses = np.zeros((8, 3), dtype=np.float32)
    started = time.time()
    warmed = 0
    with PdmPool("trainval", workers=int(workers)) as pool:
        for offset in range(0, len(missing), int(batch_size)):
            batch = missing[offset : offset + int(batch_size)]
            pool.score(
                [(log_name, token, None, zero_poses) for log_name, token in batch]
            )
            warmed += len(batch)
            elapsed = time.time() - started
            log(
                f"warmed={warmed}/{len(missing)} elapsed={elapsed:.0f}s "
                f"rate={warmed / max(elapsed, 1e-9):.2f}/s"
            )
    return {
        "missing_before": len(missing),
        "warmed": warmed,
        "seconds": round(time.time() - started, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--hard-filter", default=HARD_FILTER_DEFAULT)
    parser.add_argument("--out-dir", default="outputs/memwam/rl_data")
    parser.add_argument("--num-scenes", type=int, default=128)
    parser.add_argument("--max-per-log", type=int, default=4)
    parser.add_argument("--max-logs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--warm-cache", type=int, default=1)
    parser.add_argument("--metric-cache", default=NAVSIM_METRIC_CACHE)
    parser.add_argument("--token-map", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    token_map_path = args.token_map or os.path.join(args.out_dir, "token_log_map.json")
    with open(args.hard_filter, "r", encoding="utf-8") as handle:
        template = yaml.safe_load(handle)
    hard_tokens = {str(token) for token in (template.get("tokens") or [])}
    if not hard_tokens:
        raise ValueError(f"no tokens in hard filter: {args.hard_filter}")
    log(f"hard filter tokens={len(hard_tokens)}")
    mapping = {}
    if os.path.isfile(token_map_path):
        with open(token_map_path, "r", encoding="utf-8") as handle:
            cached = json.load(handle)
        mapping = {
            token: log_name
            for token, log_name in cached.items()
            if token in hard_tokens
        }
        log(f"loaded cached token map entries={len(mapping)}")
    if len(mapping) < len(hard_tokens):
        new_mapping = map_tokens_to_logs(
            args.data_root, hard_tokens, workers=int(args.workers)
        )
        mapping.update(new_mapping)
        with open(token_map_path, "w", encoding="utf-8") as handle:
            json.dump(mapping, handle)
    log(f"mapped tokens={len(mapping)}/{len(hard_tokens)}")
    selected = select_scenes(
        mapping,
        int(args.num_scenes),
        int(args.max_per_log),
        int(args.seed),
        max_logs=int(args.max_logs),
    )
    filter_path = os.path.join(args.out_dir, "hard_subset_filter.yaml")
    write_filter(filter_path, selected, template)
    log(
        f"selected scenes={len(selected)} "
        f"unique_logs={len({log_name for log_name, _ in selected})} "
        f"filter={filter_path}"
    )
    summary = {
        "num_scenes": len(selected),
        "unique_logs": len({log_name for log_name, _ in selected}),
        "filter": filter_path,
        "scenes": [{"log": log_name, "token": token} for log_name, token in selected],
        "config": vars(args),
    }
    if bool(args.warm_cache):
        summary["metric_cache"] = warm_metric_cache(
            selected,
            args.metric_cache,
            workers=int(args.workers),
        )
    save_json(
        os.path.join(args.out_dir, "prepare_summary.json"), summary, config=vars(args)
    )
    log("done")


if __name__ == "__main__":
    main()
