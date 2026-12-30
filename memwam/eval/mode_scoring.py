"""Joint official PDM scoring of multiple prediction modes on navtest."""

from __future__ import annotations

import json
import os
import time

import numpy as np

from memwam.data.navtest import navtest_log_names, token_to_log
from memwam.eval.navtest_report import METRIC_KEYS, load_rows
from memwam.eval.pdm_pool import PdmPool
from memwam.paths import NAVSIM_DATA_ROOT, SIMWAM_ROOT


def score_mode_predictions(
    *,
    out_root: str,
    modes: list[str],
    active_tokens: list[str],
    baseline_rows_path: str,
    workers: int = 24,
    batch: int = 32,
    split: str = "test",
    split_name: str = "navtest",
    log=print,
) -> dict:
    """Score active predictions of every mode and merge baseline fallbacks."""
    scene_cfg = os.path.join(
        SIMWAM_ROOT, "navsim", "navsim", "planning", "script", "config"
    )
    scene_filter = os.path.join(
        scene_cfg,
        "common",
        "train_test_split",
        "scene_filter",
        f"{split_name}.yaml",
    )
    split_config = os.path.join(
        scene_cfg, "training", "default_train_val_test_log_split.yaml"
    )
    log_dir = os.path.join(NAVSIM_DATA_ROOT, "navsim_logs", split)
    os.environ.setdefault(
        "NUPLAN_MAPS_ROOT", os.path.join(NAVSIM_DATA_ROOT, "maps")
    )
    log_names = navtest_log_names(split_config, "test_logs", scene_filter)
    token_log = token_to_log(log_dir, log_names, scene_filter)
    pred_dirs = {
        mode: os.path.join(out_root, mode, "pred_actions")
        for mode in modes
    }
    active = [
        token
        for token in active_tokens
        if token in token_log
        and all(
            os.path.isfile(
                os.path.join(pred_dirs[mode], f"{token}.npy")
            )
            for mode in modes
        )
    ]
    log(
        f"joint scoring modes={modes} active={len(active)} "
        f"official_tokens={len(token_log)}"
    )
    rows_by_mode = {mode: {} for mode in modes}
    started = time.time()
    with PdmPool(split, workers=workers) as pool:
        for start in range(0, len(active), int(batch)):
            chunk = active[start : start + int(batch)]
            items = []
            valid_tokens = []
            for token in chunk:
                poses_list = [
                    np.load(
                        os.path.join(
                            pred_dirs[mode], f"{token}.npy"
                        )
                    )
                    .astype(np.float32)
                    .reshape(-1, 3)
                    for mode in modes
                ]
                items.append((token_log[token], token, poses_list))
                valid_tokens.append(token)
            if not items:
                continue
            scored = pool.score_many(items)
            for token, mode_scores in zip(valid_tokens, scored):
                for mode, score in zip(modes, mode_scores):
                    row = {"token": token, "log": token_log[token]}
                    row.update(score)
                    rows_by_mode[mode][token] = row
            done = min(start + int(batch), len(active))
            elapsed = time.time() - started
            log(
                f"joint scoring {done}/{len(active)} "
                f"elapsed={elapsed:.0f}s "
                f"rate={done / max(elapsed, 1e-9):.2f} scenes/s"
            )
    baseline_rows = load_rows(baseline_rows_path)
    summaries = {}
    for mode in modes:
        mode_dir = os.path.join(out_root, mode)
        os.makedirs(mode_dir, exist_ok=True)
        merged = dict(baseline_rows)
        merged.update(rows_by_mode[mode])
        ordered = [
            merged[token] for token in token_log if token in merged
        ]
        seen = {str(row.get("token")) for row in ordered}
        ordered.extend(
            row
            for token, row in merged.items()
            if token not in seen
        )
        rows_path = os.path.join(mode_dir, "rows.jsonl")
        with open(rows_path, "w", encoding="utf-8") as handle:
            for row in ordered:
                handle.write(json.dumps(row) + "\n")
        valid = [
            row
            for row in ordered
            if np.isfinite(float(row.get("pdms", float("nan"))))
        ]
        official = {
            "eval_dir": mode_dir,
            "split": split,
            "split_name": split_name,
            "official_tokens": len(token_log),
            "predictions": len(ordered),
            "scored": len(valid),
            "failed": len(ordered) - len(valid),
        }
        for key in METRIC_KEYS:
            official[key] = (
                round(
                    float(np.mean([float(row[key]) for row in valid])),
                    4,
                )
                if valid
                else None
            )
        with open(
            os.path.join(mode_dir, "summary_pdm.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(official, handle, indent=1)
        summaries[mode] = official
        log(
            f"mode={mode} scored_active={len(rows_by_mode[mode])} "
            f"full_pdms={official['pdms']}"
        )
    return summaries
