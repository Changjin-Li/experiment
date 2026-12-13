"""Official PDMS for the trajectories written by the official SimWAM evaluator.

``third_party/SimWAM/experiments/navsim/eval_navsim.py`` saves every prediction as
``pred_actions/<token>.npy`` ([8, 3] ego-frame x, y, heading in metres/radians, via
``dataset.denormalize_action``) and the per-sample ADE/FDE in
``per_sample_results.jsonl``. Its summary has no PDMS, so this script re-scores the
saved trajectories with the official NAVSIM v1 PDM scorer:

* scene filter ``navtest.yaml`` (num_history=4, num_future=10, interval=1, routes),
  intersected with the split's ``test_logs`` exactly like the dataset does;
* trajectory sampling 8 poses x 0.5 s, proposal sampling 40 poses x 0.1 s;
* the predicted heading is kept (not recomputed from x/y deltas) because heading is
  part of the model output that the official PDM simulator consumes.

Rows are appended to ``rows.jsonl`` so an interrupted scoring run resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.data import devkit
from dcrm.eval.pdm_pool import PdmPool
from dcrm.paths import SIMWAM_ROOT
from dcrm.experiments.provenance import save_json

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def navtest_log_names(split_config: str, split_logs_key: str, scene_filter: str) -> list[str]:
    """Official navtest log list (scene-filter logs intersected with the split)."""
    with open(scene_filter, "r", encoding="utf-8") as handle:
        filter_logs = list(yaml.safe_load(handle).get("log_names") or [])
    with open(split_config, "r", encoding="utf-8") as handle:
        split_logs = list(yaml.safe_load(handle).get(split_logs_key) or [])
    allowed = set(split_logs)
    return [name for name in filter_logs if name in allowed]


def token_to_log(log_dir: str, log_names: list[str], scene_filter_path: str) -> dict[str, str]:
    """Map every navtest scene token to its log using the official SceneLoader."""
    scene_filter = devkit.load_scene_filter("v1", scene_filter_path)
    scene_filter.log_names = log_names
    loader = devkit.make_scene_loader(
        "v1",
        devkit.SplitSpec(
            name="navtest",
            version=devkit.NavsimVersion.V1,
            data_split="test",
            log_dir=log_dir,
            sensor_dir=log_dir,
            synthetic_scene_dir=None,
            synthetic_sensor_dir=None,
            devkit_root=devkit.devkit_root("v1"),
        ),
        scene_filter,
        devkit.make_sensor_config("v1", load_cameras=False),
    )
    mapping = {}
    for token in loader.tokens:
        mapping[token] = loader.scene_frames_dicts[token][0]["log_name"]
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True, help="output_dir of eval_navsim.py")
    parser.add_argument("--out", default="", help="defaults to --eval-dir")
    parser.add_argument("--data-root", default="/opt/data/private/navsim_workspace/dataset")
    parser.add_argument("--split-name", default="navtest", help="scene-filter name")
    parser.add_argument("--split", default="test", help="on-disk split directory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1, help="score every Nth predicted scene")
    args = parser.parse_args()
    out = Path(args.out or args.eval_dir)
    out.mkdir(parents=True, exist_ok=True)

    pred_dir = Path(args.eval_dir) / "pred_actions"
    log(f"predictions in {pred_dir}")

    scene_cfg = os.path.join(
        SIMWAM_ROOT, "navsim", "navsim", "planning", "script", "config"
    )
    scene_filter = os.path.join(
        scene_cfg, "common", "train_test_split", "scene_filter", f"{args.split_name}.yaml"
    )
    split_config = os.path.join(scene_cfg, "training", "default_train_val_test_log_split.yaml")
    log_dir = os.path.join(args.data_root, "navsim_logs", args.split)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(args.data_root, "maps"))

    log_names = navtest_log_names(split_config, "test_logs", scene_filter)
    log(f"official {args.split_name} logs={len(log_names)}")
    started = time.time()
    token_log = token_to_log(log_dir, log_names, scene_filter)
    log(f"official {args.split_name} tokens={len(token_log)} ({time.time() - started:.0f}s)")

    tokens = [
        token
        for token in token_log
        if (pred_dir / f"{token}.npy").exists()
    ]
    if args.stride > 1:
        tokens = tokens[:: args.stride]
    if args.limit:
        tokens = tokens[: args.limit]
    log(f"scoring {len(tokens)} predicted scenes (stride={args.stride})")
    todo_rows = [{"token": token} for token in tokens]

    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in open(rows_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["token"])
            except json.JSONDecodeError:
                continue
        log(f"resume: {len(done)} scenes already scored")
    todo_rows = [row for row in todo_rows if row["token"] not in done]

    handle = open(rows_path, "a", encoding="utf-8")
    pending, pending_rows = [], []
    scored = []
    started = time.time()
    with PdmPool(args.split, workers=args.workers) as pool:
        for number, row in enumerate(todo_rows):
            token = row["token"]
            path = pred_dir / f"{token}.npy"
            if not path.exists():
                continue
            poses = np.load(path).astype(np.float32).reshape(-1, 3)
            pending.append((token_log[token], token, None, poses))
            pending_rows.append({"token": token, "log": token_log[token]})
            if len(pending) >= args.batch:
                for scored_row, score in zip(pending_rows, pool.score(pending)):
                    scored_row.update(score)
                    if not np.isnan(score["pdms"]):
                        scored.append(score["pdms"])
                    handle.write(json.dumps(scored_row) + "\n")
                handle.flush()
                pending, pending_rows = [], []
                log(
                    f"{number + 1}/{len(todo_rows)} pdms_mean={np.nanmean(scored):.4f} "
                    f"elapsed={time.time() - started:.0f}s"
                )
        if pending:
            for scored_row, score in zip(pending_rows, pool.score(pending)):
                scored_row.update(score)
                if not np.isnan(score["pdms"]):
                    scored.append(score["pdms"])
                handle.write(json.dumps(scored_row) + "\n")
            handle.flush()
    handle.close()

    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
    valid = [row for row in rows if not np.isnan(row.get("pdms", float("nan")))]
    summary = {
        "eval_dir": str(args.eval_dir),
        "split": args.split,
        "split_name": args.split_name,
        "official_tokens": len(token_log),
        "predictions": len(tokens),
        "scored": len(valid),
        "failed": len(rows) - len(valid),
    }
    for key in KEYS:
        summary[key] = round(float(np.mean([row[key] for row in valid])), 4) if valid else None
    official_paths = [Path(args.eval_dir) / "summary.json"] + sorted(
        Path(args.eval_dir).glob("chunk*/summary.json")
    )
    official = [json.loads(path.read_text(encoding="utf-8")) for path in official_paths if path.exists()]
    if official:
        weight = sum(int(item.get("num_samples", 0)) for item in official)

        def weighted(key: str) -> float | None:
            pairs = [
                (item[key], int(item.get("num_samples", 0)))
                for item in official
                if item.get(key) is not None
            ]
            if not pairs:
                return None
            total = sum(count for _, count in pairs)
            return round(sum(value * count for value, count in pairs) / total, 4)

        summary["eval_samples"] = weight
        summary["traj_ade"] = weighted("traj_ade_mean")
        summary["traj_fde"] = weighted("traj_fde_mean")
    save_json(str(out / "summary_pdm.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
