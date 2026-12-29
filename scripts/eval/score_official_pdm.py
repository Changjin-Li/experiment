"""Official PDMS for the trajectories written by the official SimWAM evaluator.

``third_party/SimWAM/experiments/navsim/eval_navsim.py`` saves every prediction as
``pred_actions/<token>.npy`` ([8, 3] ego-frame x, y, heading in metres/radians, via
``dataset.denormalize_action``) and the per-sample ADE/FDE in
``per_sample_results.jsonl``. Its summary has no PDMS, so this script re-scores the
saved trajectories with the official NAVSIM PDM scorer:

* scene filter ``navtest.yaml`` (num_history=4, num_future=10, interval=1, routes),
  intersected with the split's ``test_logs`` exactly like the dataset does;
* trajectory sampling 8 poses x 0.5 s, proposal sampling 40 poses x 0.1 s;
* the predicted heading is kept (not recomputed from x/y deltas) because heading is
  part of the model output that the official PDM simulator consumes.

Rows are appended to ``rows.jsonl`` so an interrupted scoring run resumes.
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
import json
import time
from pathlib import Path

import numpy as np
import yaml

from memwam.data.navtest import navtest_log_names, token_to_log
from memwam.eval.pdm_pool import PdmPool
from memwam.paths import NAVSIM_DATA_ROOT, SIMWAM_ROOT
from memwam.experiments.provenance import save_json

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True, help="output_dir of eval_navsim.py")
    parser.add_argument("--out", default="", help="defaults to --eval-dir")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--split-name", default="navtest", help="scene-filter name")
    parser.add_argument("--split", default="test", help="on-disk split directory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1, help="score every Nth predicted scene")
    parser.add_argument("--active-tokens", default="", help="optional yaml token list to score")
    parser.add_argument("--fallback-rows", default="", help="rows.jsonl reused for unscored scenes")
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

    all_pred_tokens = [
        token
        for token in token_log
        if (pred_dir / f"{token}.npy").exists()
    ]
    tokens = all_pred_tokens
    if args.active_tokens:
        with open(args.active_tokens, "r", encoding="utf-8") as handle:
            active = set(yaml.safe_load(handle).get("tokens") or [])
        tokens = [token for token in tokens if token in active]
        log(f"active-token filter: {len(tokens)}/{len(all_pred_tokens)}")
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
    rows_by_token = {str(row.get("token")): row for row in rows}
    if args.fallback_rows and os.path.isfile(args.fallback_rows):
        all_pred_set = set(all_pred_tokens)
        with open(args.fallback_rows, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                token = str(row.get("token"))
                if token in all_pred_set and token not in rows_by_token:
                    rows_by_token[token] = row
        ordered = [rows_by_token[t] for t in all_pred_tokens if t in rows_by_token]
        with open(rows_path, "w", encoding="utf-8") as handle:
            for row in ordered:
                handle.write(json.dumps(row) + "\n")
        rows = ordered
    valid = [row for row in rows if not np.isnan(row.get("pdms", float("nan")))]
    summary = {
        "eval_dir": str(args.eval_dir),
        "split": args.split,
        "split_name": args.split_name,
        "official_tokens": len(token_log),
        "predictions": len(all_pred_tokens),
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
