"""Full-split PDMS of the frozen base model.

This script exists to validate the evaluation pipeline, not the memory idea: it
runs the model exactly the way the deployed planner does (one action sample,
``--steps`` denoising steps, ego state in the context) over the scenes of a split
and scores every trajectory with the official PDM implementation.  The numbers
are then directly comparable to the published SimWAM table (`navtest`: PDMS 86.5
for the action expert alone, 91.9 for the full model).

Scenes are read from the clip index instead of re-scanning the raw logs (which
costs tens of minutes on the shared filesystem), and by default only scenes whose
metric cache already exists are scored, so no cache is built on the fly.  Rows
are appended to ``rows.jsonl``, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.eval.pdm_pool import PdmPool
from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig
from dcrm.paths import (
    NAVSIM_METRIC_CACHE,
    SIMWAM_CHECKPOINT,
    clip_index_path,
)
from dcrm.rollout.action_space import H, action_to_traj

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def cached_tokens(cache_root: str) -> set[str]:
    """Scene tokens that already have a metric cache entry."""
    return {
        os.path.basename(os.path.dirname(path))
        for path in glob.glob(os.path.join(cache_root, "**", "metric_cache.pkl"), recursive=True)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--version", choices=("v1", "v2"), default=None)
    parser.add_argument("--index", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--cached-only", type=int, default=1)
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    if not args.out:
        raise SystemExit("--out is required (directly or through --config)")
    os.makedirs(args.out, exist_ok=True)

    index_path = args.index or clip_index_path(args.split, args.version)
    index = json.load(open(index_path, "r", encoding="utf-8"))
    entries = []
    seen = set()
    for log_name, frames in index.items():
        for frame in frames:
            token = str(frame.get("scene_token") or frame["token"])
            if token in seen:
                continue
            seen.add(token)
            entries.append((log_name, token, frame))
    entries.sort(key=lambda item: (item[0], item[1]))
    if args.cached_only:
        cached = cached_tokens(NAVSIM_METRIC_CACHE)
        entries = [item for item in entries if item[1] in cached]
        log(f"metric cache holds {len(cached)} tokens")
    entries = entries[:: args.stride]
    if args.limit:
        entries = entries[: args.limit]
    log(f"scenes={len(entries)} (split={args.split} index={index_path})")

    rows_path = os.path.join(args.out, "rows.jsonl")
    done = set()
    if os.path.exists(rows_path):
        with open(rows_path, "r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(json.loads(line)["token"])
                except json.JSONDecodeError:
                    continue
        log(f"resume: {len(done)} scenes already scored")
    todo = [item for item in entries if item[1] not in done]

    cfg = SimWAMHostConfig(
        checkpoint=args.checkpoint,
        load_text_encoder=True,
        prompt=DEFAULT_PROMPT,
    )
    host = SimWAMHost(cfg).load()
    model = host._model
    context = host._context[None]
    context_mask = host._context_mask[None]
    log("model ready")

    handle = open(rows_path, "a", encoding="utf-8")
    pending, pending_rows = [], []
    scored_values = []
    started = time.time()
    attempted = 0
    with PdmPool(args.split, workers=args.workers) as pool:
        for number, (log_name, token, frame) in enumerate(todo):
            image_path = frame.get("path", "")
            if not image_path or not os.path.exists(image_path):
                continue
            attempted += 1
            try:
                image = host._preprocess(image_path)
                proprio = torch.from_numpy(
                    np.concatenate(
                        [
                            np.asarray(frame["ego"], dtype=np.float32),
                            np.asarray(frame["cmd"], dtype=np.float32),
                        ]
                    )
                ).to(device=host.cfg.device)
                with torch.no_grad():
                    action = model.infer_action(
                        prompt=None,
                        input_image=image,
                        action_horizon=H,
                        proprio=proprio,
                        context=context,
                        context_mask=context_mask,
                        num_inference_steps=args.steps,
                        seed=args.seed,
                        num_samples=1,
                    )["action"]
                action = np.asarray(action, dtype=np.float32).reshape(H, 3)
                waypoints = action_to_traj(action)
            except Exception as error:
                log(f"skip {token}: {type(error).__name__}: {error}")
                continue
            pending.append((log_name, token, waypoints))
            pending_rows.append({"token": token, "log": log_name})
            if len(pending) >= args.batch:
                for row, score in zip(pending_rows, pool.score(pending)):
                    row.update(score)
                    scored_values.append(score["pdms"])
                    handle.write(json.dumps(row) + "\n")
                handle.flush()
                pending, pending_rows = [], []
                log(
                    f"{number + 1}/{len(todo)} pdms_mean={np.nanmean(scored_values):.4f} "
                    f"elapsed={time.time() - started:.0f}s"
                )
        if pending:
            for row, score in zip(pending_rows, pool.score(pending)):
                row.update(score)
                scored_values.append(score["pdms"])
                handle.write(json.dumps(row) + "\n")
            handle.flush()
    handle.close()

    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
    valid = [row for row in rows if not np.isnan(row.get("pdms", float("nan")))]
    summary = {
        "split": args.split,
        "scenes_requested": len(entries),
        "scenes_attempted": attempted,
        "scenes_scored": len(valid),
        "scenes_failed": len(rows) - len(valid),
        "steps": args.steps,
        "seed": args.seed,
    }
    for key in KEYS:
        summary[key] = (
            round(float(np.mean([row[key] for row in valid])), 4) if valid else None
        )
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
