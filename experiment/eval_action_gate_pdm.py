"""Official-route navtest inference with the memory-gated action prior.

Everything except the start state is the released planner: the same checkpoint,
the same 20-step flow integrator, seed 0, the same 384x672 front-camera frame and
the same 8-D ego state.  For a scene with a remembered visit the sampler starts
from ``x = lambda * a_mem + (1 - lambda) * eps`` with ``lambda`` from the trained
gate; scenes without a memory keep the base model.

Predictions are written as ``pred_actions/<token>.npy`` ([8, 3] ego-frame x, y,
heading), the format ``scripts/score_official_pdm.py`` consumes, so the gated and
the base numbers come from the same PDM scorer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig, load_cached_context
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rollout.action import denoise_action, denormalize_action, normalize_poses
from dcrm.rfwm.injection.gate import SchemaGate


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True, help="eval pairs from build_action_pairs.py")
    parser.add_argument("--checkpoint", required=True, help="trained action gate.pt")
    parser.add_argument("--out", required=True, help="output dir (pred_actions/ inside)")
    parser.add_argument("--simwam-checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--strength",
        default="gate",
        help="'gate' uses the learned lambda; a number overrides it for sweeps",
    )
    args = parser.parse_args()

    payload = json.load(open(args.pairs, "r", encoding="utf-8"))
    records = payload["records"][:: args.stride]
    if args.limit:
        records = records[: args.limit]
    pred_dir = Path(args.out) / "pred_actions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    # Named differently from the scorer's rows.jsonl, which lands in the same
    # directory once the predictions are scored.
    rows_path = Path(args.out) / "scene_rows.jsonl"

    done = set()
    if rows_path.exists():
        for line in open(rows_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["token"])
            except json.JSONDecodeError:
                continue
        log(f"resume: {len(done)} scenes already written")
    pending = [record for record in records if record["token"] not in done]
    log(f"records={len(records)} todo={len(pending)}")

    host = SimWAMHost(SimWAMHostConfig(checkpoint=args.simwam_checkpoint)).load()
    model = host._model
    device = torch.device(host.cfg.device)
    # Same fixed prompt embedding the official evaluator feeds the model, loaded from
    # the precomputed cache so the 11 GB T5 encoder never has to be resident.
    context_2d, mask_1d = load_cached_context(DEFAULT_PROMPT, device=str(device))
    context = context_2d[None]
    context_mask = mask_1d[None]

    gate = None
    if args.strength == "gate":
        gate_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        gate = SchemaGate(
            n_features=len(gate_payload["feature_names"]),
            hidden=int(gate_payload["config"].get("hidden", 128)),
            rank=0,
        )
        gate.LAMBDA_MAX = float(gate_payload.get("lambda_max", 0.5))
        gate.load_state_dict(gate_payload["state_dict"])
        gate = gate.to(device).eval()
        log(f"gate loaded: {args.checkpoint}")

    handle = open(rows_path, "a", encoding="utf-8")
    strengths = []
    started = time.time()
    for number, record in enumerate(pending):
        image = host._preprocess(record["image"])
        proprio = torch.tensor([record["proprio"]], dtype=torch.float32, device=device)
        features = torch.tensor([record["features"]], dtype=torch.float32, device=device)
        with torch.no_grad():
            strength = (
                float(gate(features)["strength"])
                if args.strength == "gate"
                else float(args.strength)
            )
        prior = torch.from_numpy(normalize_poses(record["prior"]))
        action = denoise_action(
            model,
            input_image=image,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            action_horizon=len(record["prior"]),
            steps=args.steps,
            # Same noise sample for every scene, exactly like the released evaluator
            # (`EVALUATION.seed=0`), so `--strength 0` reproduces the base predictions
            # and every gated scene differs from it only in the start state.
            seed=args.seed,
            init_action=prior,
            strength=strength,
        )
        poses = denormalize_action(np.asarray(action, dtype=np.float64))
        np.save(pred_dir / f"{record['token']}.npy", poses.astype(np.float32))
        row = {
            "token": record["token"],
            "log": record["log"],
            "place": record["place"],
            "strength": strength,
            "dpos": record["dpos"],
            "dyaw": record["dyaw"],
            "exposures": record["exposures"],
        }
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        strengths.append(strength)
        if (number + 1) % 100 == 0:
            log(
                f"{number + 1}/{len(pending)} lambda_mean={np.mean(strengths):.3f} "
                f"{time.time() - started:.0f}s"
            )
    handle.close()

    summary = {
        "records": len(records),
        "written": len(pending),
        "steps": args.steps,
        "seed": args.seed,
        "strength": args.strength,
        "strength_mean": round(float(np.mean(strengths)), 4) if strengths else None,
        "pred_actions": str(pred_dir),
    }
    save_json(str(Path(args.out) / "summary_eval.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
