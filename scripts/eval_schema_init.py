"""Compare memory-initialised video rollouts against the frozen base model.

Conditions share the record, the seed and therefore the noise sample:

* ``base@K``     -- plain sampling from Gaussian noise, K steps (the reference);
* ``fixed{s}@K`` -- raw memory clip at a fixed noise level ``s`` (no learned part);
* ``gate@K``     -- ``x = lambda (m + delta) + (1 - lambda) eps`` with the learned
  strength ``lambda`` and correction ``delta``;
* ``guide@K``    -- the same ``lambda`` re-applied after every Euler step instead
  of only at the start state (``dcrm.rollout.video.memory_guidance``).

``gate`` vs ``fixed`` isolates what the gate learns; ``guide`` vs ``gate`` the
delivery mechanism (start state versus step-wise); both against ``base`` are the
claim under test.  Metrics are latent fidelity plus decoded-frame PSNR / SSIM and
a flow-warp consistency proxy.  A split-conformal block reports how often the
memory rollout stays within ``epsilon`` of the base error with confidence
``1 - delta``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dcrm.eval.video_metrics import (
    cosine,
    psnr,
    rel_l2,
    ssim,
    temporal_difference,
    warp_error,
)
from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rfwm.familiarity.conformal import empirical_coverage, split_conformal_threshold
from dcrm.rfwm.injection.appearance import appearance_reference
from dcrm.rfwm.injection.gate import SchemaGate, memory_initial_state
from dcrm.rollout.video import denoise_video, memory_guidance


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    with np.load(path) as data:
        latent = torch.from_numpy(np.asarray(data["latents"], dtype=np.float32))
    return latent.unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def build_conditions(steps: list[int], fixed_sigmas: list[float]) -> list[dict]:
    conditions = []
    for step in steps:
        conditions.append({"name": f"base@{step}", "kind": "base", "steps": step})
        conditions.append({"name": f"gate@{step}", "kind": "gate", "steps": step})
        conditions.append({"name": f"guide@{step}", "kind": "guide", "steps": step})
        for sigma in fixed_sigmas:
            conditions.append(
                {
                    "name": f"fixed{sigma}@{step}",
                    "kind": "fixed",
                    "steps": step,
                    "sigma": sigma,
                }
            )
    return conditions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="")
    parser.add_argument("--checkpoint", default="", help="trained gate.pt")
    parser.add_argument("--out", default="")
    parser.add_argument("--simwam-checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", default="2,4")
    parser.add_argument("--fixed-sigmas", default="0.3,0.5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decoded-metrics", type=int, default=1)
    parser.add_argument(
        "--proprio",
        type=int,
        default=1,
        help="append the 8-D ego state to the video context, as the base model was trained",
    )
    parser.add_argument(
        "--anchor",
        type=int,
        default=1,
        help="re-anchor the memory clip on the current first frame before injection",
    )
    parser.add_argument(
        "--memory-appearance",
        default="",
        help="appearance normalisation of the memory clip: lowpass[K], norm, or both with '+'",
    )
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    if not args.pairs or not args.checkpoint or not args.out:
        raise SystemExit(
            "--pairs, --checkpoint and --out are required (directly or through --config)"
        )

    steps = [int(value) for value in args.steps.split(",") if value]
    fixed_sigmas = [float(value) for value in args.fixed_sigmas.split(",") if value]
    conditions = build_conditions(steps, fixed_sigmas)

    records = json.load(open(args.pairs, "r", encoding="utf-8"))["records"][:: args.stride]
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise ValueError("no pairs to evaluate")
    os.makedirs(args.out, exist_ok=True)
    log(f"records={len(records)} conditions={[c['name'] for c in conditions]}")

    cfg = SimWAMHostConfig(
        checkpoint=args.simwam_checkpoint,
        load_text_encoder=True,
        prompt=DEFAULT_PROMPT,
    )
    host = SimWAMHost(cfg).load()
    model = host._model
    device = torch.device(cfg.device)
    context = host._context[None]
    context_mask = host._context_mask[None]

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    gate = SchemaGate(n_features=len(payload["feature_names"]))
    gate.load_state_dict(payload["state_dict"])
    gate = gate.to(device).eval()
    log(f"gate loaded: {args.checkpoint}")

    rows_path = os.path.join(args.out, "rows.jsonl")
    handle = open(rows_path, "w", encoding="utf-8")
    rows = []
    for number, record in enumerate(records):
        memory = load_latent(record["memory"]["path"], device)
        real = load_latent(record["target"]["path"], device)
        if memory.shape != real.shape:
            log(f"skip {record['target']['token']}: shape mismatch")
            continue
        first_frame = real[:, :, 0:1]
        memory_inj = memory
        if args.anchor:
            # Keep the memory's temporal deformation but move its absolute level onto
            # the current observation, so frames >= 1 continue frame 0 instead of
            # jumping to another visit's appearance and pose.
            memory_inj = memory + (first_frame - memory[:, :, 0:1])
        if args.memory_appearance:
            memory_inj = appearance_reference(
                memory_inj, first_frame, args.memory_appearance
            )
        features = torch.tensor(
            [record["features"]], dtype=torch.float32, device=device
        )
        context_r, mask_r = context, context_mask
        if args.proprio:
            if "proprio" not in record:
                raise ValueError(
                    "pairs file has no `proprio`; rebuild it with scripts/build_schema_pairs.py"
                )
            proprio = torch.tensor(
                [record["proprio"]], dtype=torch.float32, device=device
            )
            context_r, mask_r = model._append_proprio_to_context(
                context, context_mask, proprio
            )
        noise = torch.randn(
            real.shape,
            generator=torch.Generator(device=device).manual_seed(args.seed + number),
            device=device,
            dtype=torch.float32,
        ).to(real.dtype)
        with torch.no_grad():
            gate_out = gate(features, latent_shape=memory.shape[1:])
        strength = float(gate_out["strength"])
        real_frames = None
        if args.decoded_metrics:
            real_frames = [np.asarray(frame) for frame in model._decode_latents(real)]

        row = {
            "token": record["target"]["token"],
            "place": record["place"],
            "exposure": record["exposure"],
            "strength": strength,
            "log_var_mem": float(gate_out["log_var_mem"]),
            "log_var_base": float(gate_out["log_var_base"]),
            "memory_error": float(
                torch.mean((memory_inj[:, :, 1:].float() - real[:, :, 1:].float()) ** 2)
            ),
        }
        for condition in conditions:
            name = condition["name"]
            start = time.time()
            with torch.no_grad():
                after_step = None
                if condition["kind"] == "base":
                    state, sigma = noise.clone(), 1.0
                elif condition["kind"] == "fixed":
                    sigma = float(condition["sigma"])
                    state = (1.0 - sigma) * memory_inj + sigma * noise
                    state = state.clone()
                    state[:, :, 0:1] = first_frame
                elif condition["kind"] == "guide":
                    state, sigma = noise.clone(), 1.0
                    after_step = memory_guidance(memory_inj, noise, strength)
                else:
                    state = memory_initial_state(
                        memory_inj, gate_out["delta"], gate_out["strength"], first_frame, noise
                    )
                    sigma = 1.0 - strength
                latents = denoise_video(
                    model,
                    state,
                    sigma,
                    condition["steps"],
                    context_r,
                    mask_r,
                    first_frame,
                    after_step=after_step,
                )
            latency = time.time() - start
            metrics = {
                "rel_l2": rel_l2(latents, real),
                "cosine": cosine(latents, real),
                "latency_s": round(latency, 3),
            }
            if args.decoded_metrics:
                frames = [np.asarray(frame) for frame in model._decode_latents(latents)]
                metrics["psnr"] = psnr(frames[-1], real_frames[-1])
                metrics["ssim"] = ssim(frames[-1], real_frames[-1])
                metrics["temporal_diff"] = temporal_difference(frames)
                metrics["warp_error"] = warp_error(frames)
            row[name] = metrics
            log(
                f"{number + 1}/{len(records)} {name} rel_l2={metrics['rel_l2']:.4f} "
                f"lambda={strength:.3f}"
            )
        rows.append(row)
        handle.write(json.dumps(row) + "\n")
        handle.flush()
    handle.close()

    keys = ("rel_l2", "cosine", "psnr", "ssim", "temporal_diff", "warp_error", "latency_s")
    summary = {"n": len(rows), "conditions": {}}
    for condition in conditions:
        name = condition["name"]
        block = {}
        for key in keys:
            values = [row[name][key] for row in rows if key in row[name]]
            if values:
                block[key] = round(float(np.mean(values)), 4)
        summary["conditions"][name] = block

    def paired(left: str, right: str) -> dict:
        delta = np.asarray(
            [row[left]["rel_l2"] - row[right]["rel_l2"] for row in rows], dtype=np.float64
        )
        return {
            "rel_l2_delta": round(float(delta.mean()), 5),
            "se": round(float(delta.std(ddof=1) / np.sqrt(len(delta))), 5),
            "wins": int((delta < 0).sum()),
            "losses": int((delta > 0).sum()),
        }

    summary["paired"] = {}
    for step in steps:
        summary["paired"][f"gate@{step}_vs_base@{step}"] = paired(
            f"gate@{step}", f"base@{step}"
        )
        summary["paired"][f"guide@{step}_vs_base@{step}"] = paired(
            f"guide@{step}", f"base@{step}"
        )
        summary["paired"][f"guide@{step}_vs_gate@{step}"] = paired(
            f"guide@{step}", f"gate@{step}"
        )
        for sigma in fixed_sigmas:
            summary["paired"][f"gate@{step}_vs_fixed{sigma}@{step}"] = paired(
                f"gate@{step}", f"fixed{sigma}@{step}"
            )
    strengths = np.asarray([row["strength"] for row in rows], dtype=np.float64)
    errors = np.asarray([row["memory_error"] for row in rows], dtype=np.float64)
    summary["gate"] = {
        "strength_mean": round(float(strengths.mean()), 4),
        "strength_min": round(float(strengths.min()), 4),
        "strength_max": round(float(strengths.max()), 4),
        "strength_error_correlation": round(
            float(np.corrcoef(strengths, errors)[0, 1])
            if strengths.std() > 0 and errors.std() > 0
            else 0.0,
            4,
        ),
    }
    half = len(rows) // 2
    summary["conformal"] = {}
    for step in steps:
        fast = [row[f"gate@{step}"]["rel_l2"] for row in rows[:half]]
        slow = [row[f"base@{step}"]["rel_l2"] for row in rows[:half]]
        deltas = [
            row[f"gate@{step}"]["rel_l2"] - row[f"base@{step}"]["rel_l2"] - 0.05
            for row in rows[half:]
        ]
        threshold = split_conformal_threshold(fast, slow, delta=0.1, epsilon=0.05)
        summary["conformal"][f"gate@{step}"] = {
            "epsilon": 0.05,
            "delta": 0.1,
            "threshold": round(float(threshold), 4),
            "coverage": round(empirical_coverage(deltas, threshold), 4),
        }

    if len(fixed_sigmas) >= 2:
        lambdas = np.asarray([1.0 - sigma for sigma in fixed_sigmas], dtype=np.float64)
        decision = {}
        for step in steps:
            gate_error = np.asarray([row[f"gate@{step}"]["rel_l2"] for row in rows])
            base_error = np.asarray([row[f"base@{step}"]["rel_l2"] for row in rows])
            grid = np.asarray(
                [
                    [row[f"fixed{sigma}@{step}"]["rel_l2"] for sigma in fixed_sigmas]
                    for row in rows
                ]
            )
            oracle = np.minimum(grid.min(axis=1), base_error)
            argmin = lambdas[grid.argmin(axis=1)]
            correlation = (
                float(np.corrcoef(strengths, argmin)[0, 1])
                if strengths.std() > 0 and argmin.std() > 0
                else 0.0
            )
            decision[f"gate@{step}"] = {
                "oracle_rel_l2": round(float(oracle.mean()), 4),
                "gate_rel_l2": round(float(gate_error.mean()), 4),
                "regret": round(float((gate_error - oracle).mean()), 4),
                "beats_base": int((gate_error < base_error).sum()),
                "strength_argmin_correlation": round(correlation, 4),
            }
        summary["decision"] = decision
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary["paired"], indent=1))


if __name__ == "__main__":
    main()
