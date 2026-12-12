"""Does the remembered clip help the *decision*?

The world model's rollout can be conditioned on the earlier visit's clip (see
``dcrm.rollout.kv.denoise_video``). This script asks whether that conditioning
reaches the planner: the action is sampled inside the same joint rollout, so it
attends the memory-conditioned video.

Conditions (same record, same seed):

* ``action``: the deployed action-only path (``infer_action``), i.e. the model
  deciding without any remembered video;
* ``joint``: joint video+action rollout without memory;
* ``joint_mem``: joint rollout whose video attends the remembered clip;
* ``prior@<sigma>``: joint rollout whose *video starts from* the remembered
  clip noised to ``<sigma>`` instead of Gaussian noise -- the memory prior
  replaces the noise, the action keeps its own full-noise schedule;
* ``warm@<sigma>``: control for ``prior@<sigma>``: the video starts at the same
  noise level without any memory.

``joint`` vs ``joint_mem`` isolates the memory effect; ``prior`` vs ``warm`` at
the same sigma isolates "memory as the starting point" from "start at a lower
noise level"; ``action`` is the reference the memory path has to beat. PDMS is
computed with the official 40-pose proposal sampling.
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

from dcrm.eval.pdm_pool import build_pdm_scorer
from dcrm.host import SimWAMHost, SimWAMHostConfig
from dcrm.paths import clip_index_path
from dcrm.rfwm.memory.prior import load_gate, meta_features
from dcrm.rollout.action_space import H, action_to_traj
from dcrm.rollout.joint import denoise_joint_with_memory
from scripts.eval_video_init import FIXED_PROMPT, encode_and_cache

CLIP_FRAMES = 9


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_condition(name: str):
    """Map a condition label onto ``denoise_joint_with_memory`` arguments."""
    head, _, level = name.partition("@")
    if head == "joint":
        return {"context_latents": False, "start_sigma": None}
    if head == "joint_mem":
        return {"context_latents": True, "start_sigma": None}
    if head == "prior":
        return {"context_latents": False, "start_sigma": float(level), "use_prototype": True}
    if head == "prior_gate":
        return {"context_latents": False, "start_sigma": float(level), "use_gate": True}
    if head == "prior_gate_auto":
        return {"context_latents": False, "start_sigma": None, "use_gate": True, "auto_sigma": True}
    if head == "warm":
        return {"context_latents": False, "start_sigma": float(level)}
    raise ValueError(f"unknown condition {name}")


def base_action(model, image, proprio, context, context_mask, steps: int, seed: int) -> np.ndarray:
    with torch.no_grad():
        action = model.infer_action(
            prompt=None,
            input_image=image,
            action_horizon=H,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=steps,
            seed=seed,
            num_samples=1,
        )["action"]
    action = np.asarray(action, dtype=np.float32)
    return action[0] if action.ndim == 3 else action


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--memory-index", default=clip_index_path("trainval"))
    parser.add_argument("--latent-cache", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--conditions", default="joint,joint_mem")
    parser.add_argument("--mask-mode", default="action_attends_video")
    parser.add_argument("--gate-checkpoint", default="")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--stride", type=int, default=146)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    conditions = [part for part in args.conditions.split(",") if part]

    records = json.load(open(args.records, encoding="utf-8"))[:: args.stride][: args.limit]
    memory_index = json.load(open(args.memory_index, encoding="utf-8"))
    memory_positions = {
        (log_name, str(frame["token"])): k
        for log_name, frames in memory_index.items()
        for k, frame in enumerate(frames)
    }
    log(f"records={len(records)} conditions={conditions} mask_mode={args.mask_mode}")

    cfg = SimWAMHostConfig(
        n_samples=1,
        video_size=(384, 672),
        load_text_encoder=True,
        prompt=FIXED_PROMPT,
        mot_attention_mask_mode=args.mask_mode,
    )
    if args.checkpoint:
        cfg.checkpoint = args.checkpoint
    host = SimWAMHost(cfg).load()
    model = host._model
    scorer = build_pdm_scorer(args.split)
    gate = None
    if any(parse_condition(name).get("use_gate") for name in conditions if name != "action"):
        if not args.gate_checkpoint:
            raise ValueError("``prior_gate`` conditions need --gate-checkpoint")
        gate = load_gate(args.gate_checkpoint, device=host.cfg.device)
        log(f"gate loaded: {args.gate_checkpoint} ({gate.n_parameters} parameters)")
    log("model ready")

    rows_path = os.path.join(args.out, "rows.jsonl")
    handle = open(rows_path, "w", encoding="utf-8")
    rows = []
    for number, record in enumerate(records):
        token = record["token"]
        try:
            image = host._preprocess(record["path"])
            proprio = torch.from_numpy(
                np.concatenate(
                    [
                        np.asarray(record["ego"], dtype=np.float32),
                        np.asarray(record["command"], dtype=np.float32),
                    ]
                )
            ).to(device=host.cfg.device)
            context = host._context[None]
            context_mask = host._context_mask[None]
            # ``infer_action`` takes a flat proprio, the context append wants [B, D].
            context_proprio, mask_proprio = model._append_proprio_to_context(
                context, context_mask, proprio[None]
            )

            first_path = os.path.join(args.latent_cache, f"{token}.pt")
            if os.path.exists(first_path):
                first_latent = torch.load(first_path, map_location="cpu", weights_only=True)
            else:
                first_latent = encode_and_cache(model, host, [record["path"]], first_path)
            first_latent = first_latent.to(device=host.cfg.device, dtype=torch.bfloat16)

            memory_path = os.path.join(args.latent_cache, "memory", f"{token}.pt")
            if os.path.exists(memory_path):
                memory_latent = torch.load(memory_path, map_location="cpu", weights_only=True)
            else:
                memory_key = memory_positions.get((record["mem_log"], str(record["mem_token"])))
                if memory_key is None:
                    raise RuntimeError("memory clip not in the index")
                memory_frames = [
                    memory_index[record["mem_log"]][memory_key + step]["path"]
                    for step in range(CLIP_FRAMES)
                ]
                memory_latent = encode_and_cache(model, host, memory_frames, memory_path)
            memory_latent = memory_latent.to(device=host.cfg.device, dtype=torch.bfloat16)

            row = {"token": token, "log": record["log"], "exposure": record["exposure"]}
            prototype = None
            sigma_hat = None
            if gate is not None:
                meta = torch.from_numpy(meta_features(record))[None].to(device=host.cfg.device)
                with torch.no_grad():
                    prototype, gate_map, level = gate(memory_latent, first_latent, meta)
                    sigma_hat = float(gate.injection_level(level))
                row["gate_mean"] = float(gate_map.float().mean())
                row["gate_sigma"] = sigma_hat
            start = time.time()
            action = base_action(
                model, image, proprio, context, context_mask, args.steps, args.seed
            )
            row["action"] = scorer.score(record["log"], token, action_to_traj(action))
            row["action_s"] = time.time() - start
            row["action_ade"] = float(
                np.linalg.norm(action_to_traj(action) - np.asarray(record["future"], dtype=np.float64), axis=1).mean()
            )

            for name in [label for label in conditions if label != "action"]:
                spec = parse_condition(name)
                start = time.time()
                with torch.no_grad():
                    out = denoise_joint_with_memory(
                        model,
                        first_latent,
                        num_frames=CLIP_FRAMES,
                        height=384,
                        width=672,
                        context=context_proprio,
                        context_mask=mask_proprio,
                        context_latents=memory_latent if spec["context_latents"] else None,
                        init_latents_video=(
                            prototype
                            if spec.get("use_gate")
                            else (memory_latent if spec.get("use_prototype") else None)
                        ),
                        start_sigma=sigma_hat if spec.get("auto_sigma") else spec["start_sigma"],
                        num_inference_steps=args.steps,
                        seed=args.seed,
                        action_horizon=H,
                    )
                row[f"{name}_s"] = time.time() - start
                action = np.asarray(out["action"], dtype=np.float32)
                row[name] = scorer.score(record["log"], token, action_to_traj(action))
                row[f"{name}_ade"] = float(
                    np.linalg.norm(action_to_traj(action) - np.asarray(record["future"], dtype=np.float64), axis=1).mean()
                )
                log(
                    f"{number + 1}/{len(records)} {name} pdms={row[name]:.4f} "
                    f"latency={row[f'{name}_s']:.2f}s"
                )
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
        except Exception as error:  # keep the sweep alive on a broken record
            log(f"skip {token}: {type(error).__name__}: {error}")
            continue
    handle.close()

    names = ["action"] + [label for label in conditions if label != "action"]
    summary = {"n": len(rows), "mask_mode": args.mask_mode, "steps": args.steps}
    for name in names:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        summary[name] = {
            "pdms": round(float(np.nanmean(values)), 4),
            "ade": round(float(np.mean([row[f"{name}_ade"] for row in rows])), 4),
            "latency_s": round(float(np.mean([row[f"{name}_s"] for row in rows])), 3),
        }

    def paired(better: str, reference: str) -> dict:
        delta = np.asarray(
            [row[better] - row[reference] for row in rows], dtype=np.float64
        )
        return {
            "mean": round(float(np.nanmean(delta)), 4),
            "se": round(float(np.nanstd(delta, ddof=1) / np.sqrt(len(delta))), 4),
            "wins": int(np.nansum(delta > 0)),
            "losses": int(np.nansum(delta < 0)),
        }

    if "joint" in names and "joint_mem" in names:
        summary["memory_gain"] = paired("joint_mem", "joint")
    for name in names:
        if name == "action":
            continue
        summary[f"{name}_vs_action"] = paired(name, "action")
    for name in names:
        if not name.startswith("prior@"):
            continue
        control = "warm@" + name.split("@", 1)[1]
        if control in names:
            summary[f"{name}_vs_warm"] = paired(name, control)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as summary_handle:
        json.dump(summary, summary_handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
