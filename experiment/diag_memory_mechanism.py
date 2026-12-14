"""P0: is the video memory limited by the injection mechanism or by the memory?

Two diagnostics on the trainval video pairs (same frozen model, same noise):

(a) per-frame error profile of the anchored memory clip, the base rollout, the
    start-state injection at two strengths, and two *guided* rollouts;
(b) guided rollouts that pull the latent back toward a reference after every Euler
    step, ``x <- x + w ((1 - sigma) z_ref + sigma eps - x)``.  With ``z_ref`` the
    real future this is the ceiling any step-wise memory mechanism could reach;
    with ``z_ref`` the memory clip it is the same mechanism fed the real memory.
    If the ceiling is high and the memory version is not, the memory clip -- not
    the mechanism -- is what has to be fixed (re-timing, re-projection, averaging).

``start_sigma = 1 - lambda`` follows the gate's convention, so the injected
conditions are exactly what the trained gate does at that strength.

``--appearance`` adds appearance-only variants of the same clip: ``norm`` matches
the per-channel mean/std of the clip to the current frame, ``lowpass`` keeps only
the coarse spatial structure (the details are left to the model), and the two can
be combined.  They test whether the residual mismatch is an appearance gap that
can be closed without learning anything.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dcrm.eval.video_metrics import rel_l2
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig, load_cached_context
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rollout.video import denoise_video
from dcrm.rfwm.injection.appearance import appearance_reference


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    with np.load(path) as data:
        latents = torch.from_numpy(np.asarray(data["latents"], dtype=np.float32))
    return latents.unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def frame_errors(prediction: torch.Tensor, real: torch.Tensor) -> list[float]:
    """Per-frame squared error, normalised by that frame's own variance."""
    pred = prediction[:, :, 1:].float()
    target = real[:, :, 1:].float()
    err = ((pred - target) ** 2).mean(dim=(0, 1, 3, 4))
    scale = (target**2).mean(dim=(0, 1, 3, 4)).clamp_min(1e-6)
    return (err / scale).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", default="outputs/rfwm/results/diag_memory")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--lambdas", default="0.2,0.4")
    parser.add_argument("--guides", default="0.25,0.5")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--conditions",
        default="inject,guide_gt,guide_mem",
        help="comma list of inject / guide_gt / guide_mem; `base` is always run",
    )
    parser.add_argument(
        "--appearance",
        default="",
        help="comma list of norm / lowpass / norm+lowpass memory variants",
    )
    args = parser.parse_args()

    wanted = {name.strip() for name in args.conditions.split(",") if name.strip()}
    appearance = [name.strip() for name in args.appearance.split(",") if name.strip()]
    lambdas = [float(value) for value in args.lambdas.split(",") if value]
    guides = [float(value) for value in args.guides.split(",") if value]
    records = json.load(open(args.pairs, encoding="utf-8"))["records"][: args.limit]
    os.makedirs(args.out, exist_ok=True)
    log(f"records={len(records)} steps={args.steps} conditions={sorted(wanted)} appearance={appearance}")

    host = SimWAMHost(SimWAMHostConfig(checkpoint=args.checkpoint)).load()
    model = host._model
    device = torch.device(host.cfg.device)
    context_2d, mask_1d = load_cached_context(DEFAULT_PROMPT, device=str(device))
    context = context_2d[None]
    context_mask = mask_1d[None]

    conditions = ["memory", "base"]
    if "inject" in wanted:
        conditions += [f"inject{lam}" for lam in lambdas]
    if "guide_gt" in wanted:
        conditions += [f"guide_gt{w}" for w in guides]
    if "guide_mem" in wanted:
        conditions += [f"guide_mem{w}" for w in guides]
        for variant in appearance:
            conditions += [f"memory_{variant}"]
            conditions += [f"guide_{variant}{w}" for w in guides]
    rows = []
    started = time.time()

    for number, record in enumerate(records):
        memory = load_latent(record["memory"]["path"], device)
        real = load_latent(record["target"]["path"], device)
        if memory.shape != real.shape:
            log(f"skip {record['target']['token']}: shape mismatch")
            continue
        first_frame = real[:, :, 0:1]
        memory = memory + (first_frame - memory[:, :, 0:1])
        proprio = torch.tensor([record["proprio"]], dtype=torch.float32, device=device)
        ctx, ctx_mask = model._append_proprio_to_context(context, context_mask, proprio)
        noise = torch.randn(
            real.shape,
            generator=torch.Generator(device="cpu").manual_seed(args.seed + number),
            device="cpu",
            dtype=torch.float32,
        ).to(device=device, dtype=real.dtype)

        errors = {"memory": frame_errors(memory, real)}
        references = {"": memory}
        for variant in appearance:
            references[variant] = appearance_reference(memory, first_frame, variant)
            errors[f"memory_{variant}"] = frame_errors(references[variant], real)
        base_rel_l2 = float("nan")
        with torch.no_grad():
            base = denoise_video(
                model, noise.clone(), 1.0, args.steps, ctx, ctx_mask, first_frame
            )
            errors["base"] = frame_errors(base, real)
            base_rel_l2 = rel_l2(base, real)
            del base
            if "inject" in wanted:
                for lam in lambdas:
                    state = lam * memory + (1.0 - lam) * noise
                    state = state.clone()
                    state[:, :, 0:1] = first_frame
                    out = denoise_video(
                        model, state, 1.0 - lam, args.steps, ctx, ctx_mask, first_frame
                    )
                    errors[f"inject{lam}"] = frame_errors(out, real)
                    del out, state
            guided = []
            if "guide_gt" in wanted:
                guided.append(("guide_gt", real))
            if "guide_mem" in wanted:
                guided.append(("guide_mem", memory))
                guided += [(f"guide_{variant}", references[variant]) for variant in appearance]
            for weight in guides:
                for name, reference in guided:
                    def guidance(state, sigma_after, _index, ref=reference, w=weight):
                        target = (1.0 - sigma_after) * ref + sigma_after * noise
                        return state + w * (target - state)

                    out = denoise_video(
                        model,
                        noise.clone(),
                        1.0,
                        args.steps,
                        ctx,
                        ctx_mask,
                        first_frame,
                        after_step=guidance,
                    )
                    errors[f"{name}{weight}"] = frame_errors(out, real)
                    del out
        torch.cuda.empty_cache()
        row = {
            "token": record["target"]["token"],
            "errors": errors,
            "rel_l2": {
                "memory": rel_l2(memory, real),
                "base": base_rel_l2,
            },
        }
        rows.append(row)
        if (number + 1) % 10 == 0:
            log(f"{number + 1}/{len(records)} {time.time() - started:.0f}s")

    summary = {"n": len(rows), "steps": args.steps, "conditions": {}}
    for name in conditions:
        values = np.asarray([row["errors"][name] for row in rows], dtype=np.float64)
        summary["conditions"][name] = {
            "per_frame": [round(float(v), 5) for v in values.mean(axis=0)],
            "mean": round(float(values.mean()), 5),
        }
    base = np.asarray([row["errors"]["base"] for row in rows], dtype=np.float64)
    for name in conditions:
        if name == "base":
            continue
        other = np.asarray([row["errors"][name] for row in rows], dtype=np.float64)
        summary["conditions"][name]["vs_base"] = {
            "delta": round(float((other - base).mean()), 6),
            "per_frame_delta": [round(float(v), 5) for v in (other - base).mean(axis=0)],
            "frames_better": [int(v) for v in (other < base).sum(axis=0)],
        }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    frames = len(summary["conditions"]["base"]["per_frame"])
    header = "condition".ljust(16) + "".join(f"f{t + 1:>2} " for t in range(frames)) + "   mean"
    print(header)
    for name in conditions:
        per = summary["conditions"][name]["per_frame"]
        print(name.ljust(16) + "".join(f"{v:5.3f} " for v in per) + f"  {summary['conditions'][name]['mean']:.4f}")
    log(json.dumps({name: summary["conditions"][name].get("vs_base", {}) for name in conditions if name != "base"}))


if __name__ == "__main__":
    main()
