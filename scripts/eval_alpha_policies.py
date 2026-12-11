"""Paired multi-seed PDMS comparison of memory injection strengths.

Single-sample PDMS is very noisy, so every policy is evaluated with the same set
of sampler seeds (paired design): the per-record difference against the plain
sampler is much tighter than comparing independent runs. The learned gate is
evaluated alongside fixed injection strengths to check whether training actually
lands near the best strength.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.eval.pdm_pool import PdmPool, build_pdm_scorer
from dcrm.rollout import infer_action_with_prior
from dcrm.rfwm.familiarity.gate import AlphaGate
from scripts.gate_pdm import (
    BASE_STEPS,
    FIXED_PROMPT,
    H,
    N_SAMPLES,
    action_to_traj,
    features_of,
    load_model,
    stratified_sample,
    traj_to_action,
)


def log(message: str) -> None:
    print(message, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--stratify", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--alpha-model", default="")
    parser.add_argument("--alphas", default="0.3,0.6,0.9,1.0")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    records = json.load(open(args.records, encoding="utf-8"))
    if args.limit and len(records) > args.limit:
        records = (
            stratified_sample(records, args.limit)
            if args.stratify
            else records[:: max(len(records) // args.limit, 1)][: args.limit]
        )
    alphas = [float(part) for part in args.alphas.split(",") if part.strip()]

    host = load_model(prompt=FIXED_PROMPT, checkpoint=args.checkpoint)
    # The main-process scorer warms each metric cache sequentially; policy
    # scores then run in the pool without two workers racing on one token.
    scorer = build_pdm_scorer(args.split)
    model = host._model
    gate = AlphaGate.load(args.alpha_model) if args.alpha_model else None
    log(f"ready records={len(records)} alphas={alphas} seeds={args.seeds}")

    rows = []
    with PdmPool(args.split, workers=args.workers) as pool:
        for number, record in enumerate(records):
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
            prior = torch.from_numpy(traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32)))

            with torch.no_grad():
                base = np.asarray(
                    model.infer_action(
                        prompt=None,
                        input_image=image,
                        action_horizon=H,
                        proprio=proprio,
                        context=context,
                        context_mask=context_mask,
                        num_inference_steps=BASE_STEPS,
                        seed=0,
                        num_samples=N_SAMPLES,
                    )["action"],
                    dtype=np.float32,
                )
            base_scores = [
                scorer.score(record["log"], record["token"], action_to_traj(item)) for item in base
            ]
            row = {
                "token": record["token"],
                "exposure": record["exposure"],
                "base": float(np.mean(base_scores)),
            }
            policies = {f"alpha{alpha:g}": alpha for alpha in alphas}
            if gate is not None:
                policies["policy"] = float(gate.predict_alpha(features_of(record)[None, :])[0])
            requests, names = [], []
            for name, alpha in policies.items():
                for seed in range(args.seeds):
                    with torch.no_grad():
                        action = np.asarray(
                            infer_action_with_prior(
                                model,
                                image,
                                context,
                                context_mask,
                                priors=[prior],
                                start_sigmas=[1.0 - alpha],
                                steps=args.steps,
                                proprio=proprio,
                                seed=seed,
                            )[0].float().cpu(),
                            dtype=np.float32,
                        )
                    requests.append((record["log"], record["token"], action_to_traj(action)))
                    names.append(name)
            scores = pool.score(requests)
            for name, alpha in policies.items():
                values = [score for score, key in zip(scores, names) if key == name]
                row[name] = float(np.nanmean(values))
                row[f"{name}_alpha"] = alpha
            rows.append(row)
            with open(os.path.join(args.out, f"{record['token']}.json"), "w", encoding="utf-8") as handle:
                json.dump(row, handle)
            summary = {"n": len(rows), "base": round(float(np.mean([r["base"] for r in rows])), 4)}
            for name in policies:
                summary[name] = round(float(np.mean([r[name] for r in rows])), 4)
            log(f"{number + 1}/{len(records)} {summary}")

    names = [key for key in rows[0] if key.startswith(("alpha", "policy")) and not key.endswith("_alpha")]
    summary = {"n": len(rows), "seeds": args.seeds, "steps": args.steps}
    summary["base"] = round(float(np.mean([r["base"] for r in rows])), 4)
    for name in names:
        values = np.asarray([r[name] for r in rows])
        base = np.asarray([r["base"] for r in rows])
        summary[name] = {
            "pdms": round(float(values.mean()), 4),
            "gain_vs_base": round(float((values - base).mean()), 4),
            "gain_se": round(float((values - base).std(ddof=1) / np.sqrt(len(rows))), 4),
            "wins": int((values > base).sum()),
            "alpha_mean": round(float(np.mean([r[f"{name}_alpha"] for r in rows])), 3),
        }
    for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 20), (21, 10**9)):
        subset = [r for r in rows if lo <= r["exposure"] <= hi]
        if not subset:
            continue
        entry = {"n": len(subset), "base": round(float(np.mean([r["base"] for r in subset])), 4)}
        for name in names:
            entry[name] = round(float(np.mean([r[name] for r in subset])), 4)
        summary[f"exp{lo}-{hi if hi < 10**9 else 'inf'}"] = entry
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
