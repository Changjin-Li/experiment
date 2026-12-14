"""Train the action-side memory gate: two variance heads, analytic strength.

For every training pair ``scripts/build_action_pairs.py`` produced, three
trajectories are sampled with the frozen action expert and one fixed seed:

* ``base``      -- pure noise, the released planner;
* ``mem@0.1``   -- ``x = 0.1 * a_mem + 0.9 * eps`` (two strengths for the
                   paired-preference term).

``e_base`` and ``e_mem`` are the normalised errors against the real future, and
the heads are fitted with

    L_var  = log s2 + e / s2                                  (Gaussian NLL)
    L_pref = BCE-like logistic loss on (E_a - E_b) / tau      (paired preference)

so ``lambda = sigmoid(log s2_base - log s2_mem)`` is the inverse-variance weight
of the remembered trajectory against the conditioned model.  Nothing is a fixed
strength at test time.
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

from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig, load_cached_context
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rollout.action import denoise_action, normalize_poses
from dcrm.rfwm.injection.gate import SchemaGate, count_parameters


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def normalized_error(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """MSE divided by the target's own variance, so errors are scene-relative."""
    mse = torch.mean((prediction.float() - target.float()) ** 2)
    return float(mse / target.float().pow(2).mean().clamp_min(1e-6))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--labels", default="")
    parser.add_argument("--stage", choices=("labels", "fit", "all"), default="all")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--label-strengths", default="0.1,0.4")
    parser.add_argument("--head-epochs", type=int, default=800)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lambda-max", type=float, default=0.5)
    parser.add_argument("--var-weight", type=float, default=1.0)
    parser.add_argument("--pref-weight", type=float, default=0.5)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    if not args.pairs or not args.out:
        raise SystemExit("--pairs and --out are required (directly or through --config)")

    os.makedirs(args.out, exist_ok=True)
    payload = json.load(open(args.pairs, "r", encoding="utf-8"))
    records = payload["records"]
    if args.max_pairs:
        records = records[: args.max_pairs]
    if not records:
        raise ValueError("no pairs to train on")
    labels_path = args.labels or os.path.join(args.out, "labels.jsonl")
    strengths = [float(value) for value in args.label_strengths.split(",") if value]
    log(f"pairs={len(records)} places={len({r['place'] for r in records})}")

    model = None
    context = context_mask = None
    if args.stage in ("labels", "all"):
        host = SimWAMHost(SimWAMHostConfig(checkpoint=args.checkpoint)).load()
        model = host._model
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        context_2d, mask_1d = load_cached_context(DEFAULT_PROMPT, device=host.cfg.device)
        context = context_2d[None]
        context_mask = mask_1d[None]
        log("frozen model ready")

    if args.stage in ("labels", "all"):
        handle = open(labels_path, "w", encoding="utf-8")
        started = time.time()
        for index, record in enumerate(records):
            image = host._preprocess(record["image"])
            proprio = torch.tensor(
                [record["proprio"]], dtype=torch.float32, device=host.cfg.device
            )
            target = torch.tensor([record["action"]], dtype=torch.float32, device="cpu")
            prior_norm = torch.from_numpy(normalize_poses(record["prior"]))
            horizon = len(record["action"])
            entry = {
                "index": index,
                "token": record["token"],
                "e_mem": normalized_error(prior_norm, target),
                "strengths": strengths,
                "errors": [],
            }
            base = denoise_action(
                model,
                input_image=image,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                action_horizon=horizon,
                steps=args.steps,
                seed=args.seed + index,
            )
            entry["e_base"] = normalized_error(base.unsqueeze(0), target)
            for strength in strengths:
                out = denoise_action(
                    model,
                    input_image=image,
                    proprio=proprio,
                    context=context,
                    context_mask=context_mask,
                    action_horizon=horizon,
                    steps=args.steps,
                    seed=args.seed + index,
                    init_action=prior_norm,
                    strength=strength,
                )
                entry["errors"].append(normalized_error(out.unsqueeze(0), target))
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
            if (index + 1) % args.log_every == 0:
                log(f"labels {index + 1}/{len(records)} {time.time() - started:.0f}s")
        handle.close()
        log(f"labels -> {labels_path}")
    if args.stage == "labels":
        return

    labels = [json.loads(line) for line in open(labels_path, encoding="utf-8")]
    matched = [(records[e["index"]], e) for e in labels if e["index"] < len(records)]
    features = torch.tensor(
        [record["features"] for record, _ in matched], dtype=torch.float32
    )
    gate = SchemaGate(n_features=len(payload["feature_names"]), hidden=args.hidden, rank=0)
    gate.LAMBDA_MAX = float(args.lambda_max)
    gate.fit_feature_stats(features)
    log(f"trainable gate parameters={count_parameters(gate)}")

    device = torch.device("cpu")
    gate = gate.to(device)
    features = features.to(device)
    e_mem = torch.tensor([e["e_mem"] for _, e in matched], dtype=torch.float32)
    e_base = torch.tensor([e["e_base"] for _, e in matched], dtype=torch.float32)
    err_a = torch.tensor([e["errors"][0] for _, e in matched], dtype=torch.float32)
    err_b = torch.tensor([e["errors"][1] for _, e in matched], dtype=torch.float32)
    label_low, label_high = strengths[0], strengths[1]
    prefer_high = (err_b < err_a).float()
    margin = 0.02
    head_parameters = (
        list(gate.trunk.parameters())
        + list(gate.mem_head.parameters())
        + list(gate.base_head.parameters())
    )
    optimizer = torch.optim.Adam(head_parameters, lr=args.head_lr)
    history = []
    for epoch in range(args.head_epochs):
        out = gate(features)
        var_mem = torch.exp(out["log_var_mem"]).clamp_min(1e-3)
        var_base = torch.exp(out["log_var_base"]).clamp_min(1e-3)
        loss_var = torch.mean(out["log_var_mem"] + e_mem / var_mem) + torch.mean(
            out["log_var_base"] + e_base / var_base
        )
        # Paired preference: when the larger label strength won the scene, lambda has
        # to clear the smaller one (and vice versa). It acts on the predicted
        # strength, so unlike the video trainer this term is not a constant.
        lam = out["strength"]
        loss_pref = torch.mean(
            prefer_high * torch.relu(label_low - lam + margin)
            + (1.0 - prefer_high) * torch.relu(lam - label_high + margin)
        )
        loss = args.var_weight * loss_var + args.pref_weight * loss_pref
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch == 0 or (epoch + 1) % 50 == 0:
            strength = out["strength"].detach()
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": round(float(loss.detach()), 5),
                    "var": round(float(loss_var.detach()), 5),
                    "pref": round(float(loss_pref.detach()), 5),
                    "strength_mean": round(float(strength.mean()), 4),
                    "strength_std": round(float(strength.std()), 4),
                }
            )
            log(json.dumps(history[-1]))
    with torch.no_grad():
        fitted = gate(features)
    strength = fitted["strength"]
    true_mem = np.log(np.maximum(e_mem.numpy(), 1e-8))
    true_base = np.log(np.maximum(e_base.numpy(), 1e-8))
    pred_mem = fitted["log_var_mem"].numpy()
    pred_base = fitted["log_var_base"].numpy()
    summary = {
        "pairs": len(matched),
        "trainable_parameters": count_parameters(gate),
        "prefer_high_fraction": round(float(prefer_high.mean()), 4),
        "strength_mean": round(float(strength.mean()), 4),
        "strength_std": round(float(strength.std()), 4),
        "strength_min": round(float(strength.min()), 4),
        "strength_max": round(float(strength.max()), 4),
        "corr_log_var_mem": round(float(np.corrcoef(pred_mem, true_mem)[0, 1]), 4),
        "corr_log_var_base": round(float(np.corrcoef(pred_base, true_base)[0, 1]), 4),
        "labels_strengths": strengths,
        "history": history,
        "config": vars(args),
    }
    torch.save(
        {
            "state_dict": gate.state_dict(),
            "feature_names": payload["feature_names"],
            "lambda_max": float(args.lambda_max),
            "config": vars(args),
            "history": history,
        },
        os.path.join(args.out, "gate.pt"),
    )
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps({k: summary[k] for k in ("pairs", "strength_mean", "corr_log_var_mem")}))


if __name__ == "__main__":
    main()
