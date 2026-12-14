"""Train the scenario gate: two variance heads, an analytic strength, a refiner.

Three quantities are measured on the training split, per pair and with no
gradient (``--stage labels``):

* ``e_mem``  -- error of the remembered clip against the real future,
* ``e_base`` -- error of the frozen model's own K-step rollout from noise,
* ``E(lambda)`` -- rollout error at two fixed strengths, same noise sample.

The heads are then fitted (``--stage fit``) with

    L_var  = log s2_hat + e / s2_hat                      (Gaussian NLL, zero mean)
    L_pref = hinge on lambda against the better of the two labelled strengths

and ``lambda = sigmoid(log s2_base - log s2_mem)`` is the inverse-variance weight
of the memory against the conditioned model.  Finally ``delta`` is trained with
the differentiable rollout loss at the predicted strength.  Nothing here uses a
fixed strength at inference: the strength is a function of the scenario.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rollout.video import denoise_video
from dcrm.rfwm.injection.gate import (
    SchemaGate,
    count_parameters,
    memory_initial_state,
    preference_loss,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    """Load one bank clip ``[C, T, h, w]`` as a batched bf16 GPU tensor."""
    with np.load(path) as data:
        latent = torch.from_numpy(np.asarray(data["latents"], dtype=np.float32))
    return latent.unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def normalized_error(prediction: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """MSE over the predicted frames, divided by the target variance."""
    target = real[:, :, 1:].float()
    mse = torch.mean((prediction[:, :, 1:].float() - target) ** 2)
    return mse / target.pow(2).mean().clamp_min(1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--labels", default="")
    parser.add_argument("--stage", choices=("labels", "fit", "all"), default="all")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--rollout-steps", type=int, default=2)
    parser.add_argument("--label-strengths", default="0.1,0.4")
    parser.add_argument("--head-epochs", type=int, default=300)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--var-weight", type=float, default=1.0)
    parser.add_argument("--pref-weight", type=float, default=0.5)
    parser.add_argument("--delta-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=1e-3)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--proprio", type=int, default=1)
    parser.add_argument("--anchor", type=int, default=1)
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

    device = torch.device("cuda")
    model = None
    context = context_mask = None

    def load_model() -> None:
        nonlocal model, context, context_mask
        if model is not None:
            return
        cfg = SimWAMHostConfig(
            checkpoint=args.checkpoint,
            load_text_encoder=True,
            prompt=DEFAULT_PROMPT,
            grad_checkpoint=args.delta_epochs > 0,
        )
        host = SimWAMHost(cfg).load()
        model = host._model
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        context = host._context[None]
        context_mask = host._context_mask[None]
        log("frozen model ready")

    def sample_context(record: dict):
        if not args.proprio:
            return context, context_mask
        proprio = torch.tensor([record["proprio"]], dtype=torch.float32, device=device)
        return model._append_proprio_to_context(context, context_mask, proprio)

    # ---------------------------------------------------------------- labels
    if args.stage in ("labels", "all"):
        load_model()
        handle = open(labels_path, "w", encoding="utf-8")
        start = time.time()
        for index, record in enumerate(records):
            memory = load_latent(record["memory"]["path"], device)
            real = load_latent(record["target"]["path"], device)
            if memory.shape != real.shape:
                raise ValueError(
                    f"memory {tuple(memory.shape)} and target {tuple(real.shape)} differ"
                )
            first_frame = real[:, :, 0:1]
            if args.anchor:
                memory = memory + (first_frame - memory[:, :, 0:1])
            noise = torch.randn(
                real.shape,
                generator=torch.Generator(device=device).manual_seed(args.seed + index),
                device=device,
                dtype=torch.float32,
            ).to(real.dtype)
            ctx, ctx_mask = sample_context(record)
            with torch.no_grad():
                base = denoise_video(
                    model, noise.clone(), 1.0, args.rollout_steps, ctx, ctx_mask, first_frame
                )
                entry = {
                    "index": index,
                    "token": record["target"]["token"],
                    "e_mem": float(normalized_error(memory, real)),
                    "e_base": float(normalized_error(base, real)),
                    "strengths": strengths,
                    "errors": [],
                }
                for strength in strengths:
                    state = strength * memory + (1.0 - strength) * noise
                    state = state.clone()
                    state[:, :, 0:1] = first_frame
                    out = denoise_video(
                        model,
                        state,
                        1.0 - strength,
                        args.rollout_steps,
                        ctx,
                        ctx_mask,
                        first_frame,
                    )
                    entry["errors"].append(float(normalized_error(out, real)))
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
            if (index + 1) % args.log_every == 0:
                log(f"labels {index + 1}/{len(records)} {time.time() - start:.0f}s")
        handle.close()
        log(f"labels -> {labels_path}")

    if args.stage == "labels":
        return

    # ------------------------------------------------------------ head fitting
    labels = [json.loads(line) for line in open(labels_path, encoding="utf-8")]
    matched = [
        (records[entry["index"]], entry) for entry in labels if entry["index"] < len(records)
    ]
    gate = SchemaGate(n_features=len(payload["feature_names"])).to(device)
    features = torch.tensor(
        [record["features"] for record, _ in matched], dtype=torch.float32, device=device
    )
    gate.fit_feature_stats(features)
    log(f"trainable gate parameters={count_parameters(gate)}")

    e_mem = torch.tensor([entry["e_mem"] for _, entry in matched], device=device)
    e_base = torch.tensor([entry["e_base"] for _, entry in matched], device=device)
    err_a = torch.tensor([entry["errors"][0] for _, entry in matched], device=device)
    err_b = torch.tensor([entry["errors"][1] for _, entry in matched], device=device)
    label_low, label_high = strengths[0], strengths[-1]
    prefer_high = (err_b < err_a).float()
    margin = 0.02
    preference_info = {
        "labels": [float(label_low), float(label_high)],
        "margin": margin,
        "prefer_high_fraction": round(float(prefer_high.mean()), 4),
    }
    head_parameters = list(gate.trunk.parameters()) + list(gate.mem_head.parameters()) + list(
        gate.base_head.parameters()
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
        # Paired preference on the predicted strength: the labelled pair says which
        # end of the strength range this scene wants, so lambda has to clear the
        # other one. It acts on the prediction, so the term carries a gradient.
        loss_pref = preference_loss(
            out["strength"], err_a, err_b, label_low, label_high, margin
        )
        loss = args.var_weight * loss_var + args.pref_weight * loss_pref
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0 or epoch == 0:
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
    log(
        "fitted strength mean={:.3f} min={:.3f} max={:.3f}".format(
            float(strength.mean()), float(strength.min()), float(strength.max())
        )
    )
    pred_mem = fitted["log_var_mem"].detach().cpu().numpy()
    pred_base = fitted["log_var_base"].detach().cpu().numpy()
    true_mem = np.log(np.maximum(e_mem.detach().cpu().numpy(), 1e-8))
    true_base = np.log(np.maximum(e_base.detach().cpu().numpy(), 1e-8))
    log(
        "variance fit: corr(log s2_mem, log e_mem)={:.3f} corr(log s2_base, log e_base)={:.3f}".format(
            float(np.corrcoef(pred_mem, true_mem)[0, 1]),
            float(np.corrcoef(pred_base, true_base)[0, 1]),
        )
    )
    torch.save(
        {
            "state_dict": gate.state_dict(),
            "feature_names": payload["feature_names"],
            "config": vars(args),
            "history": history,
            "preference": preference_info,
        },
        os.path.join(args.out, "gate.pt"),
    )

    # ------------------------------------------------------------ delta training
    if args.delta_epochs > 0:
        load_model()
        for parameter in head_parameters:
            parameter.requires_grad_(False)
        delta_parameters = [
            p for p in gate.parameters() if p.requires_grad
        ]
        optimizer_delta = torch.optim.AdamW(
            delta_parameters, lr=args.lr, weight_decay=args.weight_decay
        )
        rng = np.random.default_rng(args.seed)
        for epoch in range(args.delta_epochs):
            order = rng.permutation(len(matched))
            running = {"loss": 0.0, "rec": 0.0, "reg": 0.0, "strength": 0.0}
            start = time.time()
            for step, index in enumerate(order):
                record = matched[index][0]
                memory = load_latent(record["memory"]["path"], device)
                real = load_latent(record["target"]["path"], device)
                first_frame = real[:, :, 0:1]
                if args.anchor:
                    memory = memory + (first_frame - memory[:, :, 0:1])
                noise = torch.randn(
                    real.shape,
                    generator=torch.Generator(device=device).manual_seed(args.seed + int(index)),
                    device=device,
                    dtype=torch.float32,
                ).to(real.dtype)
                ctx, ctx_mask = sample_context(record)
                out = gate(features[index : index + 1], latent_shape=memory.shape[1:])
                state = memory_initial_state(
                    memory, out["delta"], out["strength"].detach(), first_frame, noise
                )
                sigma = 1.0 - float(out["strength"].detach())
                rollout = denoise_video(
                    model, state, sigma, args.rollout_steps, ctx, ctx_mask, first_frame
                )
                target = real[:, :, 1:].float()
                loss_rec = torch.mean((rollout[:, :, 1:].float() - target) ** 2)
                loss_reg = out["delta"].pow(2).mean()
                loss = loss_rec + args.gamma * loss_reg
                optimizer_delta.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(delta_parameters, 1.0)
                optimizer_delta.step()
                running["loss"] += float(loss.detach())
                running["rec"] += float(loss_rec.detach())
                running["reg"] += float(loss_reg.detach())
                running["strength"] += float(out["strength"])
                if (step + 1) % args.log_every == 0:
                    count = step + 1
                    log(
                        f"delta epoch {epoch + 1} {count}/{len(order)} "
                        f"loss={running['loss'] / count:.4f} rec={running['rec'] / count:.4f} "
                        f"reg={running['reg'] / count:.5f} lambda={running['strength'] / count:.3f}"
                    )
            count = max(len(order), 1)
            history.append(
                {
                    "epoch": "delta",
                    "loss": round(running["loss"] / count, 5),
                    "rec": round(running["rec"] / count, 5),
                    "reg": round(running["reg"] / count, 5),
                    "seconds": round(time.time() - start, 1),
                }
            )
            torch.save(
                {
                    "state_dict": gate.state_dict(),
                    "feature_names": payload["feature_names"],
                    "config": vars(args),
                    "history": history,
                    "preference": preference_info,
                },
                os.path.join(args.out, "gate.pt"),
            )
            log(json.dumps(history[-1]))

    summary = {
        "pairs": len(matched),
        "trainable_parameters": count_parameters(gate),
        "preference": preference_info,
        "strength_mean": round(float(strength.mean()), 4),
        "strength_std": round(float(strength.std()), 4),
        "strength_min": round(float(strength.min()), 4),
        "strength_max": round(float(strength.max()), 4),
        "history": history,
        "config": vars(args),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(
        json.dumps({k: summary[k] for k in ("pairs", "strength_mean", "strength_std")})
    )


if __name__ == "__main__":
    main()
