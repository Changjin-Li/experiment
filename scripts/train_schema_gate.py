"""Train the static-schema gate that initialises the video rollout.

Objective (see :mod:`dcrm.rfwm.injection.gate` for the derivation)::

    x_sigma = lambda * (m + delta) + (1 - lambda) * eps,   sigma = 1 - lambda
    L       = || x_K - z_real ||^2                      (truncated rollout)
            + beta  * (log s2_pred - log s2_real)^2      (reliability calibration)
            + gamma * mean(delta^2)                      (correction energy)

Only the gate is trained; every parameter of the frozen world model is set to
``requires_grad=False`` and the gradient reaches the gate through K Euler steps
of the frozen DiT.  ``s2_real`` is the realised memory error in units of the
target latent variance, which is exactly the quantity ``lambda = 1 / (1 + s^2)``
needs.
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
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rollout.video import denoise_video
from dcrm.rfwm.injection.gate import SchemaGate, count_parameters, memory_initial_state


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    """Load one bank clip ``[C, T, h, w]`` as a batched bf16 GPU tensor."""
    with np.load(path) as data:
        latent = torch.from_numpy(np.asarray(data["latents"], dtype=np.float32))
    return latent.unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--rollout-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1e-3)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument(
        "--proprio",
        type=int,
        default=1,
        help="append the 8-D ego state to the video context, as the base model was trained",
    )
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    payload = json.load(open(args.pairs, "r", encoding="utf-8"))
    records = payload["records"]
    if args.max_pairs:
        records = records[: args.max_pairs]
    if not records:
        raise ValueError("no pairs to train on")
    log(f"pairs={len(records)} places={len({r['place'] for r in records})}")

    cfg = SimWAMHostConfig(
        checkpoint=args.checkpoint,
        load_text_encoder=True,
        prompt=DEFAULT_PROMPT,
        grad_checkpoint=True,
    )
    host = SimWAMHost(cfg).load()
    model = host._model
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    device = torch.device(cfg.device)
    context = host._context[None]
    context_mask = host._context_mask[None]
    log("frozen model ready")

    gate = SchemaGate(n_features=len(payload["feature_names"])).to(device)
    features = torch.tensor(
        [record["features"] for record in records], dtype=torch.float32, device=device
    )
    gate.fit_feature_stats(features)
    gate_parameters = [p for p in gate.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        gate_parameters, lr=args.lr, weight_decay=args.weight_decay
    )
    log(f"trainable gate parameters={count_parameters(gate)}")

    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    history = []
    predicted, realised = [], []
    for epoch in range(args.epochs):
        order = rng.permutation(len(records))
        running = {"loss": 0.0, "rec": 0.0, "cal": 0.0, "reg": 0.0, "strength": 0.0}
        start = time.time()
        for step, index in enumerate(order):
            record = records[index]
            memory = load_latent(record["memory"]["path"], device)
            real = load_latent(record["target"]["path"], device)
            if memory.shape != real.shape:
                raise ValueError(
                    f"memory {tuple(memory.shape)} and target {tuple(real.shape)} differ; "
                    "re-encode the bank with scripts/encode_place_visits.py"
                )
            first_frame = real[:, :, 0:1]
            noise = torch.randn(
                real.shape, generator=generator, device=device, dtype=torch.float32
            ).to(real.dtype)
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

            out = gate(features[index : index + 1], latent_shape=memory.shape[1:])
            state = memory_initial_state(
                memory, out["delta"], out["strength"], first_frame, noise
            )
            sigma = 1.0 - float(out["strength"].detach())
            rollout = denoise_video(
                model, state, sigma, args.rollout_steps, context_r, mask_r, first_frame
            )

            target = real[:, :, 1:].float()
            loss_rec = torch.mean((rollout[:, :, 1:].float() - target) ** 2)
            memory_error = torch.mean((memory[:, :, 1:].float() - target) ** 2)
            s2_real = memory_error / target.pow(2).mean().clamp_min(1e-6)
            log_s2_real = torch.log(s2_real.detach().clamp_min(1e-6))
            loss_cal = (out["log_s2"] - log_s2_real).pow(2).mean()
            loss_reg = out["delta"].pow(2).mean()
            loss = loss_rec + args.beta * loss_cal + args.gamma * loss_reg

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate_parameters, 1.0)
            optimizer.step()

            predicted.append(float(out["log_s2"].detach()))
            realised.append(float(log_s2_real))
            running["loss"] += float(loss.detach())
            running["rec"] += float(loss_rec.detach())
            running["cal"] += float(loss_cal.detach())
            running["reg"] += float(loss_reg.detach())
            running["strength"] += float(out["strength"].detach())
            if (step + 1) % args.log_every == 0:
                count = step + 1
                log(
                    f"epoch {epoch + 1} {count}/{len(order)} "
                    f"loss={running['loss'] / count:.4f} rec={running['rec'] / count:.4f} "
                    f"cal={running['cal'] / count:.4f} reg={running['reg'] / count:.4f} "
                    f"lambda={running['strength'] / count:.3f}"
                )
        count = max(len(order), 1)
        entry = {
            "epoch": epoch + 1,
            "loss": round(running["loss"] / count, 5),
            "rec": round(running["rec"] / count, 5),
            "cal": round(running["cal"] / count, 5),
            "reg": round(running["reg"] / count, 5),
            "lambda": round(running["strength"] / count, 4),
            "seconds": round(time.time() - start, 1),
        }
        history.append(entry)
        log(json.dumps(entry))
        if (epoch + 1) % args.save_every == 0:
            torch.save(
                {
                    "state_dict": gate.state_dict(),
                    "feature_names": payload["feature_names"],
                    "config": vars(args),
                    "history": history,
                },
                os.path.join(args.out, "gate.pt"),
            )

    predicted_array = np.asarray(predicted)
    realised_array = np.asarray(realised)
    correlation = (
        float(np.corrcoef(predicted_array, realised_array)[0, 1])
        if predicted_array.std() > 0 and realised_array.std() > 0
        else 0.0
    )
    summary = {
        "pairs": len(records),
        "places": len({record["place"] for record in records}),
        "trainable_parameters": count_parameters(gate),
        "epochs": args.epochs,
        "rollout_steps": args.rollout_steps,
        "history": history,
        "lambda_mean": round(float(np.mean(1.0 / (1.0 + np.exp(predicted_array)))), 4),
        "log_s2_pred_mean": round(float(predicted_array.mean()), 4),
        "log_s2_real_mean": round(float(realised_array.mean()), 4),
        "calibration_correlation": round(correlation, 4),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps({k: summary[k] for k in ("lambda_mean", "calibration_correlation")}))


if __name__ == "__main__":
    main()
