"""Train the decision-theoretic scenario gate on deployment rollouts.

The gate no longer uses the inverse-variance estimator of two supposedly
unbiased, uncorrelated predictors.  Instead:

1. ``--stage labels`` rolls out the frozen model with the shared delivery
   operator (``dcrm.rfwm.injection.delivery.denoise_with_memory``) on a dense
   grid of memory strengths plus the base rollout, using the same memory
   preparation, step count, noise sample and schedule as deployment.  For every
   candidate and pair it records standard decoded PSNR and LPIPS on future
   frames and the latent normalised error, plus the bias-aware optimal linear
   mixing coefficient
   ``lambda_linear = clip(<z0 - base, m - base> / ||m - base||^2, 0, 1)`` for
   analysis.  Labels are appended to ``labels.jsonl`` and can be resumed.
2. ``--stage fit`` splits the pairs by place into train and held-out calibration
   parts, fits ``PolicyGate`` improvement predictions on the train places, and
   calibrates the abstain margin on the held-out places.  Candidate strengths
   include 0 (abstain), so the gate can return exactly zero.
3. ``--stage all`` also trains the low-rank ``delta`` correction through the
   same differentiable operator at the selected strength.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from dcrm.eval.video_metrics import LpipsMetric, psnr
from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig
from dcrm.paths import SIMWAM_CHECKPOINT
from dcrm.rollout.video import denoise_video
from dcrm.rfwm.injection.appearance import prepare_memory
from dcrm.rfwm.injection.delivery import denoise_with_memory
from dcrm.rfwm.injection.policy import PolicyGate

FUTURE_FRAMES = tuple(range(1, 9))
OBJECTIVES = ("psnr", "lpips")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_latent(path: str, device: torch.device) -> torch.Tensor:
    """Load one bank clip ``[C, T, h, w]`` as a batched bf16 GPU tensor."""
    with np.load(path) as data:
        latent = torch.from_numpy(np.asarray(data["latents"], dtype=np.float32))
    return latent.unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def normalized_error(prediction: torch.Tensor, real: torch.Tensor) -> float:
    """MSE over the predicted frames, divided by the target variance."""
    target = real[:, :, 1:].float()
    mse = torch.mean((prediction[:, :, 1:].float() - target) ** 2)
    return float(mse / target.pow(2).mean().clamp_min(1e-6))


@torch.no_grad()
def decode_latent_batch(model, latents: torch.Tensor) -> np.ndarray:
    """Decode ``[B, C, T, h, w]`` latents to uint8 frames ``[B, T, H, W, 3]``."""
    video = model.vae.model.decode(latents, model.vae.scale)
    video = video.detach().float().clamp(-1.0, 1.0)
    video = ((video + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    return np.transpose(video, (0, 2, 3, 4, 1))


def decode_chunks(model, latents: torch.Tensor, chunk: int) -> np.ndarray:
    chunks = []
    for start in range(0, latents.shape[0], chunk):
        chunks.append(decode_latent_batch(model, latents[start : start + chunk]))
    return np.concatenate(chunks, axis=0)


def decoded_metrics(
    model,
    latents: torch.Tensor,
    real_frames: np.ndarray,
    lpips_metric: LpipsMetric,
    decode_batch: int,
) -> dict:
    """Per-condition decoded PSNR / LPIPS on frames t=1..8."""
    batch = int(latents.shape[0])
    frames = decode_chunks(model, latents, decode_batch)
    psnr_values = np.zeros(batch, dtype=np.float64)
    lpips_values = np.zeros(batch, dtype=np.float64)
    for b in range(batch):
        psnr_values[b] = float(
            np.mean([psnr(frames[b, t], real_frames[0, t]) for t in FUTURE_FRAMES])
        )
        lpips_values[b] = float(
            np.mean(
                lpips_metric.per_frame(
                    [frames[b, t] for t in FUTURE_FRAMES],
                    [real_frames[0, t] for t in FUTURE_FRAMES],
                )
            )
        )
    return {"psnr": psnr_values, "lpips": lpips_values}


def read_labels(path: str, strengths: list[float]) -> dict[int, dict]:
    """Read existing label rows, rejecting a different strength grid."""
    done: dict[int, dict] = {}
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return done
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if list(entry.get("strengths", [])) != list(strengths):
                raise ValueError("existing labels use a different strength grid")
            done[int(entry["index"])] = entry
    return done


def objective_targets(entries: list[dict], objective: str) -> torch.Tensor:
    return torch.tensor(
        [entry[f"improvement_{objective}"] for entry in entries],
        dtype=torch.float32,
    )


def choose_margin(
    predicted: torch.Tensor, actual: torch.Tensor
) -> tuple[float, dict]:
    """Pick the abstain margin maximising the held-out objective gain.

    ``predicted`` is ``[N, K]`` scaled scores including the abstain column at
    index 0; ``actual`` is ``[N, K]`` raw objective improvements with the same
    column layout.  The threshold acts on the scaled score scale.
    """
    best_score, best_index = predicted.max(dim=1)
    thresholds = sorted({0.0, *[float(v) for v in best_score], float(best_score.max()) + 1.0})
    best_gain = -float("inf")
    best_margin = thresholds[0]
    best_stats = {}
    for margin in thresholds:
        chosen = torch.where(
            best_score > margin, best_index, torch.zeros_like(best_index)
        )
        gain = float(actual.gather(1, chosen[:, None]).mean())
        abstain = float((chosen == 0).float().mean())
        stats = {
            "margin": margin,
            "mean_gain": round(gain, 6),
            "abstain_fraction": round(abstain, 4),
        }
        if gain > best_gain + 1e-12 or (
            abs(gain - best_gain) <= 1e-12 and abstain > best_stats.get("abstain_fraction", 0.0)
        ):
            best_gain = gain
            best_margin = margin
            best_stats = stats
    return best_margin, best_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--labels", default="")
    parser.add_argument("--stage", choices=("labels", "fit", "all"), default="all")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--memory-appearance", default="lowpass4")
    parser.add_argument(
        "--guide-schedule", choices=("budget", "constant"), default="budget"
    )
    parser.add_argument("--sigma-stop", type=float, default=-1.0)
    parser.add_argument(
        "--strengths",
        default="0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
        help="nonzero memory candidates; 0 (abstain) is always included",
    )
    parser.add_argument("--objective", choices=OBJECTIVES, default="psnr")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--grid", default="4,6")
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--head-epochs", type=int, default=100)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--head-weight-decay", type=float, default=0.01)
    parser.add_argument("--delta-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=1e-3)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--resume-labels", type=int, default=1)
    parser.add_argument("--decode-batch", type=int, default=4)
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
    torch.set_num_threads(1)
    with open(args.pairs, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload["records"]
    if args.max_pairs:
        records = records[: args.max_pairs]
    if not records:
        raise ValueError("no pairs to train on")
    strengths = [float(value) for value in args.strengths.split(",") if value]
    if any(value <= 0 or value >= 1 for value in strengths):
        raise ValueError("strengths must lie in (0, 1)")
    grid_values = [0.0] + strengths
    patch_grid = tuple(int(value) for value in args.grid.split(","))
    labels_path = args.labels or os.path.join(args.out, "labels.jsonl")
    log(
        f"pairs={len(records)} places={len({r['place'] for r in records})} "
        f"candidates={len(grid_values)} objective={args.objective}"
    )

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
        lpips_metric = LpipsMetric(net="alex", device=str(device))
        done = (
            read_labels(labels_path, strengths) if args.resume_labels else {}
        )
        if done:
            log(f"resume: {len(done)} pairs already labelled")
        handle = open(labels_path, "a" if done else "w", encoding="utf-8")
        started = time.time()
        processed = 0
        for index, record in enumerate(records):
            if index in done:
                continue
            memory = load_latent(record["memory"]["path"], device)
            real = load_latent(record["target"]["path"], device)
            if memory.shape != real.shape:
                log(f"skip {record['target']['token']}: shape mismatch")
                continue
            first_frame = real[:, :, 0:1]
            memory_inj = prepare_memory(
                memory,
                first_frame,
                anchor=bool(args.anchor),
                appearance=args.memory_appearance,
            )
            noise = torch.randn(
                real.shape,
                generator=torch.Generator(device=device).manual_seed(args.seed + index),
                device=device,
                dtype=torch.float32,
            ).to(real.dtype)
            ctx, ctx_mask = sample_context(record)
            with torch.no_grad():
                base = denoise_video(
                    model,
                    noise.clone(),
                    1.0,
                    args.rollout_steps,
                    ctx,
                    ctx_mask,
                    first_frame,
                )
                latents = [base]
                for strength in strengths:
                    latents.append(
                        denoise_with_memory(
                            model,
                            memory_inj,
                            noise,
                            first_frame,
                            strength,
                            args.rollout_steps,
                            ctx,
                            ctx_mask,
                            schedule=args.guide_schedule,
                            sigma_stop=args.sigma_stop,
                        )
                    )
                stacked = torch.cat(latents, dim=0)
                real_frames = decode_chunks(model, real, args.decode_batch)
                metrics = decoded_metrics(
                    model,
                    stacked,
                    real_frames,
                    lpips_metric,
                    args.decode_batch,
                )
                latent_errors = [normalized_error(lat, real) for lat in latents]
                diff = memory_inj[:, :, 1:].float() - base[:, :, 1:].float()
                target = real[:, :, 1:].float() - base[:, :, 1:].float()
                denominator = diff.pow(2).sum().clamp_min(1e-8)
                lambda_linear = float(
                    torch.clamp((target * diff).sum() / denominator, 0.0, 1.0)
                )
            base_entry = {
                "latent": latent_errors[0],
                "psnr": float(metrics["psnr"][0]),
                "lpips": float(metrics["lpips"][0]),
            }
            runs = []
            improvements = {"psnr": [], "lpips": [], "latent": []}
            for position, strength in enumerate(strengths):
                row = {
                    "strength": strength,
                    "latent": latent_errors[position + 1],
                    "psnr": float(metrics["psnr"][position + 1]),
                    "lpips": float(metrics["lpips"][position + 1]),
                }
                runs.append(row)
                improvements["psnr"].append(row["psnr"] - base_entry["psnr"])
                improvements["lpips"].append(base_entry["lpips"] - row["lpips"])
                improvements["latent"].append(base_entry["latent"] - row["latent"])
            entry = {
                "index": index,
                "token": record["target"]["token"],
                "place": record["place"],
                "strengths": strengths,
                "base": base_entry,
                "runs": runs,
                "improvement_psnr": improvements["psnr"],
                "improvement_lpips": improvements["lpips"],
                "improvement_latent": improvements["latent"],
                "lambda_linear": lambda_linear,
            }
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
            processed += 1
            if processed % args.log_every == 0:
                log(
                    f"labels {len(done) + processed}/{len(records)} "
                    f"{time.time() - started:.0f}s"
                )
        handle.close()
        log(f"labels -> {labels_path}")

    if args.stage == "labels":
        return

    # ------------------------------------------------------------ gate fitting
    entries_by_index = read_labels(labels_path, strengths)
    matched = [
        (records[index], entry)
        for index, entry in sorted(entries_by_index.items())
        if index < len(records)
    ]
    if not matched:
        raise ValueError("no labels matched the pairs")
    places = sorted({str(record["place"]) for record, _ in matched})
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(places))
    n_val = int(round(len(places) * args.val_fraction)) if args.val_fraction > 0 else 0
    if args.val_fraction > 0 and n_val == 0 and len(places) > 1:
        n_val = 1
    n_val = min(n_val, max(len(places) - 1, 0))
    val_places = {places[int(position)] for position in order[:n_val]}
    train_pairs = [
        (record, entry) for record, entry in matched if str(record["place"]) not in val_places
    ]
    val_pairs = [
        (record, entry) for record, entry in matched if str(record["place"]) in val_places
    ]
    if not train_pairs:
        raise ValueError("train split is empty")
    feature_names = list(payload["feature_names"])
    train_features = torch.tensor(
        [record["features"] for record, _ in train_pairs], dtype=torch.float32
    )
    val_features = torch.tensor(
        [record["features"] for record, _ in val_pairs], dtype=torch.float32
    )
    gate = PolicyGate(
        n_features=len(feature_names),
        hidden=args.hidden,
        strengths=grid_values,
        rank=args.rank,
        grid=patch_grid,
        channels=args.channels,
    )
    gate.fit_feature_stats(train_features)
    gate.objective_scale.fill_(1.0)
    train_target = objective_targets([entry for _, entry in train_pairs], args.objective)
    scale = float(train_target.std().clamp_min(1e-4))
    gate.objective_scale.fill_(scale)
    train_target_scaled = train_target / scale
    log(
        f"fit pairs train={len(train_pairs)} val={len(val_pairs)} "
        f"places train={len(places) - len(val_places)} val={len(val_places)} "
        f"target_scale={scale:.5f}"
    )
    head_parameters = list(gate.trunk.parameters()) + list(gate.improvement_head.parameters())
    optimizer = torch.optim.AdamW(
        head_parameters, lr=args.head_lr, weight_decay=args.head_weight_decay
    )
    history = []
    for epoch in range(args.head_epochs):
        predicted = gate.improvement(train_features)
        loss = F.smooth_l1_loss(predicted, train_target_scaled, beta=1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0 or epoch == 0:
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": round(float(loss.detach()), 5),
                }
            )
            log(json.dumps(history[-1]))
    with torch.no_grad():
        train_predicted = gate.improvement(train_features)
        if val_features.numel():
            val_predicted = gate.improvement(val_features)
        else:
            val_predicted = torch.zeros((0, len(strengths)))
    calibration = {}
    if len(val_pairs):
        predicted_scores = torch.cat(
            [torch.zeros(len(val_pairs), 1), val_predicted], dim=1
        )
        actual_target = objective_targets([entry for _, entry in val_pairs], args.objective)
        actual_scores = torch.cat([torch.zeros(len(val_pairs), 1), actual_target], dim=1)
        margin, best_stats = choose_margin(predicted_scores, actual_scores)
        gate.abstain_margin.fill_(margin)
        calibration = {
            "margin": round(float(margin), 6),
            "val_mean_gain_raw": round(float(best_stats["mean_gain"]), 6),
            "val_abstain_fraction": float(best_stats["abstain_fraction"]),
        }
        log(json.dumps(calibration))
    else:
        gate.abstain_margin.zero_()

    def policy_diagnostics(features_t: torch.Tensor, pairs: list) -> dict:
        if not pairs:
            return {}
        with torch.no_grad():
            out = gate(features_t)
        selected = out["strength"].numpy()
        abstain = (selected == 0.0).astype(float)
        linear = np.asarray([entry["lambda_linear"] for _, entry in pairs], dtype=np.float64)
        correlation = (
            float(np.corrcoef(selected, linear)[0, 1])
            if selected.std() > 0 and linear.std() > 0
            else 0.0
        )
        return {
            "strength_mean": round(float(selected.mean()), 4),
            "strength_std": round(float(selected.std()), 4),
            "strength_min": round(float(selected.min()), 4),
            "strength_max": round(float(selected.max()), 4),
            "abstain_fraction": round(float(abstain.mean()), 4),
            "corr_with_lambda_linear": round(correlation, 4),
        }

    train_diag = policy_diagnostics(train_features, train_pairs)
    val_diag = policy_diagnostics(val_features, val_pairs)
    arch = {
        "hidden": args.hidden,
        "rank": args.rank,
        "grid": list(patch_grid),
        "channels": args.channels,
    }
    checkpoint_payload = {
        "state_dict": gate.state_dict(),
        "feature_names": feature_names,
        "strengths": grid_values,
        "arch": arch,
        "objective": args.objective,
        "config": vars(args),
        "history": history,
        "calibration": calibration,
    }
    torch.save(checkpoint_payload, os.path.join(args.out, "gate.pt"))
    log(
        "saved gate.pt "
        + json.dumps(
            {
                "train": train_diag,
                "val": val_diag,
                "calibration": calibration,
            }
        )
    )

    # ------------------------------------------------------------ delta training
    if args.delta_epochs > 0:
        load_model()
        gate = gate.to(device)
        for parameter in list(gate.trunk.parameters()) + list(
            gate.improvement_head.parameters()
        ):
            parameter.requires_grad_(False)
        delta_parameters = [p for p in gate.parameters() if p.requires_grad]
        optimizer_delta = torch.optim.AdamW(
            delta_parameters, lr=args.lr, weight_decay=args.weight_decay
        )
        features_device = torch.tensor(
            [record["features"] for record, _ in matched], dtype=torch.float32, device=device
        )
        rng_delta = np.random.default_rng(args.seed)
        for epoch in range(args.delta_epochs):
            order_delta = rng_delta.permutation(len(matched))
            running = {"loss": 0.0, "rec": 0.0, "reg": 0.0, "strength": 0.0}
            start = time.time()
            for step, matched_index in enumerate(order_delta):
                record = matched[matched_index][0]
                memory = load_latent(record["memory"]["path"], device)
                real = load_latent(record["target"]["path"], device)
                first_frame = real[:, :, 0:1]
                memory = prepare_memory(
                    memory,
                    first_frame,
                    anchor=bool(args.anchor),
                    appearance=args.memory_appearance,
                )
                noise = torch.randn(
                    real.shape,
                    generator=torch.Generator(device=device).manual_seed(
                        args.seed + int(matched_index)
                    ),
                    device=device,
                    dtype=torch.float32,
                ).to(real.dtype)
                ctx, ctx_mask = sample_context(record)
                out = gate(
                    features_device[matched_index : matched_index + 1],
                    latent_shape=memory.shape[1:],
                )
                rollout = denoise_with_memory(
                    model,
                    memory,
                    noise,
                    first_frame,
                    out["strength"].detach(),
                    args.rollout_steps,
                    ctx,
                    ctx_mask,
                    schedule=args.guide_schedule,
                    sigma_stop=args.sigma_stop,
                    delta=out["delta"],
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
                        f"delta epoch {epoch + 1} {count}/{len(order_delta)} "
                        f"loss={running['loss'] / count:.4f} "
                        f"rec={running['rec'] / count:.4f} "
                        f"reg={running['reg'] / count:.5f} "
                        f"lambda={running['strength'] / count:.3f}"
                    )
            count = max(len(order_delta), 1)
            history.append(
                {
                    "epoch": "delta",
                    "loss": round(running["loss"] / count, 5),
                    "rec": round(running["rec"] / count, 5),
                    "reg": round(running["reg"] / count, 5),
                    "seconds": round(time.time() - start, 1),
                }
            )
            checkpoint_payload["state_dict"] = gate.state_dict()
            checkpoint_payload["history"] = history
            torch.save(checkpoint_payload, os.path.join(args.out, "gate.pt"))
            log(json.dumps(history[-1]))

    summary = {
        "pairs": len(matched),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "parameters": int(sum(p.numel() for p in gate.parameters())),
        "objective": args.objective,
        "target_scale": round(scale, 6),
        "strengths": grid_values,
        "train": train_diag,
        "val": val_diag,
        "calibration": calibration,
        "history": history,
        "config": vars(args),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps({k: summary[k] for k in ("pairs", "objective", "train", "val")}))


if __name__ == "__main__":
    main()
