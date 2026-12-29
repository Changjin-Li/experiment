"""Official trainval validation for the MAM-Flow action generator."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.device import (
    assert_model_on_device,
    describe_device,
    resolve_device,
)
from memwam.experiments.provenance import save_json
from memwam.memflow.action.mam_flow import MAMFlowGenerator, sample_mam_flow
from memwam.memflow.action.memory_dataset import (
    load_pdm_base_labels,
    physical_trajectory_errors,
)
from memwam.memflow.action_utils import denormalize_action_poses

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def gate_scores(
    retrieval_stats: np.ndarray, gate_metric: str
) -> np.ndarray:
    if gate_metric == "top1":
        return retrieval_stats[:, 0]
    if gate_metric == "weighted":
        return retrieval_stats[:, 1]
    if gate_metric == "margin":
        return retrieval_stats[:, 2]
    if gate_metric == "top1_minus_dispersion":
        return retrieval_stats[:, 0] - retrieval_stats[:, 3]
    raise ValueError(f"unknown gate metric: {gate_metric}")


def generate_residual(
    model: MAMFlowGenerator,
    context: torch.Tensor,
    memory: torch.Tensor,
    prior: torch.Tensor,
    *,
    samples: int,
    init_t0: float,
    sample_steps: int,
    seed: int,
    output_mode: str,
    residual_scale: float,
) -> torch.Tensor:
    residuals = []
    for index in range(max(int(samples), 1)):
        torch.manual_seed(int(seed) + 1009 * index)
        noise = torch.randn_like(prior)
        sampled = sample_mam_flow(
            model,
            context,
            memory,
            prior,
            steps=int(sample_steps),
            init_t0=float(init_t0),
            residual_scale=float(residual_scale),
            noise=noise,
        )
        residuals.append(sampled[f"residual_{output_mode}"])
    return torch.stack(residuals, dim=0).mean(dim=0)


def score_generated(
    tokens: list[str],
    logs: list[str],
    poses: np.ndarray,
    out_dir: str,
    args,
) -> dict[str, dict]:
    rows_path = os.path.join(out_dir, "generated_rows.jsonl")
    cache = {}
    if os.path.isfile(rows_path):
        for line in open(rows_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                cache[str(row["token"])] = row
        log(f"resume generated rows={len(cache)}")
    pending = [
        index
        for index, token in enumerate(tokens)
        if token not in cache
    ]
    log(f"score pending={len(pending)}/{len(tokens)} workers={args.workers}")
    started = time.time()
    batch_size = max(int(args.score_batch), 1)
    if pending:
        with PdmPool(args.split, workers=int(args.workers)) as pool:
            for offset in range(0, len(pending), batch_size):
                batch = pending[offset : offset + batch_size]
                items = [
                    (logs[index], tokens[index], None, poses[index])
                    for index in batch
                ]
                results = pool.score(items)
                with open(rows_path, "a", encoding="utf-8") as handle:
                    for index, result in zip(batch, results):
                        row = {"token": tokens[index], "log": logs[index]}
                        row.update(
                            {
                                key: float(result[key])
                                for key in ACTION_KEYS
                                if key in result
                            }
                        )
                        cache[tokens[index]] = row
                        handle.write(json.dumps(row) + "\n")
                if (offset + len(batch)) % max(batch_size * 4, 1) == 0 or (
                    offset + len(batch) >= len(pending)
                ):
                    log(
                        f"scored={min(offset + len(batch), len(pending))}"
                        f"/{len(pending)} elapsed={time.time() - started:.0f}s"
                    )
    return cache


def paired_summary(
    base_metrics: dict[str, np.ndarray],
    new_rows: dict[str, dict],
    tokens: list[str],
    applied: np.ndarray,
) -> dict:
    summary = {"cases": len(tokens), "applied": int(applied.sum()), "paired": {}}
    for key in ACTION_KEYS:
        base = np.asarray(base_metrics[key], dtype=np.float64)
        new = np.asarray(
            [float(new_rows[token][key]) for token in tokens],
            dtype=np.float64,
        )
        new = np.where(applied, new, base)
        delta = new - base
        summary["paired"][key] = {
            "base": round(float(np.mean(base)), 5),
            "new": round(float(np.mean(new)), 5),
            "delta": round(float(np.mean(delta)), 6),
            "se": round(
                float(np.std(delta, ddof=1) / np.sqrt(len(delta))), 6
            )
            if len(delta) > 1
            else 0.0,
            "wins": int((delta > 1e-9).sum()),
            "losses": int((delta < -1e-9).sum()),
        }
    summary["safety_degrade"] = {
        key: int(
            (
                np.asarray(
                    [float(new_rows[token][key]) for token in tokens],
                    dtype=np.float64,
                )
                - np.asarray(base_metrics[key], dtype=np.float64)
                < -1e-9
            )[applied].sum()
        )
        for key in ("nc", "dac", "ttc")
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--generator_checkpoint",
        default="outputs/memflow/mam_flow/checkpoint_last.pt",
    )
    parser.add_argument(
        "--features",
        default="outputs/memflow/mam_flow/trainval_generator_features.npz",
    )
    parser.add_argument(
        "--pdm_labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument("--out", default="outputs/evaluation/val_mam_flow")
    parser.add_argument("--init_t0", type=float, default=0.5)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--residual_scale", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output_mode", choices=("flow", "x0"), default="flow"
    )
    parser.add_argument(
        "--gate_metric",
        choices=("top1", "weighted", "margin", "top1_minus_dispersion"),
        default="weighted",
    )
    parser.add_argument("--min_applied", type=int, default=20)
    parser.add_argument("--max_nc_losses", type=int, default=0)
    parser.add_argument("--max_dac_losses", type=int, default=0)
    parser.add_argument("--max_ttc_losses", type=int, default=0)
    parser.add_argument("--score_batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "generator_checkpoint",
        "features",
        "pdm_labels",
        "out",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    device = resolve_device(args.device)
    log(f"device={describe_device(device)}")
    payload = np.load(args.features, allow_pickle=True)
    tokens = [str(token) for token in payload["tokens"].tolist()]
    logs = [str(log_name) for log_name in payload["logs"].tolist()]
    val_flags = np.asarray(payload["val_flags"], dtype=bool)
    val_rows = np.flatnonzero(val_flags)
    tokens = [tokens[row] for row in val_rows]
    logs = [logs[row] for row in val_rows]
    context = torch.from_numpy(
        np.asarray(payload["context"], dtype=np.float32)[val_rows]
    ).to(device)
    memory = torch.from_numpy(
        np.asarray(payload["memory_tokens"], dtype=np.float32)[val_rows]
    ).to(device)
    prior = torch.from_numpy(
        np.asarray(payload["prior_resid"], dtype=np.float32)[val_rows]
    ).reshape(len(val_rows), -1).to(device)
    base_norm = np.asarray(payload["base_norm"], dtype=np.float32)[val_rows]
    target_norm = np.asarray(payload["target_norm"], dtype=np.float32)[val_rows]
    prior_norm = np.asarray(payload["prior_norm"], dtype=np.float32)[val_rows]
    retrieval_stats = np.asarray(
        payload["retrieval_stats"], dtype=np.float32
    )[val_rows]
    model = MAMFlowGenerator.load(args.generator_checkpoint, device)
    assert_model_on_device(model, device)
    residual = generate_residual(
        model,
        context,
        memory,
        prior,
        samples=int(args.samples),
        init_t0=float(args.init_t0),
        sample_steps=int(args.sample_steps),
        seed=int(args.seed),
        output_mode=str(args.output_mode),
        residual_scale=float(args.residual_scale),
    )
    pred_norm = (
        np.asarray(base_norm, dtype=np.float32)
        + residual.cpu().numpy().reshape(len(val_rows), 8, 3)
    ).astype(np.float32)
    poses = denormalize_action_poses(pred_norm).astype(np.float32)
    diagnostics = {
        "base": physical_trajectory_errors(base_norm, target_norm),
        "prior": physical_trajectory_errors(prior_norm, target_norm),
        "generated": physical_trajectory_errors(pred_norm, target_norm),
    }
    log(
        f"val tokens={len(tokens)} base_ade={diagnostics['base']['ade']:.4f} "
        f"prior_ade={diagnostics['prior']['ade']:.4f} "
        f"gen_ade={diagnostics['generated']['ade']:.4f}"
    )
    generated_rows = score_generated(tokens, logs, poses, args.out, args)
    pdm_base = load_pdm_base_labels(args.pdm_labels)
    base_metrics = {}
    for key in ACTION_KEYS:
        base_metrics[key] = np.asarray(
            [
                pdm_base["metrics"][key][pdm_base["index"][token]]
                for token in tokens
            ],
            dtype=np.float64,
        )
    gate = gate_scores(retrieval_stats, str(args.gate_metric))
    quantiles = np.linspace(0.05, 0.95, 19)
    thresholds = sorted(
        {float(np.quantile(gate, q)) for q in quantiles}
        | {float(gate.min()), float(gate.max())}
    )
    grid_results = []
    for threshold in thresholds:
        applied = gate >= threshold
        if int(applied.sum()) < int(args.min_applied):
            continue
        metrics = paired_summary(
            base_metrics, generated_rows, tokens, applied
        )
        pdms = metrics["paired"]["pdms"]
        safety = metrics["safety_degrade"]
        grid_results.append(
            {
                "gate_metric": str(args.gate_metric),
                "threshold": round(float(threshold), 6),
                "applied": int(applied.sum()),
                "pdms_delta": float(pdms["delta"]),
                "pdms_se": float(pdms["se"]),
                "pdms_wins": int(pdms["wins"]),
                "pdms_losses": int(pdms["losses"]),
                "nc_losses": int(safety["nc"]),
                "dac_losses": int(safety["dac"]),
                "ttc_losses": int(safety["ttc"]),
                "ep_delta": float(metrics["paired"]["ep"]["delta"]),
            }
        )
    grid_results.sort(key=lambda item: item["pdms_delta"], reverse=True)
    feasible = [
        item
        for item in grid_results
        if item["nc_losses"] <= int(args.max_nc_losses)
        and item["dac_losses"] <= int(args.max_dac_losses)
        and item["ttc_losses"] <= int(args.max_ttc_losses)
    ]
    best = feasible[0] if feasible else None
    if best is None and grid_results:
        best = grid_results[0]
    summary = {
        "diagnostics": diagnostics,
        "gate_metric": str(args.gate_metric),
        "grid_top": grid_results[:20],
        "best": best,
        "init_t0": float(args.init_t0),
        "sample_steps": int(args.sample_steps),
        "samples": int(args.samples),
        "residual_scale": float(args.residual_scale),
        "output_mode": str(args.output_mode),
    }
    if best is not None:
        applied = gate >= float(best["threshold"])
        summary["selected"] = paired_summary(
            base_metrics, generated_rows, tokens, applied
        )
        summary["selected"]["threshold"] = best["threshold"]
    save_json(
        os.path.join(args.out, "summary.json"),
        summary,
        config=vars(args),
    )
    log(json.dumps({"best": best, "diagnostics": diagnostics}, indent=1))


if __name__ == "__main__":
    main()
