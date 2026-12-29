"""Trainval validation for HiMeFlow (diagnostics and optional official PDM)."""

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
from memwam.experiments.provenance import save_json
from memwam.memflow.action.himeflow import (
    CONTROL_DIM,
    HORIZON,
    HiMeFlow,
    decode_control_torch,
    inverse_control_numpy,
    retrieve_episode_torch,
    sample_control_residual,
)
from memwam.memflow.action.memory_dataset import (
    load_baseline_norm,
    load_packed_trainval,
    load_pdm_base_labels,
    physical_trajectory_errors,
    reorder_rows,
    scene_numeric_arrays,
)
from memwam.memflow.action_utils import (
    denormalize_action_poses,
    normalize_action_poses,
)

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def gate_scores(retrieval_stats: np.ndarray, gate_metric: str) -> np.ndarray:
    if gate_metric == "top1":
        return retrieval_stats[:, 0]
    if gate_metric == "weighted":
        return retrieval_stats[:, 1]
    if gate_metric == "margin":
        return retrieval_stats[:, 2]
    if gate_metric == "top1_minus_dispersion":
        return retrieval_stats[:, 0] - retrieval_stats[:, 3]
    raise ValueError(f"unknown gate metric: {gate_metric}")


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
        index for index, token in enumerate(tokens) if token not in cache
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
                log(
                    f"scored={min(offset + len(batch), len(pending))}"
                    f"/{len(pending)} elapsed={time.time() - started:.0f}s"
                )
    return cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint", default="outputs/memflow/himeflow/checkpoint_last.pt"
    )
    parser.add_argument(
        "--memory_bank", default="outputs/memflow/himeflow/memory_bank.npz"
    )
    parser.add_argument("--packed_cache", default="outputs/memflow/packed_cache")
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--route_bev", default="outputs/memflow/route_bev_trainval.npz"
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--pdm_labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument(
        "--visual_features",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument(
        "--agent_tokens",
        default="outputs/memflow/himeflow/agent_trainval.npz",
    )
    parser.add_argument("--out", default="outputs/evaluation/val_himeflow")
    parser.add_argument("--init_t0", type=float, default=0.5)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--residual_scale", type=float, default=0.6)
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score_pdm", type=int, default=0)
    parser.add_argument(
        "--ablation_modes",
        default="real",
        help="comma-separated memory branch modes: real, shuffle_all, "
        "shuffle_prior, zero_tokens, zero_prior, no_memory, no_memory_t0_1",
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
    parser.add_argument("--split", default="trainval")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "memory_bank",
        "packed_cache",
        "candidates",
        "route_bev",
        "val_mask",
        "baseline",
        "pdm_labels",
        "visual_features",
        "agent_tokens",
        "out",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    log(f"device={device}")
    raw = load_packed_trainval(
        args.packed_cache, args.candidates, args.route_bev, args.val_mask
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(name) for name in raw["logs"]]
    val_flags = np.asarray(raw["val_flags"], dtype=bool)
    route_bev = np.asarray(raw["route_bev"], dtype=np.float32)
    proprio = np.asarray(raw["proprio"], dtype=np.float32)
    history = np.asarray(raw["history"], dtype=np.float32)
    initial_speed = np.maximum(
        np.linalg.norm(proprio[:, :2], axis=1), 2.0
    ).astype(np.float32)
    visual_payload = np.load(args.visual_features, allow_pickle=True)
    visual_tokens = [
        str(token) for token in visual_payload["tokens"].tolist()
    ]
    visual_rows = reorder_rows(visual_tokens, tokens)
    visual_features = np.asarray(
        visual_payload["features"][visual_rows], dtype=np.float16
    )
    del visual_payload
    agent_payload = np.load(args.agent_tokens, allow_pickle=True)
    agent_tokens = [
        str(token) for token in agent_payload["tokens"].tolist()
    ]
    agent_rows = reorder_rows(agent_tokens, tokens)
    agent_features = np.asarray(
        agent_payload["agent_features"][agent_rows], dtype=np.float32
    )
    agent_mask = np.asarray(agent_payload["agent_mask"][agent_rows], dtype=bool)
    del agent_payload
    baseline = load_baseline_norm(args.baseline)
    pdm_base = load_pdm_base_labels(args.pdm_labels)
    baseline_norm = np.zeros_like(raw["target_norm"], dtype=np.float32)
    has_baseline = np.zeros(len(tokens), dtype=bool)
    finite_pdm = np.zeros(len(tokens), dtype=bool)
    for row, token in enumerate(tokens):
        source = baseline["index"].get(token)
        if source is not None:
            baseline_norm[row] = baseline["baseline_norm"][source]
            has_baseline[row] = True
        pdm_source = pdm_base["index"].get(token)
        if pdm_source is not None and np.isfinite(
            pdm_base["metrics"]["pdms"][pdm_source]
        ):
            finite_pdm[row] = True
    usable_rows = np.flatnonzero(has_baseline & finite_pdm)
    val_rows = usable_rows[val_flags[usable_rows]]
    target_phys = denormalize_action_poses(
        np.asarray(raw["target_norm"], dtype=np.float32)
    )
    base_phys = denormalize_action_poses(baseline_norm)
    base_control = inverse_control_numpy(base_phys)
    model = HiMeFlow.load(args.checkpoint, device)
    bank_payload = np.load(args.memory_bank, allow_pickle=True)
    bank_keys_np = np.asarray(bank_payload["keys"], dtype=np.float32)
    bank_values_np = np.asarray(bank_payload["values"], dtype=np.float32)
    bank_keys = torch.from_numpy(bank_keys_np).to(device)
    bank_values = torch.from_numpy(bank_values_np).to(device)
    modes = [
        item.strip()
        for item in str(args.ablation_modes).split(",")
        if item.strip()
    ]
    if not modes:
        modes = ["real"]
    valid_modes = {
        "real",
        "shuffle_all",
        "shuffle_prior",
        "zero_tokens",
        "zero_prior",
        "no_memory",
        "no_memory_t0_1",
    }
    for mode in modes:
        if mode not in valid_modes:
            raise ValueError(f"unknown ablation mode: {mode}")
    target_norm_val = np.asarray(raw["target_norm"], dtype=np.float32)[val_rows]
    target_phys_val = target_phys[val_rows]
    base_phys_val = base_phys[val_rows]
    all_pred_phys = {}
    prior_phys = None
    retrieval_stats = None
    gate_mask = None
    base_diagnostics = physical_trajectory_errors(
        baseline_norm[val_rows], target_norm_val
    )
    with torch.no_grad():
        for mode_index, mode in enumerate(modes):
            predictions = []
            priors = []
            stats_all = []
            for offset in range(0, len(val_rows), int(args.batch_size)):
                rows = val_rows[offset : offset + int(args.batch_size)]
                scene = model.encode_scene(
                    torch.from_numpy(route_bev[rows]).to(device),
                    torch.from_numpy(proprio[rows]).to(device),
                    torch.from_numpy(history[rows]).to(device),
                    torch.from_numpy(agent_features[rows]).to(device),
                    torch.from_numpy(agent_mask[rows]).to(device),
                    torch.from_numpy(
                        visual_features[rows].astype(np.float32)
                    ).to(device),
                )
                base_ctrl = torch.from_numpy(
                    base_control[rows].reshape(
                        len(rows), HORIZON * CONTROL_DIM
                    )
                ).to(device)
                initial_speed_batch = torch.from_numpy(
                    initial_speed[rows]
                ).to(device)
                retrieval = retrieve_episode_torch(
                    scene["memory_query"],
                    bank_keys,
                    bank_values,
                    base_control=base_ctrl,
                    initial_speed=initial_speed_batch,
                    top_k=int(args.retrieval_top_k),
                    temperature=float(args.retrieval_temperature),
                )
                memory_tokens = retrieval["memory_tokens"].clone()
                memory_prior = model.memory_prior(memory_tokens)
                diagnostic_prior = memory_prior.clone()
                init_t0 = float(args.init_t0)
                if mode in ("shuffle_all", "shuffle_prior"):
                    torch.manual_seed(
                        int(args.seed) + 7919 * mode_index + offset
                    )
                    permutation = torch.randperm(
                        len(rows), device=device
                    )
                    if mode == "shuffle_all":
                        memory_tokens = memory_tokens[permutation]
                        memory_prior = model.memory_prior(
                            memory_tokens
                        )
                    else:
                        memory_prior = memory_prior[permutation]
                elif mode == "zero_tokens":
                    memory_tokens.zero_()
                elif mode == "zero_prior":
                    memory_prior.zero_()
                elif mode in ("no_memory", "no_memory_t0_1"):
                    memory_tokens.zero_()
                    memory_prior.zero_()
                    if mode == "no_memory_t0_1":
                        init_t0 = 1.0
                residuals = []
                for sample_index in range(max(int(args.samples), 1)):
                    torch.manual_seed(
                        int(args.seed) + 1009 * sample_index
                    )
                    sampled = sample_control_residual(
                        model,
                        scene,
                        memory_tokens,
                        memory_prior,
                        base_ctrl,
                        steps=int(args.sample_steps),
                        init_t0=init_t0,
                        residual_scale=float(args.residual_scale),
                        noise=torch.randn(
                            len(rows),
                            HORIZON,
                            CONTROL_DIM,
                            device=device,
                        ),
                        mode_noise=torch.randn(
                            len(rows),
                            int(model.mode_dim),
                            device=device,
                        ),
                    )
                    residuals.append(sampled["residual"])
                averaged = torch.stack(residuals, dim=0).mean(dim=0)
                control = (
                    base_ctrl.reshape(len(rows), HORIZON, CONTROL_DIM)
                    + averaged
                )
                predicted = decode_control_torch(control)
                prior_control = (
                    base_ctrl.reshape(len(rows), HORIZON, CONTROL_DIM)
                    + diagnostic_prior.reshape(
                        len(rows), HORIZON, CONTROL_DIM
                    )
                )
                prior_pose = decode_control_torch(prior_control)
                predictions.append(predicted.cpu().numpy())
                priors.append(prior_pose.cpu().numpy())
                stats_all.append(
                    retrieval["retrieval_stats"].cpu().numpy()
                )
            pred_phys_mode = np.concatenate(predictions, axis=0)
            all_pred_phys[mode] = pred_phys_mode
            if mode == "real" or prior_phys is None:
                prior_phys = np.concatenate(priors, axis=0)
                retrieval_stats = np.concatenate(stats_all, axis=0)
                if mode == "real":
                    gate = gate_scores(
                        retrieval_stats, str(args.gate_metric)
                    )
                    gate_mask = gate >= float(
                        np.quantile(gate, 0.9)
                    )
        del bank_keys, bank_values
    main_mode = "real" if "real" in all_pred_phys else modes[0]
    pred_phys = all_pred_phys[main_mode]
    diagnostics = {
        "base": base_diagnostics,
        "prior": physical_trajectory_errors(
            normalize_action_poses(prior_phys), target_norm_val
        ),
        "generated": physical_trajectory_errors(
            normalize_action_poses(pred_phys), target_norm_val
        ),
    }
    ablation = {
        "base": base_diagnostics,
        "prior": diagnostics["prior"],
        "modes": {},
    }
    for mode in modes:
        mode_pred = all_pred_phys[mode]
        overall = physical_trajectory_errors(
            normalize_action_poses(mode_pred), target_norm_val
        )
        high_conf = (
            physical_trajectory_errors(
                normalize_action_poses(mode_pred[gate_mask]),
                target_norm_val[gate_mask],
            )
            if gate_mask is not None and bool(gate_mask.any())
            else overall
        )
        ablation["modes"][mode] = {
            "overall": overall,
            "high_conf_top10": high_conf,
        }
        delta_overall = mode_pred - base_phys_val
        log(
            f"ablation={mode} overall_ade={overall['ade']:.4f} "
            f"fde={overall['fde']:.4f} "
            f"top10_ade={high_conf['ade']:.4f} "
            f"mean_l2_diff_vs_base={float(np.linalg.norm(delta_overall, axis=-1).mean()):.4f}"
        )
    log(
        f"val tokens={len(val_rows)} base_ade={diagnostics['base']['ade']:.4f} "
        f"prior_ade={diagnostics['prior']['ade']:.4f} "
        f"gen_ade={diagnostics['generated']['ade']:.4f}"
    )
    summary = {
        "diagnostics": diagnostics,
        "ablation": ablation,
        "ablation_modes": modes,
        "init_t0": float(args.init_t0),
        "sample_steps": int(args.sample_steps),
        "samples": int(args.samples),
        "residual_scale": float(args.residual_scale),
    }
    if len(modes) == 1:
        np.savez(
            os.path.join(args.out, "validation_predictions.npz"),
            tokens=np.asarray([tokens[row] for row in val_rows]),
            logs=np.asarray([logs[row] for row in val_rows]),
            pred_phys=pred_phys,
            base_phys=base_phys_val,
            prior_phys=prior_phys,
            target_phys=target_phys_val,
            retrieval_stats=retrieval_stats,
        )
    if bool(int(args.score_pdm)):
        val_tokens = [tokens[row] for row in val_rows]
        val_logs = [logs[row] for row in val_rows]
        generated_rows = score_generated(
            val_tokens, val_logs, pred_phys, args.out, args
        )
        base_metrics = {
            key: np.asarray(
                [
                    pdm_base["metrics"][key][pdm_base["index"][token]]
                    for token in val_tokens
                ],
                dtype=np.float64,
            )
            for key in ACTION_KEYS
        }
        gate = gate_scores(retrieval_stats, str(args.gate_metric))
        thresholds = sorted(
            {
                float(np.quantile(gate, q))
                for q in np.linspace(0.05, 0.95, 19)
            }
            | {float(gate.min()), float(gate.max())}
        )
        grid = []
        for threshold in thresholds:
            applied = gate >= threshold
            if int(applied.sum()) < int(args.min_applied):
                continue
            metrics = paired_summary(
                base_metrics, generated_rows, val_tokens, applied
            )
            pdms = metrics["paired"]["pdms"]
            safety = metrics["safety_degrade"]
            grid.append(
                {
                    "gate_metric": str(args.gate_metric),
                    "threshold": round(float(threshold), 6),
                    "applied": int(applied.sum()),
                    "pdms_delta": float(pdms["delta"]),
                    "pdms_se": float(pdms["se"]),
                    "wins": int(pdms["wins"]),
                    "losses": int(pdms["losses"]),
                    "nc_losses": int(safety["nc"]),
                    "dac_losses": int(safety["dac"]),
                    "ttc_losses": int(safety["ttc"]),
                }
            )
        grid.sort(key=lambda item: item["pdms_delta"], reverse=True)
        feasible = [
            item
            for item in grid
            if item["nc_losses"] <= int(args.max_nc_losses)
            and item["dac_losses"] <= int(args.max_dac_losses)
            and item["ttc_losses"] <= int(args.max_ttc_losses)
        ]
        best = feasible[0] if feasible else (grid[0] if grid else None)
        summary["gate_metric"] = str(args.gate_metric)
        summary["grid_top"] = grid[:20]
        summary["best"] = best
        if best is not None:
            applied = gate >= float(best["threshold"])
            summary["selected"] = paired_summary(
                base_metrics, generated_rows, val_tokens, applied
            )
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
