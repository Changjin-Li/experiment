"""Evaluate the MAM-Flow action generator on full navtest."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.device import (
    assert_model_on_device,
    describe_device,
    resolve_device,
)
from memwam.experiments.provenance import save_json
from memwam.memflow.action.mam_flow import MAMFlowGenerator, sample_mam_flow
from memwam.memflow.action.memory_dataset import (
    build_generator_context,
    build_retrieval_prior,
    encode_scene_embeddings,
    load_aligner_with_stats,
    load_navtest,
    scene_numeric_arrays,
)
from memwam.memflow.action.scene_memory import retrieve_topk
from memwam.memflow.action_utils import denormalize_action_poses

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")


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
        sampled = sample_mam_flow(
            model,
            context,
            memory,
            prior,
            steps=int(sample_steps),
            init_t0=float(init_t0),
            residual_scale=float(residual_scale),
            noise=torch.randn_like(prior),
        )
        residuals.append(sampled[f"residual_{output_mode}"])
    return torch.stack(residuals, dim=0).mean(dim=0)


def load_rows_map(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["token"])] = row
    return rows


def paired_metrics(
    new_rows: list[dict], base_rows: list[dict]
) -> dict[str, dict[str, float | int]]:
    output = {}
    for key in ACTION_KEYS:
        deltas = np.asarray(
            [
                float(row[key]) - float(base[key])
                for row, base in zip(new_rows, base_rows)
            ],
            dtype=np.float64,
        )
        output[key] = {
            "new": round(
                float(np.mean([float(row[key]) for row in new_rows])), 5
            ),
            "base": round(
                float(np.mean([float(row[key]) for row in base_rows])), 5
            ),
            "delta": round(float(deltas.mean()), 6),
            "se": round(
                float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6
            )
            if len(deltas) > 1
            else 0.0,
            "wins": int((deltas > 1e-9).sum()),
            "losses": int((deltas < -1e-9).sum()),
        }
    return output


def link_baseline_actions(
    base_dir: str, pred_dir: str, active_tokens: set[str]
) -> int:
    os.makedirs(pred_dir, exist_ok=True)
    linked = 0
    for name in sorted(os.listdir(base_dir)):
        if not name.endswith(".npy"):
            continue
        token = name[:-4]
        if token in active_tokens:
            continue
        target = os.path.join(pred_dir, name)
        if os.path.exists(target):
            continue
        source = os.path.join(base_dir, name)
        if not os.path.isfile(source):
            continue
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        linked += 1
    return linked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--encoder_checkpoint",
        default="outputs/memflow/maneuver_memory/checkpoint_best.pt",
    )
    parser.add_argument(
        "--generator_checkpoint",
        default="outputs/memflow/mam_flow/checkpoint_last.pt",
    )
    parser.add_argument(
        "--memory_bank",
        default="outputs/memflow/maneuver_memory/memory_bank.npz",
    )
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/navtest_candidates.npz",
    )
    parser.add_argument(
        "--static_features",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--route_bev", default="outputs/memflow/route_bev_navtest.npz"
    )
    parser.add_argument(
        "--baseline_actions",
        default="outputs/official_eval/navtest/pred_actions",
    )
    parser.add_argument(
        "--baseline_rows",
        default="outputs/baseline/navtest_action/rows.jsonl",
    )
    parser.add_argument(
        "--out",
        default="outputs/evaluation/navtest_mam_flow",
    )
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--maneuver_similarity_weight", type=float, default=0.6)
    parser.add_argument("--route_similarity_weight", type=float, default=0.2)
    parser.add_argument("--interaction_similarity_weight", type=float, default=0.2)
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
    parser.add_argument("--gate_threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--link_baseline", type=int, default=1)
    parser.add_argument("--score_action", type=int, default=1)
    parser.add_argument("--score_workers", type=int, default=10)
    parser.add_argument("--score_batch", type=int, default=32)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "encoder_checkpoint",
        "generator_checkpoint",
        "memory_bank",
        "records",
        "candidates",
        "static_features",
        "route_bev",
        "baseline_actions",
        "baseline_rows",
        "out",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    device = resolve_device(args.device)
    log(f"device={describe_device(device)}")
    started = time.time()
    raw = load_navtest(
        args.records,
        args.candidates,
        args.static_features,
        args.route_bev,
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(log_name) for log_name in raw["logs"]]
    aligner, stats = load_aligner_with_stats(
        args.encoder_checkpoint, device
    )
    maneuver_num, interaction_num = scene_numeric_arrays(raw)
    embeddings = encode_scene_embeddings(
        aligner,
        maneuver_num,
        interaction_num,
        raw["route_bev"],
        stats,
        device=str(device),
    )
    bank_payload = np.load(args.memory_bank, allow_pickle=True)
    bank_val = np.asarray(bank_payload["val_flags"], dtype=bool)
    bank_indices = np.flatnonzero(~bank_val)
    bank_embeddings = {
        "maneuver": np.asarray(
            bank_payload["emb_maneuver"], dtype=np.float32
        )[bank_indices],
        "route": np.asarray(
            bank_payload["emb_route"], dtype=np.float32
        )[bank_indices],
        "interaction": np.asarray(
            bank_payload["emb_interaction"], dtype=np.float32
        )[bank_indices],
    }
    bank_residual = np.asarray(
        bank_payload["residual_norm"], dtype=np.float32
    )[bank_indices]
    bank_logs = [
        str(item) for item in bank_payload["logs"][bank_indices].tolist()
    ]
    retrieval = retrieve_topk(
        embeddings,
        bank_embeddings,
        weights=(
            float(args.maneuver_similarity_weight),
            float(args.route_similarity_weight),
            float(args.interaction_similarity_weight),
        ),
        top_k=int(args.retrieval_top_k),
        temperature=float(args.retrieval_temperature),
        query_logs=logs,
        bank_logs=bank_logs,
        device=str(device),
    )
    prior = build_retrieval_prior(
        retrieval,
        bank_residual,
        np.asarray(raw["anchor_norm"], dtype=np.float32),
        np.asarray(raw["base_norm"], dtype=np.float32),
    )
    context = build_generator_context(
        embeddings,
        maneuver_num,
        interaction_num,
        stats,
        np.asarray(raw["anchor_norm"], dtype=np.float32),
        np.asarray(raw["base_norm"], dtype=np.float32),
        prior["retrieval_stats"],
    )
    generator = MAMFlowGenerator.load(args.generator_checkpoint, device)
    assert_model_on_device(generator, device)
    generated = []
    batch_size = max(int(args.batch_size), 1)
    for offset in range(0, len(tokens), batch_size):
        end = min(offset + batch_size, len(tokens))
        residual = generate_residual(
            generator,
            torch.from_numpy(context[offset:end]).to(device),
            torch.from_numpy(
                prior["memory_tokens"][offset:end]
            ).to(device),
            torch.from_numpy(
                prior["prior_resid"][offset:end]
            ).reshape(end - offset, -1).to(device),
            samples=int(args.samples),
            init_t0=float(args.init_t0),
            sample_steps=int(args.sample_steps),
            seed=int(args.seed),
            output_mode=str(args.output_mode),
            residual_scale=float(args.residual_scale),
        )
        generated.append(residual.cpu().numpy())
    residual_array = np.concatenate(generated, axis=0).reshape(
        len(tokens), 8, 3
    )
    pred_norm = (
        np.asarray(raw["base_norm"], dtype=np.float32) + residual_array
    ).astype(np.float32)
    pred_phys = denormalize_action_poses(pred_norm).astype(np.float32)
    gate = gate_scores(prior["retrieval_stats"], str(args.gate_metric))
    applied = (gate >= float(args.gate_threshold)) & np.isfinite(
        pred_phys
    ).all(axis=(1, 2))
    base_phys = np.asarray(raw["base_phys"], dtype=np.float32)
    final_phys = np.where(
        applied[:, None, None], pred_phys, base_phys
    ).astype(np.float32)
    applied_tokens = [
        token for token, flag in zip(tokens, applied) if bool(flag)
    ]
    log(
        f"active={len(tokens)} applied={len(applied_tokens)} "
        f"gate_metric={args.gate_metric} threshold={args.gate_threshold}"
    )
    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)

    def save_prediction(item) -> None:
        token, array = item
        target = os.path.join(pred_dir, f"{token}.npy")
        temp = target + f".tmp{os.getpid()}.npy"
        np.save(temp, array)
        os.replace(temp, target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        list(
            executor.map(
                save_prediction,
                [
                    (token, final_phys[index])
                    for index, token in enumerate(tokens)
                ],
            )
        )
    active_set = set(tokens)
    linked = 0
    if bool(args.link_baseline):
        linked = link_baseline_actions(
            args.baseline_actions, pred_dir, active_set
        )
    import yaml

    filters_dir = os.path.join(args.out, "filters")
    os.makedirs(filters_dir, exist_ok=True)
    active_yaml = os.path.join(filters_dir, "active_tokens.yaml")
    score_order = sorted(
        [
            index
            for index in range(len(tokens))
            if bool(applied[index])
        ],
        key=lambda index: (logs[index], tokens[index]),
    )
    with open(active_yaml, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"tokens": [tokens[index] for index in score_order]},
            handle,
            sort_keys=False,
        )
    log(
        f"saved active={len(tokens)} applied={len(applied_tokens)} "
        f"linked_baseline={linked} elapsed={time.time() - started:.0f}s"
    )
    if bool(args.score_action) and applied_tokens:
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        command = [
            sys.executable,
            os.path.join(REPO_ROOT, "scripts", "eval", "score_official_pdm.py"),
            "--eval-dir",
            args.out,
            "--out",
            args.out,
            "--workers",
            str(int(args.score_workers)),
            "--batch",
            str(int(args.score_batch)),
            "--active-tokens",
            active_yaml,
            "--fallback-rows",
            args.baseline_rows,
        ]
        log("running official PDM scorer")
        subprocess.run(command, check=True, cwd=REPO_ROOT, env=env)
    rows_path = os.path.join(args.out, "rows.jsonl")
    summary_pdm_path = os.path.join(args.out, "summary_pdm.json")
    summary = {
        "config": vars(args),
        "active_tokens": len(tokens),
        "applied_tokens": len(applied_tokens),
        "linked_baseline": linked,
        "retrieval_similarity_mean": float(
            prior["retrieval_stats"][:, 1].mean()
        ),
        "prior_delta_norm_mean": float(
            np.linalg.norm(prior["prior_resid"], axis=(1, 2)).mean()
        ),
    }
    if os.path.isfile(rows_path) and os.path.isfile(summary_pdm_path):
        scored_rows = load_rows_map(rows_path)
        base_rows = load_rows_map(args.baseline_rows)
        common = [
            token for token in tokens if token in scored_rows and token in base_rows
        ]
        full_tokens = [
            token for token in scored_rows if token in base_rows
        ]
        applied_common = [
            token for token in common if token in set(applied_tokens)
        ]
        with open(summary_pdm_path, "r", encoding="utf-8") as handle:
            pdm = json.load(handle)
        summary["action"] = {
            "status": "complete",
            "official_tokens": int(pdm.get("official_tokens", len(full_tokens))),
            "predictions": int(pdm.get("predictions", len(full_tokens))),
            "scored": int(pdm.get("scored", len(full_tokens))),
            "failed": int(pdm.get("failed", 0)),
            "full": {
                "n": len(full_tokens),
                "metrics": {
                    key: round(float(pdm.get(key, 0.0)), 5)
                    for key in ACTION_KEYS
                },
                "paired": paired_metrics(
                    [scored_rows[token] for token in full_tokens],
                    [base_rows[token] for token in full_tokens],
                ),
            },
            "active_subset": {
                "n": len(common),
                "paired": paired_metrics(
                    [scored_rows[token] for token in common],
                    [base_rows[token] for token in common],
                ),
            },
            "applied_subset": {
                "n": len(applied_common),
                "paired": paired_metrics(
                    [scored_rows[token] for token in applied_common],
                    [base_rows[token] for token in applied_common],
                ),
            },
        }
    save_json(
        os.path.join(args.out, "summary.json"), summary, config=vars(args)
    )
    if "action" in summary:
        full_pdms = summary["action"]["full"]["paired"]["pdms"]
        log(
            f"full pdms={full_pdms['new']:.5f} base={full_pdms['base']:.5f} "
            f"delta={full_pdms['delta']:+.6f} se={full_pdms['se']:.6f}"
        )


if __name__ == "__main__":
    main()
