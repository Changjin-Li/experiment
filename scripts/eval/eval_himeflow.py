"""Evaluate HiMeFlow on full navtest with official PDM scoring."""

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
    load_navtest,
    reorder_rows,
)
from memwam.memflow.action_utils import (
    denormalize_action_poses,
    normalize_action_poses,
)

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
        "--checkpoint", default="outputs/memflow/himeflow/checkpoint_last.pt"
    )
    parser.add_argument(
        "--memory_bank", default="outputs/memflow/himeflow/memory_bank.npz"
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
        "--visual_features",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--agent_tokens",
        default="outputs/memflow/himeflow/agent_navtest.npz",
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
        "--out", default="outputs/evaluation/navtest_himeflow"
    )
    parser.add_argument("--init_t0", type=float, default=0.5)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--residual_scale", type=float, default=0.6)
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--gate_metric",
        choices=("top1", "weighted", "margin", "top1_minus_dispersion"),
        default="weighted",
    )
    parser.add_argument("--gate_threshold", type=float, default=0.5)
    parser.add_argument(
        "--candidate_mode",
        choices=("generated", "prior"),
        default="generated",
    )
    parser.add_argument("--rank_fraction", type=float, default=0.0)
    parser.add_argument("--save_evidence", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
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
        "checkpoint",
        "memory_bank",
        "records",
        "candidates",
        "static_features",
        "route_bev",
        "visual_features",
        "agent_tokens",
        "baseline_actions",
        "baseline_rows",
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
    started = time.time()
    raw = load_navtest(
        args.records,
        args.candidates,
        args.static_features,
        args.route_bev,
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(name) for name in raw["logs"]]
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
    base_phys = np.asarray(raw["base_phys"], dtype=np.float32)
    base_control = inverse_control_numpy(base_phys)
    model = HiMeFlow.load(args.checkpoint, device)
    bank_payload = np.load(args.memory_bank, allow_pickle=True)
    bank_keys = torch.from_numpy(
        np.asarray(bank_payload["keys"], dtype=np.float32)
    ).to(device)
    bank_values = torch.from_numpy(
        np.asarray(bank_payload["values"], dtype=np.float32)
    ).to(device)
    predictions = []
    priors = []
    stats_all = []
    with torch.no_grad():
        for offset in range(0, len(tokens), int(args.batch_size)):
            rows = np.arange(
                offset, min(offset + int(args.batch_size), len(tokens))
            )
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
                base_control[rows].reshape(len(rows), HORIZON * CONTROL_DIM)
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
            memory_tokens = retrieval["memory_tokens"]
            memory_prior = model.memory_prior(memory_tokens)
            residuals = []
            for sample_index in range(max(int(args.samples), 1)):
                torch.manual_seed(int(args.seed) + 1009 * sample_index)
                sampled = sample_control_residual(
                    model,
                    scene,
                    memory_tokens,
                    memory_prior,
                    base_ctrl,
                    steps=int(args.sample_steps),
                    init_t0=float(args.init_t0),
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
            predictions.append(
                decode_control_torch(control).cpu().numpy()
            )
            prior_control = (
                base_ctrl.reshape(len(rows), HORIZON, CONTROL_DIM)
                + memory_prior.reshape(len(rows), HORIZON, CONTROL_DIM)
            )
            priors.append(
                decode_control_torch(prior_control).cpu().numpy()
            )
            stats_all.append(retrieval["retrieval_stats"].cpu().numpy())
        del bank_keys, bank_values
        generated_phys = np.concatenate(predictions, axis=0)
        prior_phys = np.concatenate(priors, axis=0)
        retrieval_stats = np.concatenate(stats_all, axis=0)
    pred_phys = (
        prior_phys if args.candidate_mode == "prior" else generated_phys
    )
    gate = gate_scores(retrieval_stats, str(args.gate_metric))
    if float(args.rank_fraction) > 0.0:
        threshold = float(
            np.quantile(gate, 1.0 - float(args.rank_fraction))
        )
    else:
        threshold = float(args.gate_threshold)
    applied = (gate >= threshold) & np.isfinite(
        pred_phys
    ).all(axis=(1, 2))
    final_phys = np.where(
        applied[:, None, None], pred_phys, base_phys
    ).astype(np.float32)
    applied_tokens = [
        token for token, flag in zip(tokens, applied) if bool(flag)
    ]
    log(
        f"active={len(tokens)} applied={len(applied_tokens)} "
        f"gate_metric={args.gate_metric} threshold={threshold:.6f} "
        f"candidate={args.candidate_mode}"
    )
    if bool(int(args.save_evidence)):
        np.savez(
            os.path.join(args.out, "evidence.npz"),
            tokens=np.asarray(tokens),
            gate=gate,
            retrieval_stats=retrieval_stats,
            base_phys=base_phys,
            generated_phys=generated_phys,
            prior_phys=prior_phys,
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
            retrieval_stats[:, 1].mean()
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
