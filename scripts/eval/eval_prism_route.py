"""Evaluate PRISM-Route on full navtest with official PDM scoring."""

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

from memwam.experiments.provenance import save_json
from memwam.memflow.action.memory_dataset import (
    load_navtest,
    reorder_rows,
)
from memwam.memflow.action.prism_route import agent_safety_features
from memwam.memflow.action.safe_action_policy import (
    SafeActionPolicy,
    apply_safe_action,
    build_policy_features,
    extrapolate_policy_pose_torch,
    load_bev_risk_features,
    select_beta_indices,
)

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def load_agent_features(
    path: str, tokens: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    payload = np.load(path, allow_pickle=True)
    names = [str(token) for token in payload["tokens"].tolist()]
    rows = reorder_rows(names, tokens)
    features = np.asarray(
        payload["agent_features"][rows], dtype=np.float32
    )
    mask = np.asarray(payload["agent_mask"][rows], dtype=bool)
    return features, mask


def load_memory_features(path: str, tokens: list[str]) -> np.ndarray:
    payload = np.load(path, allow_pickle=True)
    names = [str(token) for token in payload["tokens"].tolist()]
    rows = reorder_rows(names, tokens)
    return np.asarray(payload["features"][rows], dtype=np.float32)


def build_candidate_agent_risk(
    base_phys: torch.Tensor,
    agent_features: torch.Tensor,
    agent_mask: torch.Tensor,
    betas: torch.Tensor,
) -> torch.Tensor:
    outputs = []
    for index in range(int(betas.numel())):
        beta = torch.full(
            (base_phys.shape[0],),
            float(betas[index].item()),
            device=base_phys.device,
            dtype=base_phys.dtype,
        )
        candidate = extrapolate_policy_pose_torch(base_phys, beta)
        outputs.append(
            agent_safety_features(candidate, agent_features, agent_mask)
        )
    return torch.stack(outputs, dim=1)


def load_rows_map(path: str) -> dict[str, dict]:
    rows = {}
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["token"])] = row
    return rows


def paired_metrics(
    new_rows: list[dict], base_rows: list[dict], keys=ACTION_KEYS
) -> dict[str, dict]:
    output = {}
    for key in keys:
        if key not in new_rows[0] or key not in base_rows[0]:
            continue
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


def save_predictions(
    tokens: list[str],
    final_phys: np.ndarray,
    out_dir: str,
    baseline_actions: str,
) -> int:
    pred_dir = os.path.join(out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)

    def save_one(item):
        token, array = item
        target = os.path.join(pred_dir, f"{token}.npy")
        temp = target + f".tmp{os.getpid()}.npy"
        np.save(temp, array)
        os.replace(temp, target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        list(
            executor.map(
                save_one,
                [
                    (token, final_phys[index])
                    for index, token in enumerate(tokens)
                ],
            )
        )
    active = set(tokens)
    linked = 0
    for name in sorted(os.listdir(baseline_actions)):
        if not name.endswith(".npy"):
            continue
        token = name[:-4]
        if token in active:
            continue
        target = os.path.join(pred_dir, name)
        if os.path.exists(target):
            continue
        source = os.path.join(baseline_actions, name)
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
        "--checkpoint",
        default="outputs/memflow/prism_route/checkpoint_best.pt",
    )
    parser.add_argument(
        "--memory_features",
        default="outputs/memflow/prism_flow/memory_features_navtest.npz",
    )
    parser.add_argument(
        "--bev_risk",
        default="outputs/memflow/safe_action_policy/bev_risk_navtest.npz",
    )
    parser.add_argument(
        "--agent_tokens",
        default="outputs/memflow/himeflow/agent_navtest.npz",
    )
    parser.add_argument(
        "--records", default="outputs/memflow/navtest_records.json"
    )
    parser.add_argument(
        "--navtest_candidates",
        default="outputs/memflow/memory_prior_decoder/navtest_candidates.npz",
    )
    parser.add_argument(
        "--navtest_static_features",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--navtest_route_bev",
        default="outputs/memflow/route_bev_navtest.npz",
    )
    parser.add_argument(
        "--baseline_actions",
        default="outputs/official_eval/navtest/pred_actions",
    )
    parser.add_argument(
        "--baseline_rows",
        default="outputs/baseline/navtest_action/rows.jsonl",
    )
    parser.add_argument("--out", default="outputs/evaluation/navtest_prism_route")
    parser.add_argument("--risk_select_weight", type=float, default=-1.0)
    parser.add_argument("--select_margin", type=float, default=-1.0)
    parser.add_argument("--select_max_risk", type=float, default=-1.0)
    parser.add_argument("--max_beta", type=float, default=-1.0)
    parser.add_argument("--min_prior_clearance", type=float, default=0.0)
    parser.add_argument("--score_action", type=int, default=1)
    parser.add_argument("--score_workers", type=int, default=16)
    parser.add_argument("--score_batch", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        from memwam.experiments.config import apply_defaults

        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "memory_features",
        "bev_risk",
        "agent_tokens",
        "records",
        "navtest_candidates",
        "navtest_static_features",
        "navtest_route_bev",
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
    payload = torch.load(
        args.checkpoint, map_location=device, weights_only=False
    )
    model = SafeActionPolicy(**payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    selection = dict(payload.get("selection", {}))
    risk_weight = (
        float(args.risk_select_weight)
        if float(args.risk_select_weight) >= 0.0
        else float(selection.get("risk_select_weight", 0.01))
    )
    margin = (
        float(args.select_margin)
        if float(args.select_margin) >= 0.0
        else float(selection.get("select_margin", 0.0))
    )
    max_risk = (
        float(args.select_max_risk)
        if float(args.select_max_risk) >= 0.0
        else float(selection.get("select_max_risk", 0.1))
    )
    max_beta = (
        float(args.max_beta)
        if float(args.max_beta) >= 0.0
        else float(selection.get("max_beta", 0.3))
    )
    raw = load_navtest(
        args.records,
        args.navtest_candidates,
        args.navtest_static_features,
        args.navtest_route_bev,
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(name) for name in raw["logs"]]
    proprio = np.asarray(raw["proprio"], dtype=np.float32)
    context = np.asarray(raw["context"], dtype=np.float32)
    quality = np.asarray(raw["quality"], dtype=np.float32)
    base_norm = np.asarray(raw["base_norm"], dtype=np.float32)
    query_history = np.asarray(raw["history"], dtype=np.float32)
    base_phys = np.asarray(raw["base_phys"], dtype=np.float32)
    policy_features = build_policy_features(
        proprio, context, quality, base_norm, query_history
    )
    feature_blocks = [policy_features]
    prior_clearance = None
    if bool(payload.get("use_memory", 1)):
        memory_payload = np.load(args.memory_features, allow_pickle=True)
        memory_names = [
            str(name) for name in memory_payload["feature_names"].tolist()
        ]
        raw_memory = load_memory_features(args.memory_features, tokens)
        if "prior_mean_clearance" in memory_names:
            clearance_index = memory_names.index("prior_mean_clearance")
            prior_clearance = raw_memory[:, clearance_index].astype(
                np.float64
            )
        mean = payload.get("memory_mean")
        std = payload.get("memory_std")
        memory = raw_memory
        if mean is not None and std is not None:
            memory = (
                memory - np.asarray(mean, dtype=np.float32)[None, :]
            ) / np.asarray(std, dtype=np.float32)[None, :]
        scale = float(payload.get("memory_scale", 1.0))
        feature_blocks.append((memory * scale).astype(np.float32))
    features = np.concatenate(feature_blocks, axis=-1).astype(np.float32)
    betas_tuple = tuple(
        float(value)
        for value in payload.get(
            "candidate_betas", payload["model_config"]["candidate_betas"]
        )
    )
    betas = torch.tensor(betas_tuple, device=device, dtype=torch.float32)
    bev_risk = load_bev_risk_features(args.bev_risk, tokens)
    risk_blocks = [bev_risk]
    if bool(payload.get("use_agent_risk", 1)):
        agent_features, agent_mask = load_agent_features(
            args.agent_tokens, tokens
        )
        base_tensor = torch.from_numpy(base_phys).to(device)
        agent_tensor = torch.from_numpy(agent_features).to(device)
        mask_tensor = torch.from_numpy(agent_mask).to(device)
        with torch.no_grad():
            agent_risk = build_candidate_agent_risk(
                base_tensor, agent_tensor, mask_tensor, betas
            ).cpu().numpy()
        risk_blocks.append(agent_risk)
    risk_tensor = np.concatenate(risk_blocks, axis=-1).astype(np.float32)
    utility_chunks = []
    risk_chunks = []
    with torch.no_grad():
        for offset in range(0, len(tokens), int(args.batch_size)):
            rows = slice(offset, min(offset + int(args.batch_size), len(tokens)))
            outputs = model(
                torch.from_numpy(features[rows]).to(device),
                bev_risk=torch.from_numpy(risk_tensor[rows]).to(device),
            )
            utility_chunks.append(outputs["utility"].cpu().numpy())
            risk_chunks.append(outputs["risk_logits"].cpu().numpy())
    utility = np.concatenate(utility_chunks, axis=0)
    risk_logits = np.concatenate(risk_chunks, axis=0)
    betas_np = np.asarray(betas_tuple, dtype=np.float32)
    chosen = select_beta_indices(
        utility,
        risk_logits,
        betas_np,
        risk_weight=risk_weight,
        margin=margin,
        max_risk=max_risk,
        max_beta=max_beta,
    )
    selected_beta = betas_np[chosen]
    applied = np.abs(selected_beta) > 1e-8
    if float(args.min_prior_clearance) > 0.0:
        if prior_clearance is None:
            raise ValueError(
                "min_prior_clearance requires memory prior clearance"
            )
        approved = prior_clearance >= float(args.min_prior_clearance)
        selected_beta = np.where(approved, selected_beta, 0.0)
        applied = applied & approved
    refined_phys = apply_safe_action(base_phys, selected_beta)
    final_phys = np.where(
        applied[:, None, None], refined_phys, base_phys
    ).astype(np.float32)
    log(
        f"tokens={len(tokens)} applied={int(applied.sum())} "
        f"risk_w={risk_weight} margin={margin} max_risk={max_risk} "
        f"max_beta={max_beta} "
        f"min_prior_clearance={args.min_prior_clearance}"
    )
    np.savez(
        os.path.join(args.out, "evidence.npz"),
        tokens=np.asarray(tokens),
        logs=np.asarray(logs),
        utility=utility,
        risk_logits=risk_logits,
        chosen=chosen,
        selected_beta=selected_beta,
        applied=applied,
        base_phys=base_phys,
        refined_phys=refined_phys,
        features=features,
        risk_features=risk_tensor,
    )
    linked = save_predictions(
        tokens, final_phys, args.out, args.baseline_actions
    )
    active_yaml = os.path.join(args.out, "filters", "active_tokens.yaml")
    os.makedirs(os.path.dirname(active_yaml), exist_ok=True)
    applied_tokens = [
        token for token, flag in zip(tokens, applied) if bool(flag)
    ]
    order = sorted(
        [
            index
            for index in range(len(tokens))
            if bool(applied[index])
        ],
        key=lambda index: (logs[index], tokens[index]),
    )
    import yaml

    with open(active_yaml, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"tokens": [tokens[index] for index in order]},
            handle,
            sort_keys=False,
        )
    if bool(int(args.score_action)) and applied_tokens:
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
    summary = {
        "tokens": len(tokens),
        "applied": int(applied.sum()),
        "linked_baseline": linked,
        "checkpoint": args.checkpoint,
        "selection": {
            "risk_select_weight": risk_weight,
            "select_margin": margin,
            "select_max_risk": max_risk,
            "max_beta": max_beta,
        },
    }
    rows_path = os.path.join(args.out, "rows.jsonl")
    pdm_path = os.path.join(args.out, "summary_pdm.json")
    if os.path.isfile(rows_path) and os.path.isfile(pdm_path):
        scored = load_rows_map(rows_path)
        base_rows = load_rows_map(args.baseline_rows)
        full_tokens = [token for token in scored if token in base_rows]
        applied_set = set(applied_tokens)
        applied_common = [
            token
            for token in tokens
            if token in applied_set and token in scored and token in base_rows
        ]
        with open(pdm_path, "r", encoding="utf-8") as handle:
            pdm = json.load(handle)
        full = paired_metrics(
            [scored[token] for token in full_tokens],
            [base_rows[token] for token in full_tokens],
        )
        applied_metrics = (
            paired_metrics(
                [scored[token] for token in applied_common],
                [base_rows[token] for token in applied_common],
            )
            if applied_common
            else {}
        )
        summary["official"] = {
            "official_tokens": int(pdm.get("official_tokens", len(full_tokens))),
            "predictions": int(pdm.get("predictions", len(full_tokens))),
            "scored": int(pdm.get("scored", len(full_tokens))),
            "failed": int(pdm.get("failed", 0)),
            "full": full,
            "applied_subset": applied_metrics,
        }
        full_pdms = full["pdms"]
        log(
            f"full pdms={full_pdms['new']:.5f} base={full_pdms['base']:.5f} "
            f"delta={full_pdms['delta']:+.6f} se={full_pdms['se']:.6f}"
        )
        if "pdms" in applied_metrics:
            applied_pdms = applied_metrics["pdms"]
            log(
                f"applied subset pdms={applied_pdms['new']:.5f} "
                f"path={applied_pdms['base']:.5f} delta={applied_pdms['delta']:+.6f} "
                f"se={applied_pdms['se']:.6f}"
            )
    save_json(
        os.path.join(args.out, "summary.json"),
        summary,
        config=vars(args),
    )


if __name__ == "__main__":
    main()
