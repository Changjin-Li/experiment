"""Evaluate PRISM-Flow on trainval validation or full navtest with PDM."""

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

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.action.himeflow import (
    CONTROL_DIM,
    HORIZON,
    decode_control_torch,
    inverse_control_numpy,
    retrieve_episode_torch,
)
from memwam.memflow.action.memory_dataset import (
    load_baseline_norm,
    load_navtest,
    load_packed_trainval,
    load_pdm_base_labels,
    reorder_rows,
)
from memwam.memflow.action.prism_flow import (
    PrismFlow,
    sample_prism_correction,
)

ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def load_visual_and_agents(
    visual_features: str,
    agent_tokens: str,
    tokens: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    visual_payload = np.load(visual_features, allow_pickle=True)
    visual_tokens = [
        str(token) for token in visual_payload["tokens"].tolist()
    ]
    visual_rows = reorder_rows(visual_tokens, tokens)
    visual = np.asarray(
        visual_payload["features"][visual_rows], dtype=np.float16
    )
    del visual_payload
    agent_payload = np.load(agent_tokens, allow_pickle=True)
    agent_tokens_names = [
        str(token) for token in agent_payload["tokens"].tolist()
    ]
    agent_rows = reorder_rows(agent_tokens_names, tokens)
    agent_features = np.asarray(
        agent_payload["agent_features"][agent_rows], dtype=np.float32
    )
    agent_mask = np.asarray(
        agent_payload["agent_mask"][agent_rows], dtype=bool
    )
    del agent_payload
    return visual, agent_features, agent_mask


def load_bank(args, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    payload = np.load(args.memory_bank, allow_pickle=True)
    keys = torch.from_numpy(
        np.asarray(payload["keys"], dtype=np.float32)
    ).to(device)
    values = torch.from_numpy(
        np.asarray(payload["values"], dtype=np.float32)
    ).to(device)
    logs = [str(name) for name in payload["logs"].tolist()]
    return keys, values, logs


def encode_rows(
    model: PrismFlow,
    route_bev: np.ndarray,
    proprio: np.ndarray,
    history: np.ndarray,
    agent_features: np.ndarray,
    agent_mask: np.ndarray,
    visual: np.ndarray,
    rows: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return model.encode_scene(
        torch.from_numpy(route_bev[rows]).to(device),
        torch.from_numpy(proprio[rows]).to(device),
        torch.from_numpy(history[rows]).to(device),
        torch.from_numpy(agent_features[rows]).to(device),
        torch.from_numpy(agent_mask[rows]).to(device),
        torch.from_numpy(visual[rows].astype(np.float32)).to(device),
    )


def run_inference(
    model: PrismFlow,
    data: dict,
    rows: np.ndarray,
    bank_keys: torch.Tensor,
    bank_values: torch.Tensor,
    bank_logs: list[str],
    args,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    bank_ids = {name: index for index, name in enumerate(bank_logs)}
    query_logs = data["logs"]
    query_ids = np.asarray(
        [bank_ids.get(str(name), -1) for name in query_logs], dtype=np.int64
    )
    use_log_mask = bool((query_ids[rows] >= 0).any())
    if use_log_mask:
        bank_id_tensor = torch.from_numpy(
            np.asarray(
                [bank_ids[name] for name in bank_logs], dtype=np.int64
            )
        ).to(device)
    else:
        bank_id_tensor = None
    outputs = {
        key: []
        for key in (
            "base_phys",
            "episodic_phys",
            "prototype_phys",
            "prior_phys",
            "refined_phys",
            "candidate_phys",
            "similarity_mean",
            "similarity_std",
            "z_top1",
            "z_weighted",
            "entropy",
            "top1",
            "weighted",
            "margin",
            "dispersion",
            "gate",
            "critic_gain",
            "critic_clearance",
            "critic_progress",
            "evidence_features",
        )
    }
    with torch.no_grad():
        for offset in range(0, len(rows), int(args.batch_size)):
            batch_rows = rows[offset : offset + int(args.batch_size)]
            scene = encode_rows(
                model,
                data["route_bev"],
                data["proprio"],
                data["history"],
                data["agent_features"],
                data["agent_mask"],
                data["visual"],
                batch_rows,
                device,
            )
            base_ctrl = torch.from_numpy(
                data["base_control"][batch_rows].reshape(
                    len(batch_rows), HORIZON * CONTROL_DIM
                )
            ).to(device)
            initial = torch.from_numpy(
                np.maximum(
                    np.linalg.norm(
                        data["proprio"][batch_rows][:, :2], axis=1
                    ),
                    2.0,
                )
            ).to(device)
            query_log_ids = None
            bank_log_ids = None
            if use_log_mask:
                valid = query_ids[batch_rows] >= 0
                local_ids = np.where(
                    valid, query_ids[batch_rows], -1
                ).astype(np.int64)
                query_log_ids = torch.from_numpy(local_ids).to(device)
                bank_log_ids = bank_id_tensor
            retrieval = retrieve_episode_torch(
                scene["memory_query"],
                bank_keys,
                bank_values,
                base_control=base_ctrl,
                initial_speed=initial,
                top_k=int(args.retrieval_top_k),
                temperature=float(args.retrieval_temperature),
                query_log_ids=query_log_ids,
                bank_log_ids=bank_log_ids,
            )
            memory = model.encode_memory(
                scene, retrieval, base_ctrl, initial
            )
            base_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
            )
            episodic_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + memory["episodic_prior"].reshape(
                    len(batch_rows), HORIZON, CONTROL_DIM
                )
            )
            prototype_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + memory["prototype_prior"].reshape(
                    len(batch_rows), HORIZON, CONTROL_DIM
                )
            )
            prior_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + memory["prior_residual"].reshape(
                    len(batch_rows), HORIZON, CONTROL_DIM
                )
            )
            residuals = []
            for sample_index in range(max(int(args.samples), 1)):
                torch.manual_seed(
                    int(args.seed) + 1009 * sample_index + offset
                )
                sampled = sample_prism_correction(
                    model,
                    scene,
                    memory,
                    base_ctrl,
                    steps=int(args.sample_steps),
                    init_t0=float(args.init_t0),
                    noise=torch.randn(
                        len(batch_rows),
                        HORIZON,
                        CONTROL_DIM,
                        device=device,
                    ),
                )
                residuals.append(sampled["residual"])
            refined_pose = decode_control_torch(
                base_ctrl.reshape(len(batch_rows), HORIZON, CONTROL_DIM)
                + torch.stack(residuals, dim=0).mean(dim=0)
            )
            modes = {
                "base": base_pose,
                "episodic": episodic_pose,
                "prototype": prototype_pose,
                "prior": prior_pose,
                "refined": refined_pose,
            }
            mode = str(args.candidate_mode)
            if mode == "base":
                candidate_pose = base_pose
            else:
                candidate_pose = modes[mode]
            critic = model.critic_scores(scene, memory)
            outputs["base_phys"].append(base_pose.cpu().numpy())
            outputs["episodic_phys"].append(
                episodic_pose.cpu().numpy()
            )
            outputs["prototype_phys"].append(
                prototype_pose.cpu().numpy()
            )
            outputs["prior_phys"].append(prior_pose.cpu().numpy())
            outputs["refined_phys"].append(refined_pose.cpu().numpy())
            outputs["candidate_phys"].append(
                candidate_pose.cpu().numpy()
            )
            outputs["similarity_mean"].append(
                retrieval["similarity_mean"].cpu().numpy()
            )
            outputs["similarity_std"].append(
                retrieval["similarity_std"].cpu().numpy()
            )
            outputs["z_top1"].append(
                retrieval["z_top1"].cpu().numpy()
            )
            outputs["z_weighted"].append(
                retrieval["z_weighted"].cpu().numpy()
            )
            outputs["entropy"].append(
                retrieval["entropy"].cpu().numpy()
            )
            outputs["top1"].append(
                retrieval["scores"][:, 0].cpu().numpy()
            )
            outputs["weighted"].append(
                (
                    retrieval["weights"] * retrieval["scores"]
                ).sum(dim=-1).cpu().numpy()
            )
            outputs["margin"].append(
                (
                    retrieval["scores"][:, 0]
                    - retrieval["scores"][:, 1]
                ).cpu().numpy()
            )
            outputs["dispersion"].append(
                retrieval["retrieval_stats"][:, 3].cpu().numpy()
            )
            outputs["gate"].append(
                memory["memory_gate"].reshape(-1).cpu().numpy()
            )
            outputs["critic_gain"].append(
                critic["gain"].cpu().numpy()
            )
            outputs["critic_clearance"].append(
                critic["clearance"].cpu().numpy()
            )
            outputs["critic_progress"].append(
                critic["progress"].cpu().numpy()
            )
            outputs["evidence_features"].append(
                memory["evidence_features"].cpu().numpy()
            )
    result = {
        key: np.concatenate(values, axis=0)
        for key, values in outputs.items()
        if values
    }
    if str(args.gate_feature) == "critic":
        score = result["critic_gain"].astype(np.float64).copy()
        if float(args.risk_weight) > 0.0:
            clearance = result["critic_clearance"].astype(np.float64)
            score -= float(args.risk_weight) * np.maximum(
                0.0, float(args.min_clearance) - clearance
            )
        if float(args.progress_weight) > 0.0:
            score += float(args.progress_weight) * result[
                "critic_progress"
            ].astype(np.float64)
    elif str(args.gate_feature) == "z_weighted":
        score = result["z_weighted"].astype(np.float64)
    elif str(args.gate_feature) == "margin":
        score = result["margin"].astype(np.float64)
    elif str(args.gate_feature) == "weighted":
        score = result["weighted"].astype(np.float64)
    elif str(args.gate_feature) == "top1":
        score = result["top1"].astype(np.float64)
    else:
        raise ValueError(f"unknown gate feature: {args.gate_feature}")
    result["score"] = score
    return result


def select_applied(
    result: dict[str, np.ndarray], args
) -> tuple[np.ndarray, float]:
    score = result["score"]
    finite = np.isfinite(result["candidate_phys"]).all(axis=(1, 2))
    if str(args.gate_mode) == "all":
        applied = finite.copy()
        threshold = float("-inf")
    elif str(args.gate_mode) == "threshold":
        threshold = float(args.gate_threshold)
        applied = (score >= threshold) & finite
    else:
        fraction = float(max(0.0, min(1.0, float(args.gate_fraction))))
        threshold = float(np.quantile(score, 1.0 - fraction))
        applied = (score >= threshold) & finite
    if float(args.filter_clearance) > 0.0:
        applied &= (
            result["critic_clearance"] >= float(args.filter_clearance)
        )
    if float(args.progress_margin) > 0.0:
        base_progress = result["base_phys"][:, -1, 0]
        applied &= (
            result["critic_progress"]
            >= base_progress + float(args.progress_margin)
        )
    return applied, threshold


def load_trainval(args, device: torch.device) -> dict:
    raw = load_packed_trainval(
        args.packed_cache, args.candidates, args.route_bev, args.val_mask
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(name) for name in raw["logs"]]
    val_flags = np.asarray(raw["val_flags"], dtype=bool)
    visual, agent_features, agent_mask = load_visual_and_agents(
        args.visual_features, args.agent_tokens, tokens
    )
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
    if str(args.eval_rows) == "val":
        rows = usable_rows[val_flags[usable_rows]]
    elif str(args.eval_rows) == "train":
        rows = usable_rows[~val_flags[usable_rows]]
    else:
        rows = usable_rows
    base_phys = np.asarray(raw["base_phys"], dtype=np.float32) if "base_phys" in raw else None
    if base_phys is None:
        from memwam.memflow.action_utils import denormalize_action_poses

        base_phys = denormalize_action_poses(baseline_norm)
    base_control = inverse_control_numpy(base_phys)
    return {
        "raw": raw,
        "tokens": tokens,
        "logs": logs,
        "rows": rows,
        "route_bev": np.asarray(raw["route_bev"], dtype=np.float32),
        "proprio": np.asarray(raw["proprio"], dtype=np.float32),
        "history": np.asarray(raw["history"], dtype=np.float32),
        "agent_features": agent_features,
        "agent_mask": agent_mask,
        "visual": visual,
        "base_phys": base_phys,
        "base_control": base_control,
        "pdm_base": pdm_base,
        "target_phys": None,
    }


def load_navtest_split(args, device: torch.device) -> dict:
    raw = load_navtest(
        args.records,
        args.navtest_candidates,
        args.navtest_static_features,
        args.navtest_route_bev,
    )
    tokens = [str(token) for token in raw["tokens"]]
    logs = [str(name) for name in raw["logs"]]
    visual, agent_features, agent_mask = load_visual_and_agents(
        args.navtest_visual, args.navtest_agent_tokens, tokens
    )
    base_phys = np.asarray(raw["base_phys"], dtype=np.float32)
    base_control = inverse_control_numpy(base_phys)
    rows = np.arange(len(tokens), dtype=np.int64)
    return {
        "raw": raw,
        "tokens": tokens,
        "logs": logs,
        "rows": rows,
        "route_bev": np.asarray(raw["route_bev"], dtype=np.float32),
        "proprio": np.asarray(raw["proprio"], dtype=np.float32),
        "history": np.asarray(raw["history"], dtype=np.float32),
        "agent_features": agent_features,
        "agent_mask": agent_mask,
        "visual": visual,
        "base_phys": base_phys,
        "base_control": base_control,
        "pdm_base": None,
        "target_phys": None,
    }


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


def score_trainval(
    tokens: list[str],
    logs: list[str],
    poses: np.ndarray,
    out_dir: str,
    args,
) -> dict[str, dict]:
    rows_path = os.path.join(out_dir, "generated_rows.jsonl")
    cache = load_rows_map(rows_path)
    pending = [
        index for index, token in enumerate(tokens) if token not in cache
    ]
    log(f"score pending={len(pending)}/{len(tokens)} workers={args.workers}")
    if pending:
        batch_size = max(int(args.score_batch), 1)
        with PdmPool(str(args.split), workers=int(args.workers)) as pool:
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
                    f"/{len(pending)}"
                )
    return cache


def trainval_pdm_summary(
    data: dict,
    result: dict[str, np.ndarray],
    applied: np.ndarray,
    candidate_rows: dict[str, dict],
    args,
) -> dict:
    rows = data["rows"]
    tokens = [data["tokens"][row] for row in rows]
    pdm_base = data["pdm_base"]
    base_metrics = {
        key: np.asarray(
            [
                pdm_base["metrics"][key][pdm_base["index"][token]]
                for token in tokens
            ],
            dtype=np.float64,
        )
        for key in ACTION_KEYS
    }
    summary = {
        "rows": len(tokens),
        "applied": int(applied.sum()),
        "candidate": str(args.candidate_mode),
    }
    for name, mask in (("all", np.ones(len(tokens), dtype=bool)), ("applied", applied)):
        if not bool(mask.any()):
            continue
        new_rows = [candidate_rows[tokens[index]] for index in np.flatnonzero(mask)]
        base_rows = [
            {
                key: float(base_metrics[key][index])
                for key in ACTION_KEYS
            }
            for index in np.flatnonzero(mask)
        ]
        summary[name] = paired_metrics(new_rows, base_rows)
    return summary


def save_navtest_predictions(
    tokens: list[str],
    final_phys: np.ndarray,
    out_dir: str,
    baseline_actions: str,
    link_baseline: bool,
) -> int:
    pred_dir = os.path.join(out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)

    def save_one(item: tuple[str, np.ndarray]) -> None:
        token, array = item
        target = os.path.join(pred_dir, f"{token}.npy")
        temp = target + f".tmp{os.getpid()}.npy"
        np.save(temp, array)
        os.replace(temp, target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        list(
            executor.map(
                save_one,
                [(token, final_phys[index]) for index, token in enumerate(tokens)],
            )
        )
    linked = 0
    if link_baseline:
        active = set(tokens)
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


def run_navtest_official(
    applied: np.ndarray,
    tokens: list[str],
    logs: list[str],
    out_dir: str,
    data: dict,
    args,
) -> dict:
    applied_tokens = [
        token for token, flag in zip(tokens, applied) if bool(flag)
    ]
    filters_dir = os.path.join(out_dir, "filters")
    os.makedirs(filters_dir, exist_ok=True)
    active_yaml = os.path.join(filters_dir, "active_tokens.yaml")
    import yaml

    order = sorted(
        [
            index
            for index in range(len(tokens))
            if bool(applied[index])
        ],
        key=lambda index: (logs[index], tokens[index]),
    )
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
            out_dir,
            "--out",
            out_dir,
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
        "applied_tokens": len(applied_tokens),
        "active_tokens": len(tokens),
    }
    rows_path = os.path.join(out_dir, "rows.jsonl")
    pdm_path = os.path.join(out_dir, "summary_pdm.json")
    if os.path.isfile(rows_path) and os.path.isfile(pdm_path):
        scored = load_rows_map(rows_path)
        base_rows = load_rows_map(args.baseline_rows)
        full_tokens = [
            token for token in scored if token in base_rows
        ]
        applied_set = set(applied_tokens)
        applied_common = [
            token for token in tokens
            if token in applied_set and token in scored and token in base_rows
        ]
        with open(pdm_path, "r", encoding="utf-8") as handle:
            pdm = json.load(handle)
        summary["official"] = {
            "official_tokens": int(pdm.get("official_tokens", len(full_tokens))),
            "predictions": int(pdm.get("predictions", len(full_tokens))),
            "scored": int(pdm.get("scored", len(full_tokens))),
            "failed": int(pdm.get("failed", 0)),
            "full": paired_metrics(
                [scored[token] for token in full_tokens],
                [base_rows[token] for token in full_tokens],
            ),
            "applied_subset": paired_metrics(
                [scored[token] for token in applied_common],
                [base_rows[token] for token in applied_common],
            )
            if applied_common
            else {},
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint",
        default="outputs/memflow/prism_flow/checkpoint_last.pt",
    )
    parser.add_argument(
        "--memory_bank",
        default="outputs/memflow/himeflow/memory_bank.npz",
    )
    parser.add_argument(
        "--split", choices=("trainval", "navtest"), default="navtest"
    )
    parser.add_argument(
        "--eval_rows", choices=("val", "train", "all"), default="val"
    )
    parser.add_argument(
        "--packed_cache", default="outputs/memflow/packed_cache"
    )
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
        "--navtest_visual",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--navtest_agent_tokens",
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
        "--out", default="outputs/evaluation/prism_flow_navtest"
    )
    parser.add_argument(
        "--candidate_mode",
        choices=("base", "episodic", "prototype", "prior", "refined"),
        default="prior",
    )
    parser.add_argument(
        "--gate_mode",
        choices=("all", "threshold", "rank_fraction"),
        default="rank_fraction",
    )
    parser.add_argument("--gate_fraction", type=float, default=0.15)
    parser.add_argument("--gate_threshold", type=float, default=0.0)
    parser.add_argument(
        "--gate_feature",
        choices=("critic", "z_weighted", "margin", "weighted", "top1"),
        default="critic",
    )
    parser.add_argument("--risk_weight", type=float, default=0.0)
    parser.add_argument("--min_clearance", type=float, default=1.0)
    parser.add_argument("--filter_clearance", type=float, default=0.0)
    parser.add_argument("--progress_weight", type=float, default=0.0)
    parser.add_argument("--progress_margin", type=float, default=0.0)
    parser.add_argument("--init_t0", type=float, default=1.0)
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--score_candidate", type=int, default=0)
    parser.add_argument("--score_action", type=int, default=1)
    parser.add_argument("--score_workers", type=int, default=16)
    parser.add_argument("--score_batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--link_baseline", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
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
        "records",
        "navtest_candidates",
        "navtest_static_features",
        "navtest_route_bev",
        "navtest_visual",
        "navtest_agent_tokens",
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
    log(f"device={device} split={args.split} candidate={args.candidate_mode}")
    model = PrismFlow.load(args.checkpoint, device)
    bank_keys, bank_values, bank_logs = load_bank(args, device)
    data = (
        load_trainval(args, device)
        if args.split == "trainval"
        else load_navtest_split(args, device)
    )
    rows = data["rows"]
    result = run_inference(
        model, data, rows, bank_keys, bank_values, bank_logs, args, device
    )
    applied, threshold = select_applied(result, args)
    log(
        f"rows={len(rows)} applied={int(applied.sum())} "
        f"threshold={threshold:.6f} gate_feature={args.gate_feature} "
        f"gate_mode={args.gate_mode}"
    )
    tokens = [data["tokens"][row] for row in rows]
    logs = [data["logs"][row] for row in rows]
    if args.split == "trainval":
        target_phys = data["raw"]["target_norm"]
        from memwam.memflow.action_utils import denormalize_action_poses

        target_phys = denormalize_action_poses(
            np.asarray(target_phys, dtype=np.float32)
        )[rows]
        for name in (
            "base_phys",
            "episodic_phys",
            "prototype_phys",
            "prior_phys",
            "refined_phys",
            "candidate_phys",
        ):
            error = np.linalg.norm(
                result[name][..., :2] - target_phys[..., :2], axis=-1
            )
            log(
                f"{name} ade={error.mean():.4f} "
                f"fde={error[:, -1].mean():.4f}"
            )
        np.savez(
            os.path.join(args.out, "evidence.npz"),
            tokens=np.asarray(tokens),
            logs=np.asarray(logs),
            applied=applied,
            threshold=threshold,
            target_phys=target_phys,
            **{
                key: value
                for key, value in result.items()
            },
        )
        summary = {
            "config": vars(args),
            "rows": len(rows),
            "applied": int(applied.sum()),
            "threshold": threshold,
        }
        if bool(int(args.score_candidate)):
            scored = score_trainval(
                tokens, logs, result["candidate_phys"], args.out, args
            )
            summary["pdm"] = trainval_pdm_summary(
                data, result, applied, scored, args
            )
            log(json.dumps(summary["pdm"], indent=1))
        save_json(
            os.path.join(args.out, "summary.json"),
            summary,
            config=vars(args),
        )
    else:
        base_phys = result["base_phys"]
        final_phys = np.where(
            applied[:, None, None],
            result["candidate_phys"],
            base_phys,
        ).astype(np.float32)
        np.savez(
            os.path.join(args.out, "evidence.npz"),
            tokens=np.asarray(tokens),
            logs=np.asarray(logs),
            applied=applied,
            threshold=threshold,
            **{
                key: value
                for key, value in result.items()
            },
        )
        linked = save_navtest_predictions(
            tokens,
            final_phys,
            args.out,
            args.baseline_actions,
            bool(int(args.link_baseline)),
        )
        log(f"saved predictions linked_baseline={linked}")
        pdm_summary = run_navtest_official(
            applied, tokens, logs, args.out, data, args
        )
        pdm_summary["linked_baseline"] = linked
        summary = {
            "config": vars(args),
            "rows": len(rows),
            "applied": int(applied.sum()),
            "threshold": threshold,
            "pdm": pdm_summary,
        }
        if "official" in pdm_summary:
            full = pdm_summary["official"]["full"]["pdms"]
            log(
                f"full pdms={full['new']:.5f} base={full['base']:.5f} "
                f"delta={full['delta']:+.6f} se={full['se']:.6f}"
            )
        save_json(
            os.path.join(args.out, "summary.json"),
            summary,
            config=vars(args),
        )


if __name__ == "__main__":
    main()
