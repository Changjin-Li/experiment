"""Diagnose trainval-to-navtest drift of HiMeFlow memory gate features."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.memflow.action.himeflow import HiMeFlow
from memwam.memflow.action.memory_dataset import (
    load_baseline_norm,
    load_navtest,
    load_packed_trainval,
    load_pdm_base_labels,
    reorder_rows,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def ks_statistic(values_a: np.ndarray, values_b: np.ndarray) -> float:
    values_a = np.sort(np.asarray(values_a, dtype=np.float64))
    values_b = np.sort(np.asarray(values_b, dtype=np.float64))
    grid = np.sort(np.concatenate([values_a, values_b]))
    cdf_a = np.searchsorted(values_a, grid, side="right") / len(values_a)
    cdf_b = np.searchsorted(values_b, grid, side="right") / len(values_b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def load_visual_and_agents(
    visual_features: str, agent_tokens: str, tokens: list[str]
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
    agent_token_names = [
        str(token) for token in agent_payload["tokens"].tolist()
    ]
    agent_rows = reorder_rows(agent_token_names, tokens)
    agent_features = np.asarray(
        agent_payload["agent_features"][agent_rows], dtype=np.float32
    )
    agent_mask = np.asarray(
        agent_payload["agent_mask"][agent_rows], dtype=bool
    )
    del agent_payload
    return visual, agent_features, agent_mask


def extract_features(
    model: HiMeFlow,
    bank_keys: torch.Tensor,
    null_keys: torch.Tensor,
    route_bev: np.ndarray,
    proprio: np.ndarray,
    history: np.ndarray,
    agent_features: np.ndarray,
    agent_mask: np.ndarray,
    visual_features: np.ndarray,
    batch_size: int,
    top_k: int,
    temperature: float,
    device: torch.device,
) -> dict[str, np.ndarray]:
    keys = F.normalize(bank_keys, dim=-1)
    null_norm = F.normalize(null_keys, dim=-1)
    null_count = int(null_keys.shape[0])
    outputs: dict[str, list[np.ndarray]] = {}
    names = (
        "top1",
        "weighted",
        "margin",
        "weighted_gap",
        "entropy",
        "dispersion",
        "retrieval_std",
        "z_top1",
        "z_weighted",
        "evidence_top1",
        "evidence_weighted",
    )
    for name in names:
        outputs[name] = []
    with torch.no_grad():
        for offset in range(0, len(route_bev), int(batch_size)):
            rows = np.arange(
                offset, min(offset + int(batch_size), len(route_bev))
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
            query = F.normalize(scene["memory_query"], dim=-1)
            similarity = query @ keys.T
            k = min(int(top_k), int(keys.shape[0]))
            values, _ = similarity.topk(k, dim=-1)
            weights = torch.softmax(
                values / max(float(temperature), 1e-6), dim=-1
            )
            top1 = values[:, 0]
            weighted = (weights * values).sum(dim=-1)
            margin = (
                values[:, 0] - values[:, 1]
                if k > 1
                else torch.zeros_like(top1)
            )
            weighted_gap = weighted - values.mean(dim=-1)
            entropy = -(
                weights * torch.log(weights.clamp_min(1e-8))
            ).sum(dim=-1) / np.log(float(k))
            dispersion = torch.sqrt(
                (weights * (values - weighted[:, None]).pow(2)).sum(dim=-1)
                + 1e-8
            )
            retrieval_std = values.std(dim=-1, unbiased=False)
            null_similarity = query @ null_norm.T
            null_mean = null_similarity.mean(dim=-1)
            null_std = null_similarity.std(dim=-1, unbiased=False).clamp_min(
                1e-6
            )
            z_top1 = (top1 - null_mean) / null_std
            z_weighted = (weighted - null_mean) / null_std
            p_top1 = (
                1.0
                + (null_similarity >= top1[:, None]).sum(dim=-1).float()
            ) / float(null_count + 1)
            p_weighted = (
                1.0
                + (null_similarity >= weighted[:, None]).sum(dim=-1).float()
            ) / float(null_count + 1)
            evidence_top1 = -torch.log(p_top1.clamp_min(1e-8))
            evidence_weighted = -torch.log(p_weighted.clamp_min(1e-8))
            row_features = {
                "top1": top1,
                "weighted": weighted,
                "margin": margin,
                "weighted_gap": weighted_gap,
                "entropy": entropy,
                "dispersion": dispersion,
                "retrieval_std": retrieval_std,
                "z_top1": z_top1,
                "z_weighted": z_weighted,
                "evidence_top1": evidence_top1,
                "evidence_weighted": evidence_weighted,
            }
            for name, tensor in row_features.items():
                outputs[name].append(tensor.cpu().numpy())
    return {
        name: np.concatenate(chunks, axis=0)
        for name, chunks in outputs.items()
    }


def feature_report(
    validation_features: dict[str, np.ndarray],
    navtest_features: dict[str, np.ndarray],
    current_threshold: float,
) -> dict:
    score_features = {
        "top1": 1.0,
        "weighted": 1.0,
        "margin": 1.0,
        "weighted_gap": 1.0,
        "z_top1": 1.0,
        "z_weighted": 1.0,
        "evidence_top1": 1.0,
        "evidence_weighted": 1.0,
        "neg_entropy": -1.0,
        "neg_dispersion": -1.0,
        "neg_retrieval_std": -1.0,
    }
    combined_val = dict(validation_features)
    combined_nav = dict(navtest_features)
    combined_val["neg_entropy"] = -validation_features["entropy"]
    combined_nav["neg_entropy"] = -navtest_features["entropy"]
    combined_val["neg_dispersion"] = -validation_features["dispersion"]
    combined_nav["neg_dispersion"] = -navtest_features["dispersion"]
    combined_val["neg_retrieval_std"] = -validation_features[
        "retrieval_std"
    ]
    combined_nav["neg_retrieval_std"] = -navtest_features["retrieval_std"]
    report = {
        "raw_weighted_threshold": float(current_threshold),
        "raw_weighted_coverage": {
            "validation": float(
                np.mean(
                    combined_val["weighted"] >= float(current_threshold)
                )
            ),
            "navtest": float(
                np.mean(combined_nav["weighted"] >= float(current_threshold))
            ),
        },
        "features": {},
    }
    targets = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
    for name, sign in score_features.items():
        val_values = sign * combined_val[name]
        nav_values = sign * combined_nav[name]
        val_std = float(np.std(val_values)) or 1e-6
        nav_std = float(np.std(nav_values)) or 1e-6
        pooled_std = float(
            np.sqrt(0.5 * (val_std**2 + nav_std**2))
        )
        coverage = {}
        for target in targets:
            threshold = float(np.quantile(val_values, 1.0 - target))
            val_cov = float(np.mean(val_values >= threshold))
            nav_cov = float(np.mean(nav_values >= threshold))
            coverage[f"{target:.2f}"] = {
                "threshold": threshold,
                "validation": val_cov,
                "navtest": nav_cov,
                "ratio": nav_cov / val_cov if val_cov > 0 else 0.0,
            }
        report["features"][name] = {
            "validation_mean": float(np.mean(val_values)),
            "navtest_mean": float(np.mean(nav_values)),
            "validation_std": val_std,
            "navtest_std": nav_std,
            "standardized_mean_shift": float(
                (np.mean(nav_values) - np.mean(val_values)) / pooled_std
            ),
            "ks_statistic": ks_statistic(val_values, nav_values),
            "validation_quantiles": {
                str(q): float(np.quantile(val_values, q))
                for q in (0.5, 0.9, 0.95, 0.99)
            },
            "navtest_quantiles": {
                str(q): float(np.quantile(nav_values, q))
                for q in (0.5, 0.9, 0.95, 0.99)
            },
            "coverage_at_validation_quantile": coverage,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint", default="outputs/memflow/himeflow/checkpoint_last.pt"
    )
    parser.add_argument(
        "--memory_bank", default="outputs/memflow/himeflow/memory_bank.npz"
    )
    parser.add_argument(
        "--packed_cache", default="outputs/memflow/packed_cache"
    )
    parser.add_argument(
        "--trainval_candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--trainval_route_bev",
        default="outputs/memflow/route_bev_trainval.npz",
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--trainval_baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--pdm_labels",
        default="outputs/memflow/pdm_labels_trainval_v3.npz",
    )
    parser.add_argument(
        "--trainval_visual",
        default="outputs/injection/action_refiner/trainval_features.npz",
    )
    parser.add_argument(
        "--trainval_agent_tokens",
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
        "--out", default="outputs/evaluation/himeflow_gate_drift"
    )
    parser.add_argument("--retrieval_top_k", type=int, default=8)
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--null_samples", type=int, default=512)
    parser.add_argument("--current_threshold", type=float, default=0.982841)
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
        "trainval_candidates",
        "trainval_route_bev",
        "val_mask",
        "trainval_baseline",
        "pdm_labels",
        "trainval_visual",
        "trainval_agent_tokens",
        "records",
        "navtest_candidates",
        "navtest_static_features",
        "navtest_route_bev",
        "navtest_visual",
        "navtest_agent_tokens",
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
    model = HiMeFlow.load(args.checkpoint, device)
    memory_bank = np.load(args.memory_bank, allow_pickle=True)
    bank_keys_np = np.asarray(memory_bank["keys"], dtype=np.float32)
    bank_keys = torch.from_numpy(bank_keys_np).to(device)
    rng = np.random.default_rng(int(args.seed))
    null_size = min(int(args.null_samples), int(bank_keys.shape[0]))
    null_indices = rng.choice(
        int(bank_keys.shape[0]), size=null_size, replace=False
    )
    null_keys = bank_keys[torch.from_numpy(null_indices).to(device)]
    log(
        f"bank={bank_keys.shape[0]} top_k={args.retrieval_top_k} "
        f"null={null_size}"
    )

    raw_trainval = load_packed_trainval(
        args.packed_cache,
        args.trainval_candidates,
        args.trainval_route_bev,
        args.val_mask,
    )
    trainval_tokens = [str(token) for token in raw_trainval["tokens"]]
    val_flags = np.asarray(raw_trainval["val_flags"], dtype=bool)
    baseline = load_baseline_norm(args.trainval_baseline)
    pdm_base = load_pdm_base_labels(args.pdm_labels)
    has_baseline = np.asarray(
        [token in baseline["index"] for token in trainval_tokens], dtype=bool
    )
    finite_pdm = np.zeros(len(trainval_tokens), dtype=bool)
    for row, token in enumerate(trainval_tokens):
        source = pdm_base["index"].get(token)
        if source is not None and np.isfinite(
            pdm_base["metrics"]["pdms"][source]
        ):
            finite_pdm[row] = True
    usable_rows = np.flatnonzero(has_baseline & finite_pdm)
    val_rows = usable_rows[val_flags[usable_rows]]
    tv_visual, tv_agents, tv_agent_mask = load_visual_and_agents(
        args.trainval_visual, args.trainval_agent_tokens, trainval_tokens
    )
    trainval_features = extract_features(
        model,
        bank_keys,
        null_keys,
        np.asarray(raw_trainval["route_bev"], dtype=np.float32)[val_rows],
        np.asarray(raw_trainval["proprio"], dtype=np.float32)[val_rows],
        np.asarray(raw_trainval["history"], dtype=np.float32)[val_rows],
        tv_agents[val_rows],
        tv_agent_mask[val_rows],
        tv_visual[val_rows],
        int(args.batch_size),
        int(args.retrieval_top_k),
        float(args.retrieval_temperature),
        device,
    )
    log(f"validation tokens={len(val_rows)}")
    del raw_trainval, tv_visual, tv_agents, tv_agent_mask

    raw_navtest = load_navtest(
        args.records,
        args.navtest_candidates,
        args.navtest_static_features,
        args.navtest_route_bev,
    )
    navtest_tokens = [str(token) for token in raw_navtest["tokens"]]
    navtest_visual, navtest_agents, navtest_agent_mask = (
        load_visual_and_agents(
            args.navtest_visual,
            args.navtest_agent_tokens,
            navtest_tokens,
        )
    )
    navtest_features = extract_features(
        model,
        bank_keys,
        null_keys,
        np.asarray(raw_navtest["route_bev"], dtype=np.float32),
        np.asarray(raw_navtest["proprio"], dtype=np.float32),
        np.asarray(raw_navtest["history"], dtype=np.float32),
        navtest_agents,
        navtest_agent_mask,
        navtest_visual,
        int(args.batch_size),
        int(args.retrieval_top_k),
        float(args.retrieval_temperature),
        device,
    )
    log(f"navtest active tokens={len(navtest_tokens)}")
    report = feature_report(
        trainval_features,
        navtest_features,
        float(args.current_threshold),
    )
    for name, item in report["features"].items():
        log(
            f"feature={name} val_mean={item['validation_mean']:.4f} "
            f"nav_mean={item['navtest_mean']:.4f} "
            f"mean_shift={item['standardized_mean_shift']:.4f} "
            f"ks={item['ks_statistic']:.4f}"
        )
        for target, coverage in item[
            "coverage_at_validation_quantile"
        ].items():
            log(
                f"  coverage target={target} "
                f"val={coverage['validation']:.4f} "
                f"nav={coverage['navtest']:.4f} "
                f"ratio={coverage['ratio']:.3f}"
            )
    log(
        f"raw_weighted threshold={args.current_threshold:.6f} "
        f"val_cov={report['raw_weighted_coverage']['validation']:.4f} "
        f"nav_cov={report['raw_weighted_coverage']['navtest']:.4f}"
    )
    import json

    with open(
        os.path.join(args.out, "summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)
    log(f"wrote {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
