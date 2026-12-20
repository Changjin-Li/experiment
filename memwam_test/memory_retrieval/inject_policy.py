"""Inject filtered enhanced-retrieval memory into the action policy on navtest.

The existing trained action refiner is kept unchanged.  Original active scenes
keep the recorded final predictions; newly covered scenes whose enhanced prior
passes the learned quality ranker receive a refiner prediction built from the
enhanced retrieval result.  All metrics are reported on the complete navtest
split by replacing only the changed rows of the official per-token scores.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import (
    average_action_priors,
    behavior_feature_vector,
    load_static_memory_quality,
    memory_action_prior_modes,
    normalize_action_poses,
    scene_injection_gate,
    static_memory_quality,
)
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.paths import NAVSIM_DATA_ROOT

from memwam_test.memory_retrieval.features import extract_features
from memwam_test.memory_retrieval.index import build_route_point_index
from memwam_test.memory_retrieval.ranker import PriorAdeRanker
from memwam_test.memory_retrieval.retrieve import (
    EnhancedRetrievalConfig,
    retrieve_memory_enhanced,
)

METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                rows[str(item["token"])] = item
    return rows


def _mean_metrics(rows: list[dict]) -> dict:
    return {
        key: round(float(np.mean([float(row[key]) for row in rows])), 5)
        for key in METRIC_KEYS
    }


def _paired_delta(rows_a: list[dict], rows_b: list[dict]) -> dict:
    report = {}
    for key in METRIC_KEYS:
        diff = np.asarray(
            [float(a[key]) - float(b[key]) for a, b in zip(rows_a, rows_b)],
            dtype=np.float64,
        )
        report[key] = {
            "delta": round(float(diff.mean()), 6),
            "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 6)
            if len(diff) > 1
            else 0.0,
            "wins": int((diff > 1e-9).sum()),
            "losses": int((diff < -1e-9).sum()),
        }
    return report


def _load_refiners(paths: list[str]):
    from memwam.injection.action_refiner import load_action_refiner

    loaded = [load_action_refiner(path, device="cpu") for path in paths]
    refiners = [item[0] for item in loaded]
    config = loaded[0][1]
    return refiners, config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--memory",
        default="outputs/memory/trainval_3d_ssm_unified/memory_index.json",
    )
    parser.add_argument("--index", default="outputs/clip_index_test.json")
    parser.add_argument(
        "--rows", default="outputs/evaluation/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--baseline-rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--base-actions-dir", default="outputs/official_eval/navtest/pred_actions"
    )
    parser.add_argument(
        "--final-actions-dir",
        default="outputs/evaluation/navtest_action/pred_actions",
    )
    parser.add_argument(
        "--action-refiner",
        default="outputs/injection/action_refiner",
    )
    parser.add_argument(
        "--ranker", default="outputs/dcrm_test/memory_retrieval/ranker.npz"
    )
    parser.add_argument(
        "--out", default="outputs/dcrm_test/memory_injection/full_navtest"
    )
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=1.0966)
    parser.add_argument("--max-candidate-threshold", type=float, default=1.2)
    parser.add_argument(
        "--sweep-thresholds", default="0.9,1.0,1.0966,1.2"
    )
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    parser.add_argument("--radius", type=float, default=30.0)
    parser.add_argument("--heading-tolerance", type=float, default=1.0)
    parser.add_argument("--command-mismatch-penalty", type=float, default=0.97)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--frame-dt", type=float, default=0.5)
    parser.add_argument("--uncertainty-tau", type=float, default=1.5)
    parser.add_argument("--beta-floor", type=float, default=0.6)
    parser.add_argument("--static-reference", type=float, default=0.5)
    parser.add_argument("--top-k-prototypes", type=int, default=3)
    parser.add_argument("--max-segment-candidates", type=int, default=3)
    parser.add_argument("--refine-blend", type=float, default=0.75)
    parser.add_argument("--logvar-gate", type=int, default=1)
    parser.add_argument("--logvar-gate-scale", type=float, default=0.5)
    parser.add_argument("--use-behavior-features", type=int, default=1)
    parser.add_argument("--normalize-base", type=int, default=1)
    parser.add_argument("--write-full-dir", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    import torch

    torch.set_num_threads(1)
    from memwam.injection.action_refiner import (
        aggregate_memory_latent_features,
        build_metadata_features,
        collect_prototype_clips,
    )

    started = time.time()
    memory = load_memory(args.memory)
    route_index = build_route_point_index(memory)
    ranker = PriorAdeRanker.load(args.ranker)
    memory_root = os.path.dirname(os.path.abspath(args.memory))
    sidecar_quality = load_static_memory_quality(memory_root)
    refiner_paths = []
    if os.path.isdir(args.action_refiner):
        refiner_paths = sorted(
            os.path.join(args.action_refiner, name)
            for name in os.listdir(args.action_refiner)
            if name.startswith("fold") and name.endswith(".pt")
        )
    else:
        refiner_paths = [item.strip() for item in args.action_refiner.split(",") if item.strip()]
    if not refiner_paths:
        raise FileNotFoundError(f"no refiner checkpoints found: {args.action_refiner}")
    refiners, refiner_config = _load_refiners(refiner_paths)
    memory_config_values = dict(memory.get("config", {}))
    memory_config_values.update(
        {
            "min_retrieval_score": float(args.min_retrieval_score),
            "top_k_prototypes": int(args.top_k_prototypes),
            "max_segment_candidates": int(args.max_segment_candidates),
        }
    )
    memory_config = MemoryConfig.from_mapping(memory_config_values)
    enhanced_config = EnhancedRetrievalConfig(
        radius=float(args.radius),
        heading_tolerance=float(args.heading_tolerance),
        command_mismatch_penalty=float(args.command_mismatch_penalty),
        exclude_query_log=False,
        enable_chaining=True,
    )
    rows = _load_rows(args.rows)
    baseline_rows = _load_rows(args.baseline_rows)
    tokens = list(rows)
    if int(args.limit) > 0:
        tokens = tokens[: int(args.limit)]
    token_set = set(tokens)
    with open(args.index, "r", encoding="utf-8") as handle:
        raw_index = json.load(handle)
    entries = {}
    for log_name in sorted(raw_index):
        for entry in raw_index[log_name]:
            token = str(entry.get("token", ""))
            if token in token_set and token not in entries:
                entries[token] = (log_name, entry)
    tokens = [token for token in tokens if token in entries]
    log(
        f"tokens={len(tokens)} entries={len(entries)} refiner_folds={len(refiners)} "
        f"feature_dim={refiner_config.get('feature_dim')}"
    )

    original_active = set()
    candidates = []
    for position, token in enumerate(tokens):
        log_name, entry = entries[token]
        query = {
            "pose": entry["pose"][:3],
            "ego": entry["ego"],
            "cmd": entry["cmd"],
            "log": log_name,
            "token": token,
        }
        original = retrieve_memory(memory, query, memory_config, query_signature=None)
        if float(original["confidence"]["retrieval_score"]) >= float(
            args.min_retrieval_score
        ):
            original_active.add(token)
            continue
        enhanced = retrieve_memory_enhanced(
            memory,
            route_index,
            query,
            memory_config,
            enhanced=enhanced_config,
            query_signature=None,
        )
        if enhanced.get("abstain"):
            continue
        score = float(enhanced["confidence"]["retrieval_score"])
        if score < float(args.min_retrieval_score):
            continue
        features = extract_features(query, enhanced, route_index)
        pred = float(ranker.predict(features[None, :])[0])
        if pred <= float(args.max_candidate_threshold):
            candidates.append((token, log_name, entry, query, enhanced, pred))
        if (position + 1) % 2000 == 0 or position + 1 == len(tokens):
            log(
                f"scanned {position + 1}/{len(tokens)} original={len(original_active)} "
                f"candidates={len(candidates)} elapsed={time.time() - started:.0f}s"
            )
    log(
        f"original_active={len(original_active)} new_candidates="
        f"{len(candidates)} max_threshold={args.max_candidate_threshold}"
    )

    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    clip_cache: dict = {}
    base_cache: dict[str, np.ndarray | None] = {}

    def load_base(token: str):
        path = os.path.join(args.base_actions_dir, f"{token}.npy")
        if not os.path.isfile(path):
            return token, None
        return token, np.load(path).astype(np.float32).reshape(-1, 3)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for token, array in pool.map(
            load_base, [item[0] for item in candidates]
        ):
            base_cache[token] = array

    plans = {}
    pending_saves = []
    for token, log_name, entry, query, result, pred in candidates:
        base_phys = base_cache.get(token)
        if base_phys is None or base_phys.shape != (int(args.horizon), 3):
            continue
        priors = memory_action_prior_modes(
            entry,
            result,
            horizon=int(args.horizon),
            frame_dt=float(args.frame_dt),
            speed_mode="uncertainty",
            uncertainty_tau=float(args.uncertainty_tau),
        )
        prior, prior_weights, _ = average_action_priors(
            priors, horizon=int(args.horizon)
        )
        if prior is None or prior_weights is None:
            continue
        _, gate_stats = scene_injection_gate(
            result,
            sidecar_quality,
            static_reference=float(args.static_reference),
            beta_floor=float(args.beta_floor),
        )
        refine_scale = float(gate_stats.get("quality", 1.0))
        clips = collect_prototype_clips(
            memory_root,
            result.get("prototypes", []),
            sidecar_quality,
            memory_config,
            max_prototypes=int(memory_config.top_k_prototypes),
            clip_cache=clip_cache,
        )
        if not clips:
            continue
        latent_feature = aggregate_memory_latent_features(
            [
                (clip["latents"], clip["reliability"], clip["weight"])
                for clip in clips
            ],
            retime=result.get("retime", []),
            retime_frames=memory_config.frames,
        )
        _, effective_side = static_memory_quality(result, sidecar_quality)
        metadata = build_metadata_features(
            confidence=result.get("confidence", {}),
            geometry=result.get("geometry", {}),
            entry=entry,
            sidecar_stats=effective_side,
            behavior_features=(
                behavior_feature_vector(
                    result,
                    entry,
                    horizon=int(args.horizon),
                    frame_dt=float(args.frame_dt),
                )
                if bool(args.use_behavior_features)
                else None
            ),
            include_behavior=bool(args.use_behavior_features),
        )
        features = torch.cat(
            [
                latent_feature,
                torch.from_numpy(metadata).reshape(1, -1),
            ],
            dim=-1,
        )
        base_norm = (
            normalize_action_poses(base_phys)
            if bool(args.normalize_base)
            else base_phys
        )
        prior_norm = normalize_action_poses(prior)
        weight_array = np.asarray(prior_weights, dtype=np.float32)
        with torch.no_grad():
            outputs = [
                refiner(
                    features,
                    torch.from_numpy(base_norm).unsqueeze(0),
                    torch.from_numpy(prior_norm).unsqueeze(0),
                    torch.from_numpy(weight_array).unsqueeze(0),
                )
                for refiner in refiners
            ]
            delta_tensor = torch.stack(
                [item["delta_phys"][0] for item in outputs], dim=0
            ).mean(dim=0)
            log_var_tensor = torch.stack(
                [item["log_var"][0] for item in outputs], dim=0
            ).mean(dim=0)
            if bool(args.logvar_gate):
                gate = torch.exp(
                    -float(args.logvar_gate_scale) * log_var_tensor
                ).clamp(0.25, 1.0)
                delta_tensor = delta_tensor * gate.unsqueeze(-1)
            delta_phys = delta_tensor.cpu().numpy()
        corrected = (
            base_phys + float(args.refine_blend) * refine_scale * delta_phys
        ).astype(np.float32)
        pending_saves.append((token, corrected))
        plans[token] = {
            "pred_ade": round(pred, 4),
            "refine_scale": round(refine_scale, 4),
            "delta_abs_mean": round(float(np.mean(np.abs(delta_phys))), 5),
        }
    def save_one(item):
        token, array = item
        np.save(os.path.join(pred_dir, f"{token}.npy"), array)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(save_one, pending_saves))
    log(f"refined candidates={len(plans)} saved={len(pending_saves)}")

    pending = []
    for token, _, _, _, _, _ in candidates:
        path = os.path.join(pred_dir, f"{token}.npy")
        if os.path.isfile(path):
            log_name = entries[token][0]
            pending.append(
                (log_name, token, None, np.load(path).astype(np.float32))
            )
    scored = {}
    if pending:
        log(f"scoring refined tokens={len(pending)}")
        with PdmPool("test", workers=int(args.workers)) as pool:
            for offset in range(0, len(pending), 32):
                batch = pending[offset : offset + 32]
                for (_, token, _, _), result in zip(batch, pool.score(batch)):
                    scored[token] = result
    log(f"scored refined tokens={len(scored)}")

    sweep_thresholds = [
        float(value)
        for value in str(args.sweep_thresholds).split(",")
        if value.strip()
    ]
    threshold_reports = {}
    for threshold in sorted(set(sweep_thresholds + [float(args.threshold)])):
        accepted = [
            token
            for token in plans
            if token in scored and plans[token]["pred_ade"] <= threshold
        ]
        accepted_set = set(accepted)
        combined_rows = []
        for token in rows:
            if token in accepted_set:
                combined_rows.append(scored[token])
            else:
                combined_rows.append(rows[token])
        base_rows_all = [baseline_rows[token] for token in rows]
        accepted_rows = [scored[token] for token in accepted]
        accepted_base = [baseline_rows[token] for token in accepted]
        accepted_prev = [rows[token] for token in accepted]
        report = {
            "threshold": threshold,
            "accepted_new": len(accepted),
            "coverage_scenes": len(original_active) + len(accepted),
            "coverage_fraction": round(
                (len(original_active) + len(accepted)) / max(len(tokens), 1), 4
            ),
            "full_metrics": _mean_metrics(combined_rows),
            "previous_full_metrics": _mean_metrics([rows[token] for token in rows]),
            "baseline_full_metrics": _mean_metrics(base_rows_all),
            "new_vs_baseline": _paired_delta(accepted_rows, accepted_base)
            if accepted
            else {},
            "new_vs_previous": _paired_delta(accepted_rows, accepted_prev)
            if accepted
            else {},
            "full_vs_previous": _paired_delta(
                combined_rows, [rows[token] for token in rows]
            ),
            "full_vs_baseline": _paired_delta(combined_rows, base_rows_all),
        }
        threshold_reports[f"{threshold:.4f}"] = report
        log(
            f"threshold={threshold:.4f} accepted={len(accepted)} "
            f"full_pdms={report['full_metrics']['pdms']:.5f} "
            f"delta_vs_prev={report['full_vs_previous']['pdms']['delta']:.6f} "
            f"new_vs_base={report['new_vs_baseline'].get('pdms', {}).get('delta', 0.0):.6f}"
        )

    primary_key = f"{float(args.threshold):.4f}"
    primary = threshold_reports[primary_key]
    accepted_primary = [
        token
        for token in plans
        if token in scored and plans[token]["pred_ade"] <= float(args.threshold)
    ]
    if bool(args.write_full_dir):
        full_eval_dir = os.path.join(args.out, "eval")
        full_pred_dir = os.path.join(full_eval_dir, "pred_actions")
        os.makedirs(full_pred_dir, exist_ok=True)
        accepted_set = set(accepted_primary)
        for token in rows:
            target = os.path.join(full_pred_dir, f"{token}.npy")
            if token in accepted_set:
                continue
            if os.path.exists(target):
                continue
            source = os.path.join(
                args.final_actions_dir, f"{token}.npy"
            )
            if os.path.isfile(source):
                try:
                    os.link(source, target)
                except OSError:
                    with open(source, "rb") as handle_in, open(
                        target, "wb"
                    ) as handle_out:
                        handle_out.write(handle_in.read())
        for token in accepted_primary:
            source = os.path.join(pred_dir, f"{token}.npy")
            target = os.path.join(full_pred_dir, f"{token}.npy")
            if os.path.lexists(target):
                os.remove(target)
            with open(source, "rb") as handle_in, open(target, "wb") as handle_out:
                handle_out.write(handle_in.read())
        with open(
            os.path.join(full_eval_dir, "rows_primary.jsonl"), "w", encoding="utf-8"
        ) as handle:
            for token in rows:
                row = scored[token] if token in accepted_set else rows[token]
                handle.write(json.dumps(row) + "\n")
        active_tokens = sorted(original_active | accepted_set)
        os.makedirs(os.path.join(full_eval_dir, "filters"), exist_ok=True)
        with open(
            os.path.join(full_eval_dir, "filters", "active_tokens.yaml"),
            "w",
            encoding="utf-8",
        ) as handle:
            yaml.safe_dump({"tokens": active_tokens}, handle, sort_keys=False)
    summary = {
        "tokens": len(tokens),
        "original_active": len(original_active),
        "candidate_refined": len(plans),
        "candidate_scored": len(scored),
        "primary_threshold": float(args.threshold),
        "primary": primary,
        "threshold_reports": threshold_reports,
        "accepted_primary_tokens": sorted(accepted_primary),
        "candidate_plans": plans,
        "elapsed": round(time.time() - started, 1),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(primary, indent=1))


if __name__ == "__main__":
    main()
