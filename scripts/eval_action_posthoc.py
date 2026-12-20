"""Post-hoc cross-modal memory refinement of frozen SimWAM action predictions.

The frozen SimWAM action proposal is kept unchanged; a lightweight trained
refiner predicts a reliability-gated physical residual from SSM memory latent
features, the retrieved geometric prior and the proposal itself.  Predictions
for scenes without a memory refinement fall back to the baseline proposals.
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import (
    average_action_priors,
    behavior_feature_vector,
    load_static_memory_quality,
    memory_action_prior,
    memory_action_prior_modes,
    memory_action_prior_uncertainty,
    normalize_action_poses,
    scene_injection_gate,
    static_memory_quality,
)
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.paths import OUTPUTS_ROOT, clip_index_path


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _link_baseline(base_actions: str, pred_dir: str, base_tokens: list[str]) -> int:
    def link_one(token: str) -> int:
        target = os.path.join(pred_dir, f"{token}.npy")
        if os.path.exists(target):
            return 0
        source = os.path.join(base_actions, f"{token}.npy")
        if not os.path.exists(source):
            return 0
        try:
            os.link(source, target)
        except OSError:
            with open(source, "rb") as f_in, open(target, "wb") as f_out:
                f_out.write(f_in.read())
        return 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        return int(sum(pool.map(link_one, base_tokens)))


def _resolve_refiner_paths(value: str) -> list[str]:
    if os.path.isdir(value):
        candidates = []
        adapter = os.path.join(value, "adapter.pt")
        if os.path.isfile(adapter):
            candidates.append(adapter)
        candidates.extend(
            sorted(
                os.path.join(value, name)
                for name in os.listdir(value)
                if name.startswith("fold") and name.endswith(".pt")
            )
        )
        return candidates
    return [item.strip() for item in value.split(",") if item.strip()]


def _write_cached_refinement(
    *,
    args,
    refiners,
    cache_path: str,
    base_actions: str,
    base_tokens: list[str],
    pred_dir: str,
) -> None:
    import torch

    data = np.load(cache_path, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    features = torch.from_numpy(data["features"].astype(np.float32))
    base_phys = data["base_phys"].astype(np.float32)
    prior_norm = torch.from_numpy(data["prior_norm"].astype(np.float32))
    prior_weights = torch.from_numpy(data["prior_weights"].astype(np.float32))
    quality = data["quality"].astype(np.float32)
    plans = {}
    pending_saves = []
    delta_abs_means = []
    scale_means = []
    started = time.time()
    with torch.no_grad():
        for start in range(0, len(tokens), 512):
            end = min(start + 512, len(tokens))
            batch_features = features[start:end]
            batch_base = torch.from_numpy(base_phys[start:end])
            outputs = [
                refiner(
                    batch_features,
                    batch_base,
                    prior_norm[start:end],
                    prior_weights[start:end],
                )
                for refiner in refiners
            ]
            out = outputs[0]
            delta_tensor = torch.stack(
                [item["delta_phys"] for item in outputs], dim=0
            ).mean(dim=0)
            log_var_tensor = torch.stack(
                [item["log_var"] for item in outputs], dim=0
            ).mean(dim=0)
            if bool(args.logvar_gate):
                gate = torch.exp(
                    -float(args.logvar_gate_scale) * log_var_tensor
                ).clamp(0.25, 1.0)
                delta_tensor = delta_tensor * gate.unsqueeze(-1)
            deltas = delta_tensor.cpu().numpy()
            batch_quality = quality[start:end]
            corrected = (
                base_phys[start:end]
                + float(args.refine_blend) * batch_quality[:, None, None] * deltas
            ).astype(np.float32)
            for offset, token in enumerate(tokens[start:end]):
                pending_saves.append((str(token), corrected[offset]))
                scale = float(batch_quality[offset])
                delta_abs = float(np.mean(np.abs(deltas[offset])))
                plans[str(token)] = {
                    "refine_scale": scale,
                    "delta_abs_mean": delta_abs,
                }
                delta_abs_means.append(delta_abs)
                scale_means.append(scale)
    if pending_saves:
        def save_cached(item):
            item_token, array = item
            np.save(os.path.join(pred_dir, f"{item_token}.npy"), array)

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            list(pool.map(save_cached, pending_saves))
    linked = _link_baseline(base_actions, pred_dir, base_tokens) if args.link_baseline else 0
    active_tokens = sorted(plans)
    with open(
        os.path.join(args.out, "filters", "active_tokens.yaml"),
        "w",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump({"tokens": active_tokens}, handle, sort_keys=False)
    summary = {
        "official_tokens": len(base_tokens),
        "active_tokens": len(active_tokens),
        "counts": {},
        "refiner_counts": {"used": len(active_tokens)},
        "delta_abs_mean": round(float(np.mean(delta_abs_means)), 5)
        if delta_abs_means
        else 0.0,
        "refine_scale_mean": round(float(np.mean(scale_means)), 4)
        if scale_means
        else 0.0,
        "linked_baseline": linked,
        "feature_cache": cache_path,
        "elapsed": round(time.time() - started, 1),
    }
    save_json(os.path.join(args.out, "refiner_summary.json"), summary, config=vars(args))
    log(f"summary={summary}")
    log("done")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--memory", default="")
    parser.add_argument("--index", default="")
    parser.add_argument("--base-actions", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--action-refiner", default="")
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    parser.add_argument("--beta-floor", type=float, default=0.6)
    parser.add_argument("--static-reference", type=float, default=0.5)
    parser.add_argument("--uncertainty-tau", type=float, default=1.5)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--frame-dt", type=float, default=0.5)
    parser.add_argument(
        "--speed-mode",
        choices=("scaled", "query", "memory", "hybrid", "uncertainty"),
        default="uncertainty",
    )
    parser.add_argument("--top-k-prototypes", type=int, default=0)
    parser.add_argument("--max-segment-candidates", type=int, default=1)
    parser.add_argument("--trajectory-modes", type=int, default=0)
    parser.add_argument("--trajectory-mode-distance", type=float, default=1.0)
    parser.add_argument("--trajectory-mode-speed-weight", type=float, default=0.5)
    parser.add_argument("--use-behavior-features", type=int, default=0)
    parser.add_argument("--refine-blend", type=float, default=1.0)
    parser.add_argument("--logvar-gate", type=int, default=0)
    parser.add_argument("--logvar-gate-scale", type=float, default=0.5)
    parser.add_argument("--link-baseline", type=int, default=1)
    parser.add_argument("--feature-cache", default="")
    parser.add_argument("--cache-only", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        OUTPUTS_ROOT, "memory", "trainval_3d_ssm_unified", "memory_index.json"
    )
    index_path = args.index or clip_index_path("test")
    base_actions = args.base_actions or os.path.join(
        OUTPUTS_ROOT, "official_eval", "navtest", "pred_actions"
    )
    out_dir = args.out or os.path.join(OUTPUTS_ROOT, "evaluation", "navtest_action")
    action_refiner = args.action_refiner or os.path.join(
        OUTPUTS_ROOT, "injection", "action_refiner", "adapter.pt"
    )
    pred_dir = os.path.join(out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "filters"), exist_ok=True)

    import torch

    torch.set_num_threads(1)
    from memwam.injection.action_refiner import (
        aggregate_memory_latent_features,
        build_metadata_features,
        collect_prototype_clips,
        load_action_refiner,
    )

    refiner_paths = _resolve_refiner_paths(action_refiner)
    if not refiner_paths:
        raise FileNotFoundError(f"no refiner checkpoints found: {action_refiner}")
    loaded_refiners = [
        load_action_refiner(path, device="cpu") for path in refiner_paths
    ]
    refiners = [item[0] for item in loaded_refiners]
    refiner_config = loaded_refiners[0][1]
    feature_dims = {int(item[1].get("feature_dim", 0)) for item in loaded_refiners}
    if len(feature_dims) != 1:
        raise ValueError(f"refiner feature dimensions mismatch: {sorted(feature_dims)}")
    memory = load_memory(memory_path)
    memory_config_values = dict(memory.get("config", {}))
    memory_config_values["min_retrieval_score"] = float(args.min_retrieval_score)
    memory_config_values["max_segment_candidates"] = int(args.max_segment_candidates)
    if int(args.top_k_prototypes) > 0:
        memory_config_values["top_k_prototypes"] = int(args.top_k_prototypes)
    if int(args.trajectory_modes) > 0:
        memory_config_values["trajectory_modes"] = int(args.trajectory_modes)
    memory_config_values["trajectory_mode_distance"] = float(
        args.trajectory_mode_distance
    )
    memory_config_values["trajectory_mode_speed_weight"] = float(
        args.trajectory_mode_speed_weight
    )
    memory_config = MemoryConfig.from_mapping(memory_config_values)
    memory_root = os.path.dirname(os.path.abspath(memory_path))
    sidecar_quality = load_static_memory_quality(memory_root)
    log(
        f"memory={memory_path} index={index_path} base={base_actions} out={out_dir} "
        f"refiners={len(refiners)} paths={refiner_paths} "
        f"params={sum(p.numel() for refiner in refiners for p in refiner.parameters())} "
        f"feature_dim={refiner_config.get('feature_dim')}"
    )
    with open(index_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    base_tokens = sorted(
        name[:-4]
        for name in os.listdir(base_actions)
        if name.endswith(".npy")
    )
    token_set = set(base_tokens)
    entries_by_token = {}
    for log_name in sorted(raw):
        for entry in raw[log_name]:
            token = str(entry["token"])
            if token in token_set and token not in entries_by_token:
                entries_by_token[token] = (log_name, entry)
    log(f"official tokens={len(base_tokens)} matched_entries={len(entries_by_token)}")
    if args.feature_cache and os.path.isfile(args.feature_cache) and not args.cache_only:
        log(f"using feature cache={args.feature_cache}")
        _write_cached_refinement(
            args=args,
            refiners=refiners,
            cache_path=args.feature_cache,
            base_actions=base_actions,
            base_tokens=base_tokens,
            pred_dir=pred_dir,
        )
        return

    clip_cache: dict = {}
    base_cache = {}
    start_status = time.time()
    if base_tokens:

        def load_base(token: str):
            path = os.path.join(base_actions, f"{token}.npy")
            if not os.path.isfile(path):
                return token, None
            return token, np.load(path).astype(np.float32).reshape(-1, 3)

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            for token, array in pool.map(load_base, base_tokens):
                if array is not None:
                    base_cache[token] = array
    log(f"loaded base actions={len(base_cache)} elapsed={time.time() - start_status:.1f}s")
    pending_saves = []
    plans = {}
    counts = {"abstain": 0, "no_prior": 0, "missing_entry": 0}
    refiner_counts = {"used": 0, "missing_fused": 0, "missing_base": 0, "error": 0}
    delta_abs_means = []
    scale_means = []
    cache_tokens = []
    cache_logs = []
    cache_features = []
    cache_base_phys = []
    cache_prior_norm = []
    cache_prior_weights = []
    cache_quality = []
    started = time.time()
    for index, token in enumerate(base_tokens):
        found = entries_by_token.get(token)
        if found is None:
            counts["missing_entry"] += 1
            continue
        log_name, entry = found
        query = {
            "pose": entry["pose"][:3],
            "ego": entry["ego"],
            "cmd": entry["cmd"],
            "log": log_name,
        }
        result = retrieve_memory(memory, query, memory_config, query_signature=None)
        if result.get("abstain"):
            counts["abstain"] += 1
            continue
        if args.speed_mode == "uncertainty":
            priors = memory_action_prior_modes(
                entry,
                result,
                horizon=args.horizon,
                frame_dt=args.frame_dt,
                speed_mode=args.speed_mode,
                uncertainty_tau=args.uncertainty_tau,
            )
            prior, prior_weights, _ = average_action_priors(
                priors, horizon=args.horizon
            )
        else:
            prior = memory_action_prior(
                entry,
                result,
                horizon=args.horizon,
                frame_dt=args.frame_dt,
                speed_mode=args.speed_mode,
            )
            prior_weights = (
                np.ones(int(args.horizon), dtype=np.float32)
                if prior is not None
                else None
            )
        if prior is None or prior_weights is None:
            counts["no_prior"] += 1
            continue
        _, gate_stats = scene_injection_gate(
            result,
            sidecar_quality,
            static_reference=args.static_reference,
            beta_floor=args.beta_floor,
        )
        refine_scale = float(gate_stats.get("quality", 1.0))
        prototypes = result.get("prototypes", [])
        clips = collect_prototype_clips(
            memory_root,
            prototypes,
            sidecar_quality,
            memory_config,
            max_prototypes=int(memory_config.top_k_prototypes),
            clip_cache=clip_cache,
        )
        if not clips:
            refiner_counts["missing_fused"] += 1
            continue
        base_phys = base_cache.get(token)
        if base_phys is None or base_phys.shape != (int(args.horizon), 3):
            refiner_counts["missing_base"] += 1
            continue
        try:
            latent_feature = aggregate_memory_latent_features(
                [
                    (clip["latents"], clip["reliability"], clip["weight"])
                    for clip in clips
                ],
                retime=result.get("retime", []),
                retime_frames=memory_config.frames,
            )
            _, effective_side = static_memory_quality(result, sidecar_quality)
            include_behavior = bool(args.use_behavior_features)
            metadata = build_metadata_features(
                confidence=result.get("confidence", {}),
                geometry=result.get("geometry", {}),
                entry=entry,
                sidecar_stats=effective_side,
                behavior_features=(
                    behavior_feature_vector(
                        result, entry, horizon=args.horizon, frame_dt=args.frame_dt
                    )
                    if include_behavior
                    else None
                ),
                include_behavior=include_behavior,
            )
            features = torch.cat(
                [
                    latent_feature,
                    torch.from_numpy(metadata).reshape(1, -1),
                ],
                dim=-1,
            )
            base_norm = normalize_action_poses(base_phys)
            prior_norm = normalize_action_poses(prior)
            weight_array = np.asarray(prior_weights, dtype=np.float32)
            if args.feature_cache:
                cache_tokens.append(token)
                cache_logs.append(log_name)
                cache_features.append(features[0].numpy().astype(np.float16))
                cache_base_phys.append(base_phys.astype(np.float32))
                cache_prior_norm.append(prior_norm.astype(np.float32))
                cache_prior_weights.append(weight_array.astype(np.float32))
                cache_quality.append(float(refine_scale))
            if args.cache_only:
                plans[token] = {"refine_scale": refine_scale, "delta_abs_mean": 0.0}
                refiner_counts["used"] += 1
                continue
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
                "refine_scale": refine_scale,
                "delta_abs_mean": float(np.mean(np.abs(delta_phys))),
            }
            refiner_counts["used"] += 1
            delta_abs_means.append(float(np.mean(np.abs(delta_phys))))
            scale_means.append(refine_scale)
        except Exception as error:
            refiner_counts["error"] += 1
            log(f"refiner error token={token}: {str(error)[:160]}")
        if (index + 1) % 500 == 0 or index + 1 == len(base_tokens):
            log(
                f"{index + 1}/{len(base_tokens)} used={refiner_counts['used']} "
                f"counts={counts} refiner={refiner_counts} "
                f"elapsed={time.time() - started:.0f}s"
            )

    if pending_saves:
        def save_one(item):
            item_token, array = item
            np.save(os.path.join(pred_dir, f"{item_token}.npy"), array)

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            list(pool.map(save_one, pending_saves))
        log(f"wrote predictions={len(pending_saves)}")
    if args.feature_cache and cache_tokens:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.feature_cache)), exist_ok=True
        )
        np.savez(
            args.feature_cache,
            tokens=np.asarray(cache_tokens),
            logs=np.asarray(cache_logs),
            features=np.stack(cache_features, axis=0),
            base_phys=np.stack(cache_base_phys, axis=0),
            prior_norm=np.stack(cache_prior_norm, axis=0),
            prior_weights=np.stack(cache_prior_weights, axis=0),
            quality=np.asarray(cache_quality, dtype=np.float32),
        )
        log(
            f"saved feature cache={args.feature_cache} tokens={len(cache_tokens)}"
        )
    if args.link_baseline:
        linked = _link_baseline(base_actions, pred_dir, base_tokens)
        log(f"linked baseline actions={linked}")
    active_tokens = sorted(plans)
    with open(
        os.path.join(out_dir, "filters", "active_tokens.yaml"),
        "w",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump({"tokens": active_tokens}, handle, sort_keys=False)
    summary = {
        "official_tokens": len(base_tokens),
        "active_tokens": len(active_tokens),
        "counts": counts,
        "refiner_counts": refiner_counts,
        "delta_abs_mean": round(float(np.mean(delta_abs_means)), 5)
        if delta_abs_means
        else 0.0,
        "refine_scale_mean": round(float(np.mean(scale_means)), 4)
        if scale_means
        else 0.0,
    }
    save_json(os.path.join(out_dir, "refiner_summary.json"), summary, config=vars(args))
    log(f"summary={summary}")
    log("done")


if __name__ == "__main__":
    main()
