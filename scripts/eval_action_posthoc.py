"""Post-hoc cross-modal memory refinement of frozen SimWAM action predictions.

The frozen SimWAM action proposal is kept unchanged; a lightweight trained
refiner predicts a reliability-gated physical residual from SSM memory latent
features, the retrieved geometric prior and the proposal itself.  Predictions
for scenes without a memory refinement fall back to the baseline proposals.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.injection.action_memory import (
    load_static_memory_quality,
    memory_action_prior,
    memory_action_prior_uncertainty,
    normalize_action_poses,
    scene_injection_gate,
    static_memory_quality,
)
from dcrm.memory import MemoryConfig, load_memory, retrieve_memory
from dcrm.paths import OUTPUTS_ROOT, clip_index_path


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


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
    parser.add_argument("--refine-blend", type=float, default=1.0)
    parser.add_argument("--link-baseline", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        OUTPUTS_ROOT, "memory", "trainval_3d_ssm_active", "memory_index.json"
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
    from dcrm.injection.action_refiner import (
        build_refiner_features,
        load_action_refiner,
        resolve_fused_clip_path,
    )

    refiner, refiner_config = load_action_refiner(action_refiner, device="cpu")
    memory = load_memory(memory_path)
    memory_config_values = dict(memory.get("config", {}))
    memory_config_values["min_retrieval_score"] = float(args.min_retrieval_score)
    memory_config = MemoryConfig.from_mapping(memory_config_values)
    memory_root = os.path.dirname(os.path.abspath(memory_path))
    sidecar_quality = load_static_memory_quality(memory_root)
    log(
        f"memory={memory_path} index={index_path} base={base_actions} out={out_dir} "
        f"refiner={action_refiner} params={sum(p.numel() for p in refiner.parameters())} "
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

    plans = {}
    counts = {"abstain": 0, "no_prior": 0, "missing_entry": 0}
    refiner_counts = {"used": 0, "missing_fused": 0, "missing_base": 0, "error": 0}
    delta_abs_means = []
    scale_means = []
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
            prior, prior_weights, _ = memory_action_prior_uncertainty(
                entry,
                result,
                horizon=args.horizon,
                frame_dt=args.frame_dt,
                speed_mode=args.speed_mode,
                uncertainty_tau=args.uncertainty_tau,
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
        if prior is None:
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
        clip_path = str(prototypes[0].get("clip_path", "")) if prototypes else ""
        fused_path = resolve_fused_clip_path(
            memory_root, clip_path, sidecar_quality.get(clip_path), memory_config
        )
        if fused_path is None:
            refiner_counts["missing_fused"] += 1
            continue
        base_path = os.path.join(base_actions, f"{token}.npy")
        if not os.path.isfile(base_path):
            refiner_counts["missing_base"] += 1
            continue
        try:
            base_phys = np.load(base_path).astype(np.float32).reshape(-1, 3)
            if base_phys.shape != (int(args.horizon), 3):
                refiner_counts["missing_base"] += 1
                continue
            with np.load(fused_path) as data:
                latents = np.asarray(data["latents"], dtype=np.float32)
                reliability = (
                    np.asarray(data["reliability"], dtype=np.float32)
                    if "reliability" in data.files
                    else None
                )
            _, effective_side = static_memory_quality(result, sidecar_quality)
            features = build_refiner_features(
                latents,
                reliability,
                retime=result.get("retime", []),
                retime_frames=memory_config.frames,
                confidence=result.get("confidence", {}),
                geometry=result.get("geometry", {}),
                entry=entry,
                sidecar_stats=effective_side,
            )
            base_norm = normalize_action_poses(base_phys)
            prior_norm = normalize_action_poses(prior)
            weight_array = np.asarray(prior_weights, dtype=np.float32)
            with torch.no_grad():
                out = refiner(
                    features,
                    torch.from_numpy(base_norm).unsqueeze(0),
                    torch.from_numpy(prior_norm).unsqueeze(0),
                    torch.from_numpy(weight_array).unsqueeze(0),
                )
            delta_phys = out["delta_phys"][0].cpu().numpy()
            corrected = (
                base_phys + float(args.refine_blend) * refine_scale * delta_phys
            ).astype(np.float32)
            np.save(os.path.join(pred_dir, f"{token}.npy"), corrected)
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

    if args.link_baseline:
        linked = 0
        for token in base_tokens:
            target = os.path.join(pred_dir, f"{token}.npy")
            if os.path.exists(target):
                continue
            source = os.path.join(base_actions, f"{token}.npy")
            if not os.path.exists(source):
                continue
            try:
                os.link(source, target)
            except OSError:
                with open(source, "rb") as f_in, open(target, "wb") as f_out:
                    f_out.write(f_in.read())
            linked += 1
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
