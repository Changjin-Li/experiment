"""Evaluate action-side memory prior injection on the official NAVSIM navtest split.

The script builds a memory-conditioned action latent initialization from the
retrieved route geometry, runs SimWAM's official action-only inference with the
frozen checkpoint, saves ego-frame trajectories in the official ``pred_actions``
format, and can be followed by ``scripts/score_official_pdm.py`` to obtain
PDMS / NC / DAC / EP / TTC / comfort.

Scenes without a valid memory prior fall back to the official baseline action
predictions when ``--link-baseline 1`` is used.
"""

from __future__ import annotations

import argparse
import importlib.util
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
from dcrm.injection.action_memory import (
    infer_action_with_memory,
    load_static_memory_quality,
    memory_action_prior,
    memory_action_prior_uncertainty,
    normalize_action_poses,
    scene_injection_gate,
)
from dcrm.memory import MemoryConfig, load_memory, retrieve_memory
from dcrm.paths import (
    NAVSIM_DATA_ROOT,
    OUTPUTS_ROOT,
    SIMWAM_ASSETS,
    SIMWAM_CHECKPOINT,
    SIMWAM_ROOT,
    clip_index_path,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _quote_tokens(cfg_path: str, data_root: str, simwam_root: str, tokens: list[str]) -> str:
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(data_root, "maps"))
    from dcrm.data.navtest import navtest_log_names

    scene_cfg = os.path.join(
        simwam_root, "navsim", "navsim", "planning", "script", "config"
    )
    scene_filter = os.path.join(
        scene_cfg, "common", "train_test_split", "scene_filter", "navtest.yaml"
    )
    split_config = os.path.join(
        scene_cfg, "training", "default_train_val_test_log_split.yaml"
    )
    logs = navtest_log_names(split_config, "test_logs", scene_filter)

    class QuotedDumper(yaml.SafeDumper):
        pass

    QuotedDumper.add_representer(
        str,
        lambda dumper, data: dumper.represent_scalar(
            "tag:yaml.org,2002:str", data, style="'"
        ),
    )
    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as handle:
        yaml.dump(
            {
                "num_history_frames": 4,
                "num_future_frames": 10,
                "frame_interval": 1,
                "has_route": True,
                "max_scenes": None,
                "log_names": logs,
                "tokens": tokens,
            },
            handle,
            Dumper=QuotedDumper,
            sort_keys=False,
        )
    return cfg_path


def _configure_env(data_root: str, simwam_root: str, assets_root: str, split: str) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(data_root, "maps"))
    os.environ.setdefault("NAVSIM_DEVKIT_ROOT", os.path.join(simwam_root, "navsim"))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", data_root)
    subdir = "test" if split == "navtest" else "trainval"
    os.environ.setdefault("NAVSIM_LOG_PATH", os.path.join(data_root, "navsim_logs", subdir))
    os.environ.setdefault("NAVSIM_SENSOR_BLOBS_PATH", os.path.join(data_root, "sensor_blobs", subdir))
    os.environ.setdefault(
        "NAVSIM_TEXT_EMBED_CACHE", os.path.join(assets_root, "text_embeds", "navsim")
    )
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", assets_root)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("NAVSIM_SPLIT", split)
    for path in (os.path.join(simwam_root, "src"), os.path.join(simwam_root, "navsim")):
        if path not in sys.path:
            sys.path.insert(0, path)


def _load_eval_module(simwam_root: str):
    path = os.path.join(simwam_root, "experiments", "navsim", "eval_navsim.py")
    spec = importlib.util.spec_from_file_location("simwam_eval_navsim", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--memory", default="")
    parser.add_argument("--index", default="")
    parser.add_argument("--base-actions", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--simwam-root", default=SIMWAM_ROOT)
    parser.add_argument("--assets", default=SIMWAM_ASSETS)
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--split", default="navtest")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-retrieval-score", type=float, default=0.2)
    parser.add_argument("--beta-max", type=float, default=0.6)
    parser.add_argument("--beta-min", type=float, default=0.0)
    parser.add_argument(
        "--beta-gate",
        choices=("none", "score", "reliability", "scene"),
        default="none",
    )
    parser.add_argument("--beta-floor", type=float, default=0.6)
    parser.add_argument("--static-reference", type=float, default=0.5)
    parser.add_argument("--uncertainty-tau", type=float, default=1.5)
    parser.add_argument(
        "--speed-mode",
        choices=("scaled", "query", "memory", "hybrid", "uncertainty"),
        default="scaled",
    )
    parser.add_argument("--guidance-weight", type=float, default=0.0)
    parser.add_argument("--guidance-stop-sigma", type=float, default=0.0)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--frame-dt", type=float, default=0.5)
    parser.add_argument("--active-stride", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--link-baseline", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        OUTPUTS_ROOT, "memory", "trainval", "memory_index.json"
    )
    index_path = args.index or clip_index_path("test")
    base_actions = args.base_actions or os.path.join(
        OUTPUTS_ROOT, "official_eval", "navtest", "pred_actions"
    )
    out_dir = args.out or os.path.join(OUTPUTS_ROOT, "evaluation", "navtest_action")
    pred_dir = os.path.join(out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "filters"), exist_ok=True)

    memory = load_memory(memory_path)
    config_values = dict(memory.get("config", {}))
    config_values.update(vars(args))
    memory_config = MemoryConfig.from_mapping(config_values)
    memory_root = os.path.dirname(os.path.abspath(memory_path))
    sidecar_quality = load_static_memory_quality(memory_root)

    log(
        f"memory={memory_path} index={index_path} base={base_actions} out={out_dir} "
        f"sidecar_prototypes={len(sidecar_quality)}"
    )
    with open(index_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    base_tokens = sorted(name[:-4] for name in os.listdir(base_actions) if name.endswith(".npy"))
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
    for token in base_tokens:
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
        prior_weights = None
        prior_diagnostics = {}
        if args.speed_mode == "uncertainty":
            prior, prior_weights, prior_diagnostics = memory_action_prior_uncertainty(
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
            if prior is not None:
                prior_weights = np.ones(int(args.horizon), dtype=np.float32)
        if prior is None:
            counts["no_prior"] += 1
            continue
        beta = float(args.beta_max)
        confidence = result.get("confidence", {})
        gate_stats = {}
        if args.beta_gate == "scene":
            gate, gate_stats = scene_injection_gate(
                result,
                sidecar_quality,
                static_reference=args.static_reference,
                beta_floor=args.beta_floor,
            )
            beta *= gate
            if prior_weights is not None:
                beta *= float(np.mean(prior_weights))
        elif args.beta_gate == "score":
            span = max(1.0 - float(args.min_retrieval_score), 1e-6)
            beta *= float(
                np.clip(
                    (float(confidence.get("retrieval_score", 0.0)) - float(args.min_retrieval_score))
                    / span,
                    0.0,
                    1.0,
                )
            )
        elif args.beta_gate == "reliability":
            beta *= float(
                np.clip(float(confidence.get("segment_reliability", 0.0)), 0.0, 1.0)
            )
        beta = max(beta, float(args.beta_min))
        plans[token] = {
            "prior_norm": normalize_action_poses(prior),
            "beta": beta,
            "confidence": confidence,
            "prior_weights": (
                None if prior_weights is None else np.asarray(prior_weights, dtype=np.float32)
            ),
            "gate_stats": gate_stats,
            "prior_diagnostics": prior_diagnostics,
        }
    if plans:
        betas = [float(plan["beta"]) for plan in plans.values()]
        log(
            f"memory plans={len(plans)} counts={counts} "
            f"beta_mean={float(np.mean(betas)):.4f} "
            f"beta_min={float(np.min(betas)):.4f} beta_max={float(np.max(betas)):.4f}"
        )
    else:
        log(f"memory plans={len(plans)} counts={counts}")

    active_tokens = sorted(plans)
    if args.active_stride > 1:
        active_tokens = active_tokens[:: args.active_stride]
    if args.limit:
        active_tokens = active_tokens[: args.limit]
    pending_tokens = [
        token
        for token in active_tokens
        if not os.path.exists(os.path.join(pred_dir, f"{token}.npy"))
    ]
    log(
        f"active={len(active_tokens)} pending={len(pending_tokens)} "
        f"done={len(active_tokens) - len(pending_tokens)}"
    )

    if pending_tokens:
        _configure_env(
            args.data_root,
            args.simwam_root,
            args.assets,
            args.split,
        )
        filter_path = _quote_tokens(
            os.path.join(out_dir, "filters", "active_tokens.yaml"),
            args.data_root,
            args.simwam_root,
            pending_tokens,
        )
        import torch
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate

        eval_module = _load_eval_module(args.simwam_root)
        overrides = [
            "task=navsim_uncond_front_384x672_1e-4",
            f"ckpt={args.checkpoint}",
            "model.skip_dit_load_from_pretrain=true",
            "data.train.video_frame_mode=current_only",
            "data.train.num_frames=1",
            f"EVALUATION.output_dir={os.path.join(out_dir, 'official_eval')}",
            f"EVALUATION.action_output_dir={pred_dir}",
            f"EVALUATION.navsim_root={args.data_root}",
            f"EVALUATION.split={args.split}",
            f"EVALUATION.scene_filter={filter_path}",
            "EVALUATION.save_videos=false",
            "EVALUATION.save_actions=true",
            f"EVALUATION.num_inference_steps={int(args.num_inference_steps)}",
            f"EVALUATION.seed={int(args.seed)}",
        ]
        with initialize_config_dir(
            config_dir=os.path.join(args.simwam_root, "configs"),
            version_base="1.3",
        ):
            cfg = compose(config_name="sim_navsim", overrides=overrides)
        eval_module._ensure_eval_defaults(cfg)
        model_device = eval_module._resolve_eval_device(cfg)
        model_dtype = eval_module._mixed_precision_to_model_dtype(
            cfg.get("mixed_precision", "bf16")
        )
        model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
        eval_module._load_model_checkpoint(model, str(cfg.ckpt))
        model = model.to(model_device).eval()
        dataset = eval_module._build_eval_dataset(cfg)
        log(f"dataset tokens={len(dataset)} device={model_device}")
        started = time.time()
        for index in range(len(dataset)):
            sample = dataset[index]
            token = str(sample["token"])
            plan = plans.get(token)
            if plan is None:
                continue
            action_horizon = int(sample["action"].shape[0])
            num_video_frames = int(sample["video"].shape[1])
            built = eval_module._build_infer_kwargs(
                model=model,
                sample=sample,
                cfg=cfg,
                action_horizon=action_horizon,
                num_video_frames=num_video_frames,
            )
            kwargs = built["kwargs"]
            with torch.no_grad():
                output = infer_action_with_memory(
                    model,
                    input_image=kwargs["input_image"],
                    context=kwargs["context"],
                    context_mask=kwargs["context_mask"],
                    proprio=kwargs.get("proprio"),
                    action_horizon=action_horizon,
                    prior_norm=plan["prior_norm"],
                    beta=plan["beta"],
                    num_inference_steps=int(kwargs["num_inference_steps"]),
                    seed=int(kwargs["seed"]),
                    rand_device=str(kwargs["rand_device"]),
                    tiled=bool(kwargs["tiled"]),
                    guidance_weight=float(args.guidance_weight),
                    guidance_stop_sigma=float(args.guidance_stop_sigma),
                    prior_weights=plan.get("prior_weights"),
                )
            pred_action = output["action"]
            denorm = dataset.denormalize_action(pred_action.unsqueeze(0))
            np.save(
                os.path.join(pred_dir, f"{token}.npy"),
                denorm[0].numpy().astype(np.float32),
            )
            if (index + 1) % 10 == 0 or index == len(dataset) - 1:
                elapsed = time.time() - started
                log(
                    f"{index + 1}/{len(dataset)} elapsed={elapsed:.0f}s "
                    f"rate={elapsed / max(index + 1, 1):.2f}s/scene"
                )
            del sample, output, kwargs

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

    log("done")


if __name__ == "__main__":
    main()
