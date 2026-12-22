"""Launch SimWAM action-expert FlowGRPO LoRA training with the PDM reward.

This module wraps the official ``simwam.runtime_grpo`` entry point so the
environment, checkpoint, hard-scene subset filter and PDM metric cache are
configured from memwam.rl presets instead of shell exports.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.paths import (
    NAVSIM_DATA_ROOT,
    NAVSIM_METRIC_CACHE,
    SIMWAM_ASSETS,
    SIMWAM_CHECKPOINT,
    SIMWAM_ROOT,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def configure_environment(
    *,
    data_root: str,
    simwam_root: str,
    assets_root: str,
    metric_cache: str,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(data_root, "maps"))
    os.environ.setdefault("NAVSIM_DEVKIT_ROOT", os.path.join(simwam_root, "navsim"))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", data_root)
    os.environ.setdefault(
        "NAVSIM_LOG_PATH", os.path.join(data_root, "navsim_logs", "trainval")
    )
    os.environ.setdefault(
        "NAVSIM_SENSOR_BLOBS_PATH",
        os.path.join(data_root, "sensor_blobs", "trainval"),
    )
    os.environ.setdefault(
        "NAVSIM_TEXT_EMBED_CACHE",
        os.path.join(assets_root, "text_embeds", "navsim"),
    )
    os.environ["NAVSIM_METRIC_CACHE_PATH"] = str(metric_cache)
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", assets_root)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    for path in (
        os.path.join(simwam_root, "src"),
        os.path.join(simwam_root, "navsim"),
    ):
        if path not in sys.path:
            sys.path.insert(0, path)


def ensure_metric_cache_index(metric_cache_root: str, out_dir: str) -> str:
    """Create a metadata-index shim that the official MetricCacheLoader accepts.

    The server cache uses the ``<log>/unknown/<token>/metric_cache.pkl`` tree
    while this NAVSIM devkit expects ``<root>/metadata/*.csv`` with one cache
    file path per line.  The shim only stores path strings, no metric data.
    """
    if os.path.isdir(os.path.join(metric_cache_root, "metadata")):
        return metric_cache_root
    shim_root = os.path.join(out_dir, "metric_cache_shim")
    metadata_dir = os.path.join(shim_root, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    paths = []
    for log_name in sorted(os.listdir(metric_cache_root)):
        unknown = os.path.join(metric_cache_root, log_name, "unknown")
        if not os.path.isdir(unknown):
            continue
        try:
            tokens = os.listdir(unknown)
        except OSError:
            continue
        for token in tokens:
            path = os.path.join(unknown, token, "metric_cache.pkl")
            if os.path.isfile(path):
                paths.append(path)
    csv_path = os.path.join(metadata_dir, "metric_cache.csv")
    with open(csv_path, "w", encoding="utf-8") as handle:
        handle.write("metric_cache_path\n")
        for path in paths:
            handle.write(path + "\n")
    log(f"metric cache shim written entries={len(paths)} csv={csv_path}")
    return shim_root


def build_overrides(args) -> list[str]:
    split_config = os.path.join(
        args.simwam_root,
        "navsim",
        "navsim",
        "planning",
        "script",
        "config",
        "training",
        "default_train_val_test_log_split.yaml",
    )
    overrides = [
        f"output_dir={args.out}",
        "task=navsim_grpo_action_pdm_384x672_flowgrpo_lora",
        "wandb.enabled=false",
        "grpo.vis.enabled=false",
        f"batch_size={int(args.batch_size)}",
        f"num_workers={int(args.num_workers)}",
        f"seed={int(args.seed)}",
        f"learning_rate={float(args.lr)}",
        f"max_steps={int(args.max_steps)}",
        f"lr_warmup_steps={int(args.lr_warmup_steps)}",
        f"save_every={int(args.save_every)}",
        f"eval_every={int(args.eval_every)}",
        f"log_every={int(args.log_every)}",
        f"grpo.sample.group_size={int(args.group_size)}",
        f"grpo.sample.num_inference_steps={int(args.num_inference_steps)}",
        f"grpo.train.kl_beta={float(args.kl_beta)}",
        f"grpo.train.kl_dim_weights=[0.2,1.0,1.0]",
        f"grpo.reward.name={args.reward_name}",
        f"grpo.reward.metric_cache_path={args.metric_cache_effective}",
        f"grpo.eval.enabled={'true' if bool(args.eval_enabled) else 'false'}",
        f"grpo.eval.num_batches={int(args.eval_batches)}",
        f"model.checkpoint_path={args.checkpoint}",
        "model.skip_dit_load_from_pretrain=true",
        f"data.train.navsim_log_path={os.path.join(args.data_root, 'navsim_logs', 'trainval')}",
        f"data.train.sensor_blobs_path={os.path.join(args.data_root, 'sensor_blobs', 'trainval')}",
        f"data.train.text_embedding_cache_dir={os.path.join(args.assets, 'text_embeds', 'navsim')}",
        f"data.train.scene_filter={args.filter}",
        f"data.train.split_config_path={split_config}",
        "data.train.video_frame_mode=current_only",
        "data.train.num_frames=1",
        f"grpo.reward.progress_weight={float(args.reward_progress_weight)}",
        f"grpo.reward.ttc_weight={float(args.reward_ttc_weight)}",
        f"grpo.reward.comfortable_weight={float(args.reward_comfortable_weight)}",
        f"grpo.train.submetric_adv.enabled={'true' if bool(args.submetric_adv) else 'false'}",
        f"grpo.train.submetric_adv.nc_weight={float(args.submetric_nc_weight)}",
        f"grpo.train.submetric_adv.dac_weight={float(args.submetric_dac_weight)}",
        f"grpo.train.submetric_adv.ep_weight={float(args.submetric_ep_weight)}",
        f"grpo.train.submetric_adv.ttc_weight={float(args.submetric_ttc_weight)}",
        f"grpo.train.submetric_adv.comfort_weight={float(args.submetric_comfort_weight)}",
    ]
    if args.resume:
        overrides.append(f"resume={args.resume}")
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--simwam-root", default=SIMWAM_ROOT)
    parser.add_argument("--assets", default=SIMWAM_ASSETS)
    parser.add_argument("--metric-cache", default=NAVSIM_METRIC_CACHE)
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument(
        "--filter", default="outputs/memwam/rl_data/hard_subset_filter.yaml"
    )
    parser.add_argument("--out", default="outputs/memwam/rl_runs/smoke")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lr-warmup-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--kl-beta", type=float, default=50.0)
    parser.add_argument("--reward-name", default="pdm")
    parser.add_argument("--reward-progress-weight", type=float, default=10.0)
    parser.add_argument("--reward-ttc-weight", type=float, default=5.0)
    parser.add_argument("--reward-comfortable-weight", type=float, default=2.0)
    parser.add_argument("--eval-enabled", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--resume", default="")
    parser.add_argument("--submetric-adv", type=int, default=0)
    parser.add_argument("--submetric-nc-weight", type=float, default=1.5)
    parser.add_argument("--submetric-dac-weight", type=float, default=1.0)
    parser.add_argument("--submetric-ep-weight", type=float, default=0.25)
    parser.add_argument("--submetric-ttc-weight", type=float, default=0.75)
    parser.add_argument("--submetric-comfort-weight", type=float, default=0.25)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "data_root",
        "simwam_root",
        "assets",
        "metric_cache",
        "checkpoint",
        "filter",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    if not os.path.isfile(args.filter):
        raise FileNotFoundError(f"hard subset filter not found: {args.filter}")
    configure_environment(
        data_root=args.data_root,
        simwam_root=args.simwam_root,
        assets_root=args.assets,
        metric_cache=args.metric_cache,
    )
    from hydra import compose, initialize_config_dir

    from simwam.runtime_grpo import run_grpo_training
    from simwam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    os.makedirs(args.out, exist_ok=True)
    args.metric_cache_effective = ensure_metric_cache_index(args.metric_cache, args.out)
    overrides = build_overrides(args)
    log(f"composing SimWAM GRPO overrides={len(overrides)} out={args.out}")
    with initialize_config_dir(
        config_dir=os.path.join(args.simwam_root, "configs"),
        version_base="1.3",
    ):
        cfg = compose(config_name="train_grpo", overrides=overrides)
    run_grpo_training(cfg)


if __name__ == "__main__":
    main()
