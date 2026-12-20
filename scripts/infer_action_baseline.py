"""Generate frozen SimWAM baseline action predictions for trainval memory scenes.

The baseline trajectories serve as anchors for the cross-modal action refiner.
The script reuses the official NAVSIM dataset and SimWAM action-only inference
settings (20 steps, seed 0) and saves physical ego-frame trajectories in the
same ``pred_actions/<token>.npy`` format used by the official evaluator.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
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

from memwam.experiments.config import apply_defaults
from memwam.injection.action_memory import infer_action_with_memory
from memwam.paths import (
    NAVSIM_DATA_ROOT,
    OUTPUTS_ROOT,
    SIMWAM_ASSETS,
    SIMWAM_CHECKPOINT,
    SIMWAM_ROOT,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _configure_env(data_root: str, simwam_root: str, assets_root: str) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(data_root, "maps"))
    os.environ.setdefault("NAVSIM_DEVKIT_ROOT", os.path.join(simwam_root, "navsim"))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", data_root)
    os.environ.setdefault("NAVSIM_LOG_PATH", os.path.join(data_root, "navsim_logs", "trainval"))
    os.environ.setdefault(
        "NAVSIM_SENSOR_BLOBS_PATH", os.path.join(data_root, "sensor_blobs", "trainval")
    )
    os.environ.setdefault(
        "NAVSIM_TEXT_EMBED_CACHE", os.path.join(assets_root, "text_embeds", "navsim")
    )
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", assets_root)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("NAVSIM_SPLIT", "navtrain")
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


class _QuotedDumper(yaml.SafeDumper):
    pass


_QuotedDumper.add_representer(
    str,
    lambda dumper, data: dumper.represent_scalar(
        "tag:yaml.org,2002:str", data, style="'"
    ),
)


def _write_token_filter(
    filter_path: str,
    split_path: str,
    logs: list[str],
    tokens: list[str],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filter_path)), exist_ok=True)
    with open(filter_path, "w", encoding="utf-8") as handle:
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
            Dumper=_QuotedDumper,
            sort_keys=False,
        )
    with open(split_path, "w", encoding="utf-8") as handle:
        yaml.dump(
            {"trainval_logs": logs},
            handle,
            Dumper=_QuotedDumper,
            sort_keys=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--cache", default="")
    parser.add_argument("--tokens", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--simwam-root", default=SIMWAM_ROOT)
    parser.add_argument("--assets", default=SIMWAM_ASSETS)
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--data-workers", type=int, default=4)
    parser.add_argument("--prefetch", type=int, default=16)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--log-shard-index", type=int, default=0)
    parser.add_argument("--num-log-shards", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    cache_path = args.cache or os.path.join(
        OUTPUTS_ROOT, "injection", "action_refiner", "trainval_features.npz"
    )
    out_dir = args.out or os.path.join(
        OUTPUTS_ROOT, "injection", "action_trainval_baseline"
    )
    pred_dir = os.path.join(out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    with np.load(cache_path, allow_pickle=True) as data:
        tokens = [str(value) for value in data["tokens"].tolist()]
        logs = [str(value) for value in data["logs"].tolist()]
    if args.tokens:
        with open(args.tokens, "r", encoding="utf-8") as handle:
            tokens = json.load(handle)
        if not logs:
            raise ValueError("token list requires logs for the scene filter")
    log_pairs = sorted({(log_name, token) for log_name, token in zip(logs, tokens)})
    if not args.tokens:
        log_pairs = [
            (log_name, token)
            for log_name, token in log_pairs
            if not os.path.exists(os.path.join(pred_dir, f"{token}.npy"))
        ]
    if int(args.num_shards) > 1:
        def shard_of(token: str) -> int:
            digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
            return int(digest[:8], 16) % int(args.num_shards)

        log_pairs = [
            pair
            for pair in log_pairs
            if shard_of(pair[1]) == int(args.shard_index)
        ]
    if int(args.num_log_shards) > 1:
        def log_shard_of(log_name: str) -> int:
            digest = hashlib.sha1(log_name.encode("utf-8")).hexdigest()
            return int(digest[:8], 16) % int(args.num_log_shards)

        log_pairs = [
            pair
            for pair in log_pairs
            if log_shard_of(pair[0]) == int(args.log_shard_index)
        ]
    tokens = sorted({token for _, token in log_pairs})
    if args.limit:
        tokens = tokens[: args.limit]
    token_set = set(tokens)
    log_names = sorted(
        {log_name for log_name, token in log_pairs if token in token_set}
    )
    suffix_parts = []
    if int(args.num_shards) > 1:
        suffix_parts.append(f"shard{int(args.shard_index)}of{int(args.num_shards)}")
    if int(args.num_log_shards) > 1:
        suffix_parts.append(
            f"log{int(args.log_shard_index)}of{int(args.num_log_shards)}"
        )
    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    filter_path = os.path.join(
        out_dir, "filters", f"trainval_tokens{suffix}.yaml"
    )
    split_path = os.path.join(out_dir, "filters", f"trainval_logs{suffix}.yaml")
    _write_token_filter(filter_path, split_path, log_names, tokens)
    log(
        f"tokens={len(tokens)} logs={len(log_names)} out={out_dir} "
        f"shard={args.shard_index}/{args.num_shards} cache={cache_path}"
    )

    _configure_env(args.data_root, args.simwam_root, args.assets)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    eval_module = _load_eval_module(args.simwam_root)
    overrides = [
        "task=navsim_uncond_front_384x672_1e-4",
        f"ckpt={args.checkpoint}",
        "model.skip_dit_load_from_pretrain=true",
        "data.train.video_frame_mode=current_only",
        "data.train.num_frames=1",
        f"data.train.split_config_path={split_path}",
        f"EVALUATION.output_dir={os.path.join(out_dir, 'official_eval')}",
        f"EVALUATION.action_output_dir={pred_dir}",
        f"EVALUATION.navsim_root={args.data_root}",
        "EVALUATION.split=navtrain",
        "EVALUATION.split_logs_key=trainval_logs",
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
        import torch

        started = time.time()
        written = 0
        workers = max(int(args.data_workers), 1)
        prefetch = max(int(args.prefetch), 1)

        def load_sample(index: int):
            return index, dataset[index]

        def iter_samples():
            if workers <= 1:
                for index in range(len(dataset)):
                    yield load_sample(index)
                return
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                next_index = 0
                pending = {}
                for _ in range(min(prefetch, len(dataset))):
                    pending[next_index] = pool.submit(load_sample, next_index)
                    next_index += 1
                completed = 0
                while completed < len(dataset):
                    future = pending.pop(completed)
                    yield future.result()
                    completed += 1
                    if next_index < len(dataset):
                        pending[next_index] = pool.submit(load_sample, next_index)
                        next_index += 1

        for index, sample in iter_samples():
            token = str(sample["token"])
            target_path = os.path.join(pred_dir, f"{token}.npy")
            if os.path.exists(target_path):
                del sample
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
                    prior_norm=None,
                    beta=0.0,
                    num_inference_steps=int(kwargs["num_inference_steps"]),
                    seed=int(kwargs["seed"]),
                    rand_device=str(kwargs["rand_device"]),
                    tiled=bool(kwargs["tiled"]),
                )
            denorm = dataset.denormalize_action(output["action"].unsqueeze(0))
            np.save(target_path, denorm[0].numpy().astype(np.float32))
            written += 1
            if (index + 1) % 10 == 0 or index == len(dataset) - 1:
                elapsed = time.time() - started
                log(
                    f"{index + 1}/{len(dataset)} written={written} "
                    f"elapsed={elapsed:.0f}s "
                    f"rate={elapsed / max(index + 1, 1):.2f}s/scene"
                )
            del sample, output, kwargs
    log("done")


if __name__ == "__main__":
    main()
