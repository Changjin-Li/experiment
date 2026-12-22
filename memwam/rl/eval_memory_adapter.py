"""Evaluate a memory-token-adapter checkpoint on navtest with official PDM scoring."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.paths import (
    NAVSIM_DATA_ROOT,
    SIMWAM_ASSETS,
    SIMWAM_CHECKPOINT,
    SIMWAM_ROOT,
)
from memwam.rl.eval_subset import (
    _configure_env,
    _load_eval_module,
    _write_filter,
    log,
)
from memwam.injection.memory_token_adapter.adapter import (
    MemoryTokenAdapter,
    attach_memory_adapter,
    load_memory_bank,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument(
        "--out",
        default="outputs/memwam/memory_token_adapter/navtest_eval_frozen_lora_memory_prior_large",
    )
    parser.add_argument("--rows", default="outputs/baseline/navtest_action/rows.jsonl")
    parser.add_argument(
        "--features", default="outputs/evaluation/navtest_action_features.npz"
    )
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--simwam-root", default=SIMWAM_ROOT)
    parser.add_argument("--assets", default=SIMWAM_ASSETS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--data-workers", type=int, default=8)
    parser.add_argument("--prefetch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--split", default="navtest", choices=("navtest", "navtrain"))
    parser.add_argument("--skip-score", type=int, default=0)
    parser.add_argument("--adapter-feature-dim", type=int, default=7055)
    parser.add_argument("--adapter-tokens", type=int, default=16)
    parser.add_argument("--adapter-prior-horizon", type=int, default=8)
    parser.add_argument("--adapter-encoder-hidden", type=int, default=1024)
    parser.add_argument("--adapter-encoder-blocks", type=int, default=3)
    parser.add_argument("--adapter-token-blocks", type=int, default=3)
    parser.add_argument("--adapter-attn-heads", type=int, default=16)
    parser.add_argument("--adapter-attn-head-dim", type=int, default=64)
    parser.add_argument("--adapter-max-residual", type=float, default=0.0005)
    parser.add_argument("--residual-bound-override", type=float, default=-1.0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "out",
        "rows",
        "features",
        "data_root",
        "simwam_root",
        "assets",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(args.out, exist_ok=True)
    with open(args.rows, "r", encoding="utf-8") as handle:
        rows = {
            str(item["token"]): item
            for item in (json.loads(line) for line in handle if line.strip())
        }
    tokens = list(rows)
    rng = np.random.default_rng(int(args.seed))
    shuffled = list(tokens)
    rng.shuffle(shuffled)
    if int(args.stride) > 0:
        selected = sorted(shuffled[:: int(args.stride)])
    elif int(args.limit) > 0:
        selected = sorted(shuffled[: int(args.limit)])
    else:
        selected = sorted(tokens)
    logs = sorted({str(rows[token]["log"]) for token in selected})
    log(f"subset tokens={len(selected)} logs={len(logs)}")
    filter_path = os.path.join(args.out, "filters", "navtest_subset.yaml")
    split_path = os.path.join(args.out, "filters", "navtest_logs.yaml")
    split_logs_key = "train_logs" if args.split == "navtrain" else "test_logs"
    _write_filter(filter_path, split_path, logs, selected, split_logs_key)
    pred_dir = os.path.join(args.out, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    _configure_env(args.data_root, args.simwam_root, args.assets, args.split)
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
        f"EVALUATION.output_dir={os.path.join(args.out, 'official_eval')}",
        f"EVALUATION.action_output_dir={pred_dir}",
        f"EVALUATION.navsim_root={args.data_root}",
        f"EVALUATION.split={args.split}",
        f"EVALUATION.split_logs_key={split_logs_key}",
        f"EVALUATION.scene_filter={filter_path}",
        "EVALUATION.save_videos=false",
        "EVALUATION.save_actions=true",
        f"EVALUATION.num_inference_steps={int(args.num_inference_steps)}",
        f"EVALUATION.seed={int(args.eval_seed)}",
    ]
    memory_bank = load_memory_bank(args.features)
    with initialize_config_dir(
        config_dir=os.path.join(args.simwam_root, "configs"), version_base="1.3"
    ):
        cfg = compose(config_name="sim_navsim", overrides=overrides)
        eval_module._ensure_eval_defaults(cfg)
        model_device = eval_module._resolve_eval_device(cfg)
        model_dtype = eval_module._mixed_precision_to_model_dtype(
            cfg.get("mixed_precision", "bf16")
        )
        model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
        adapter = MemoryTokenAdapter(
            hidden_dim=int(model.action_expert.hidden_dim),
            num_layers=len(model.action_expert.blocks),
            feature_dim=int(args.adapter_feature_dim),
            num_tokens=int(args.adapter_tokens),
            prior_max_horizon=int(args.adapter_prior_horizon),
            encoder_hidden=int(args.adapter_encoder_hidden),
            encoder_blocks=int(args.adapter_encoder_blocks),
            token_blocks=int(args.adapter_token_blocks),
            attn_heads=int(args.adapter_attn_heads),
            attn_head_dim=int(args.adapter_attn_head_dim),
            max_residual=float(args.adapter_max_residual),
        ).to(device=model_device)
        adapter.feature_mean.data = adapter.feature_mean.data.float()
        adapter.feature_std.data = adapter.feature_std.data.float()
        runtime = attach_memory_adapter(
            model,
            adapter,
            memory_bank,
            enable_training_hooks=False,
            enable_eval_hooks=True,
        )
        eval_module._load_model_checkpoint(model, str(cfg.ckpt))
        model = model.to(model_device).eval()
        adapter.eval()
        if float(args.residual_bound_override) > 0.0:
            adapter.max_residual = float(args.residual_bound_override)
        log(
            "adapter loaded layer_o_absmax=%.6g residual_bound=%.6g"
            % (
                max(
                    float(layer.o_proj.weight.float().abs().max().item())
                    for layer in adapter.layers
                ),
                float(adapter.max_residual),
            )
        )
        dataset = eval_module._build_eval_dataset(cfg)
        log(f"dataset tokens={len(dataset)} memory_bank={len(memory_bank['tokens'])}")
        import torch

        from memwam.injection.action_memory import infer_action_with_memory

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

        started = time.time()
        written = 0
        t_build = 0.0
        t_model = 0.0
        t_save = 0.0
        batch_size = max(int(args.batch_size), 1)
        if batch_size <= 1:
            for index, sample in iter_samples():
                token = str(sample["token"])
                target_path = os.path.join(pred_dir, f"{token}.npy")
                if os.path.exists(target_path):
                    del sample
                    continue
                action_horizon = int(sample["action"].shape[0])
                num_video_frames = int(sample["video"].shape[1])
                mark = time.time()
                built = eval_module._build_infer_kwargs(
                    model=model,
                    sample=sample,
                    cfg=cfg,
                    action_horizon=action_horizon,
                    num_video_frames=num_video_frames,
                )
                kwargs = built["kwargs"]
                t_build += time.time() - mark
                mark = time.time()
                runtime.set_eval_tokens([token], model_device)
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
                        tiled=bool(kwargs.get("tiled")),
                    )
                runtime.clear_eval_memory()
                t_model += time.time() - mark
                mark = time.time()
                denorm = dataset.denormalize_action(output["action"].unsqueeze(0))
                np.save(target_path, denorm[0].numpy().astype(np.float32))
                t_save += time.time() - mark
                written += 1
                if (index + 1) % 25 == 0 or index == len(dataset) - 1:
                    elapsed = time.time() - started
                    log(
                        f"{index + 1}/{len(dataset)} written={written} "
                        f"elapsed={elapsed:.0f}s build={t_build:.0f}s "
                        f"model={t_model:.0f}s save={t_save:.0f}s"
                    )
                del sample, output, kwargs
        else:
            from memwam.rl.batched_infer import infer_action_batch

            pending = []

            def flush_batch():
                nonlocal written, t_model, t_save
                if not pending:
                    return
                mark = time.time()
                input_images = torch.cat(
                    [item["kwargs"]["input_image"] for item in pending], dim=0
                )
                context_tensors = []
                mask_tensors = []
                for item in pending:
                    context_value = item["kwargs"]["context"]
                    mask_value = item["kwargs"]["context_mask"]
                    if context_value.ndim == 2:
                        context_value = context_value.unsqueeze(0)
                    if mask_value.ndim == 1:
                        mask_value = mask_value.unsqueeze(0)
                    context_tensors.append(context_value)
                    mask_tensors.append(mask_value)
                contexts = torch.cat(context_tensors, dim=0)
                context_masks = torch.cat(mask_tensors, dim=0)
                proprios = None
                if pending[0]["kwargs"].get("proprio") is not None:
                    proprios = torch.stack(
                        [item["kwargs"]["proprio"] for item in pending], dim=0
                    )
                runtime.set_eval_tokens(
                    [str(item["token"]) for item in pending], model_device
                )
                actions = infer_action_batch(
                    model,
                    input_images=input_images,
                    contexts=contexts,
                    context_masks=context_masks,
                    proprios=proprios,
                    action_horizon=int(pending[0]["action_horizon"]),
                    prior_norm=None,
                    beta=None,
                    num_inference_steps=int(
                        pending[0]["kwargs"]["num_inference_steps"]
                    ),
                    seed=int(pending[0]["kwargs"]["seed"]),
                    rand_device=str(pending[0]["kwargs"]["rand_device"]),
                    tiled=bool(pending[0]["kwargs"].get("tiled")),
                )
                runtime.clear_eval_memory()
                t_model += time.time() - mark
                mark = time.time()
                denorm = dataset.denormalize_action(actions)
                for offset, item in enumerate(pending):
                    token = item["token"]
                    np.save(
                        os.path.join(pred_dir, f"{token}.npy"),
                        denorm[offset].numpy().astype(np.float32),
                    )
                    written += 1
                t_save += time.time() - mark
                pending.clear()

            for index, sample in iter_samples():
                token = str(sample["token"])
                target_path = os.path.join(pred_dir, f"{token}.npy")
                if os.path.exists(target_path):
                    del sample
                    continue
                action_horizon = int(sample["action"].shape[0])
                num_video_frames = int(sample["video"].shape[1])
                mark = time.time()
                built = eval_module._build_infer_kwargs(
                    model=model,
                    sample=sample,
                    cfg=cfg,
                    action_horizon=action_horizon,
                    num_video_frames=num_video_frames,
                )
                kwargs = built["kwargs"]
                t_build += time.time() - mark
                pending.append(
                    {
                        "token": token,
                        "action_horizon": action_horizon,
                        "kwargs": kwargs,
                    }
                )
                del sample
                if len(pending) >= batch_size:
                    flush_batch()
                    elapsed = time.time() - started
                    log(
                        f"{index + 1}/{len(dataset)} written={written} "
                        f"elapsed={elapsed:.0f}s build={t_build:.0f}s "
                        f"model={t_model:.0f}s save={t_save:.0f}s"
                    )
            flush_batch()
            elapsed = time.time() - started
            log(
                f"{len(dataset)}/{len(dataset)} written={written} "
                f"elapsed={elapsed:.0f}s build={t_build:.0f}s "
                f"model={t_model:.0f}s save={t_save:.0f}s"
            )
    if bool(args.skip_score):
        log(f"skip scoring; predictions written to {pred_dir}")
        return
    token_log = {token: str(rows[token]["log"]) for token in selected}

    def load_prediction(token: str):
        path = os.path.join(pred_dir, f"{token}.npy")
        if not os.path.isfile(path):
            return None
        return (
            token_log[token],
            token,
            None,
            np.load(path).astype(np.float32),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        loaded = list(pool.map(load_prediction, selected))
    pending = [item for item in loaded if item is not None]
    log(f"scoring predictions={len(pending)}")
    scored = {}
    with PdmPool("test", workers=int(args.workers)) as pool:
        for offset in range(0, len(pending), 32):
            batch = pending[offset : offset + 32]
            for (_, token, _, _), result in zip(batch, pool.score(batch)):
                scored[token] = result
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as handle:
        for token in selected:
            if token in scored:
                row = {"token": token, "log": token_log[token], **scored[token]}
                handle.write(json.dumps(row) + "\n")
    keys = ("pdms", "nc", "dac", "ep", "ttc", "comfort")
    summary = {
        "tokens": len(selected),
        "scored": len(scored),
        "checkpoint": args.checkpoint,
    }
    new_rows = [scored[token] for token in selected if token in scored]
    base_rows = [rows[token] for token in selected if token in scored]
    for key in keys:
        summary[key] = round(float(np.mean([row[key] for row in new_rows])), 5)
        summary[f"base_{key}"] = round(
            float(np.mean([row[key] for row in base_rows])), 5
        )
        diff = np.asarray(
            [row[key] - base[key] for row, base in zip(new_rows, base_rows)],
            dtype=np.float64,
        )
        summary[f"delta_{key}"] = round(float(diff.mean()), 6)
        summary[f"se_{key}"] = (
            round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 6)
            if len(diff) > 1
            else 0.0
        )
        summary[f"wins_{key}"] = int((diff > 1e-9).sum())
        summary[f"losses_{key}"] = int((diff < -1e-9).sum())
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
