"""Evaluate video-memory-initialized SimWAM latent rollout on held-out val."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.data.packed import load_meta, split_records_by_log
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.memory.prototype.storage import load_static_structure_bank
from memwam.model.memory.prototype_retrieval import PrototypeLogIndex
from memwam.model.memory.static_injection import PSSFVideoMemoryRollout
from memwam.model.memory.static_structure import (
    StaticStructurePrototypeMemory,
)
from memwam.model.simwam.memory_init import (
    memory_video_state,
    rollout_video_latents_curve,
)
from memwam.paths import SIMWAM_CHECKPOINT


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def log(message: str, log_file: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if log_file:
        os.makedirs(
            os.path.dirname(os.path.abspath(log_file)), exist_ok=True
        )
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def build_video_model(config: dict, cfg: dict, device: torch.device):
    static_payload = torch.load(
        resolve(cfg["static_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    saved_cfg = dict(static_payload["config"])
    dims = dict(saved_cfg["model"])
    static_model = StaticStructurePrototypeMemory(
        d_model=int(saved_cfg["d_model"]),
        heads=4,
        dropout=0.05,
        key_dim=int(saved_cfg["key_dim"]),
        num_prototypes=int(saved_cfg["num_prototypes"]),
        latent_channels=int(dims["latent_channels"]),
        patch_t=int(dims["patch_t"]),
        patch_h=int(dims["patch_h"]),
        patch_w=int(dims["patch_w"]),
        latent_frames=int(dims["latent_frames"]),
        latent_height=int(dims["latent_height"]),
        latent_width=int(dims["latent_width"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
    )
    static_model.load_state_dict(static_payload["state_dict"], strict=True)
    query_encoder = static_model.encoder
    query_encoder.eval()
    for parameter in query_encoder.parameters():
        parameter.requires_grad_(False)
    bank = load_static_structure_bank(resolve(cfg["static_bank"]))
    bank_keys = torch.from_numpy(bank["keys"])
    bank_tokens = torch.from_numpy(bank["tokens"]).float()
    log_index = PrototypeLogIndex(
        bank["member_logs"],
        bank["member_proto"],
        bank_keys.shape[0],
    )
    model = PSSFVideoMemoryRollout(
        query_encoder=query_encoder,
        bank_keys=bank_keys,
        bank_tokens=bank_tokens,
        log_index=log_index,
        d_model=int(cfg.get("d_model", 96)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        visual_dim=int(config["model"].get("visual_dim", 7055)),
        retrieval_top_m=int(cfg.get("retrieval_top_m", 4)),
        num_slots=int(cfg.get("num_slots", 108)),
        slot_rounds=int(cfg.get("slot_rounds", 2)),
        rollout_steps=int(cfg.get("rollout_steps", 3)),
        latent_channels=int(dims["latent_channels"]),
        patch_t=int(dims["patch_t"]),
        patch_h=int(dims["patch_h"]),
        patch_w=int(dims["patch_w"]),
        latent_frames=int(dims["latent_frames"]),
        latent_height=int(dims["latent_height"]),
        latent_width=int(dims["latent_width"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
    ).to(device)
    checkpoint = torch.load(
        resolve(cfg["init_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    report = model.load_state_dict(
        checkpoint["state_dict"], strict=False
    )
    model.eval()
    return model, report


def latent_stats(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    future_only: bool = False,
) -> dict[str, float]:
    if future_only:
        prediction = prediction[:, :, 1:]
        target = target[:, :, 1:]
    prediction = prediction.float()
    target = target.float()
    rmse = float((prediction - target).pow(2).mean().sqrt())
    mae = float((prediction - target).abs().mean())
    cosine = float(
        F.cosine_similarity(
            prediction.flatten(1), target.flatten(1), dim=-1
        ).mean()
    )
    return {"rmse": rmse, "mae": mae, "cosine": cosine}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/integrate_simwam.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["video_integration"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(output_cfg["log_file"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    seed = int(cfg.get("seed", 0))
    model, report = build_video_model(config, cfg, device)
    log(
        f"video model missing={len(report.missing_keys)} "
        f"unexpected={len(report.unexpected_keys)}",
        log_file,
    )
    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        order = np.random.default_rng(seed).permutation(len(records))[
            :max_records
        ]
        records = [records[int(index)] for index in order]
    _, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    limit = int(args.limit if args.limit >= 0 else cfg.get("limit", 0))
    if limit > 0:
        val_records = val_records[:limit]
    dataset = InjectionDataset(
        val_records,
        cache_dir,
        route_bev_path=resolve(data_cfg["route_bev"]),
        agent_tokens_path=resolve(data_cfg["agent_tokens"]),
        visual_features_path=resolve(data_cfg["visual_features"]),
        mode="video",
        require_targets=True,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=max(int(cfg.get("batch_size", 4)), 1),
        shuffle=False,
        num_workers=0,
    )
    host = SimWAMHost(
        SimWAMHostConfig(
            checkpoint=SIMWAM_CHECKPOINT,
            device=str(device),
            load_text_encoder=False,
        )
    ).load()
    simwam = host._model
    simwam.eval()
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    modes = list(cfg.get("modes", ["on", "off", "shuffled", "noise"]))
    handoff_sigma = float(cfg.get("handoff_sigma", 0.5))
    eval_steps = [int(value) for value in cfg.get("eval_steps", [1, 2, 4])]
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    results = {
        mode: {
            "memory_only": [],
            "memory_only_future": [],
            **{
                str(step): {"rollout": [], "rollout_future": []}
                for step in eval_steps
            },
        }
        for mode in modes
    }
    started = time.time()
    processed = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            moved = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            logs = [str(value) for value in batch["log"]]
            batch_size = len(logs)
            target = moved["video_target"].float()
            first_frame = moved["video_target"][:, :, 0:1].to(
                dtype=simwam.torch_dtype
            )
            context = text_context.expand(batch_size, -1, -1).to(
                dtype=simwam.torch_dtype
            )
            context_mask = text_mask.expand(batch_size, -1)
            context, context_mask = simwam._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=moved["proprio"].to(
                    device=device, dtype=simwam.torch_dtype
                ),
            )
            generator = torch.Generator(device=device).manual_seed(
                seed + batch_index
            )
            noise = torch.randn(
                target.shape,
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
            for mode in modes:
                if mode == "noise":
                    state = noise
                    start_sigma = 1.0
                else:
                    out = model(
                        route_bev=moved["route_bev"],
                        agent_features=moved["agent_features"],
                        agent_mask=moved["agent_mask"],
                        proprio=moved["proprio"],
                        context=moved["context"],
                        visual_features=moved["visual_features"],
                        static_latent=moved["memory_latent"],
                        logs=logs,
                        memory_mode=mode,
                        shuffle_seed=shuffle_seed,
                    )
                    memory_latent = out["final_latent"].float()
                    values = latent_stats(memory_latent, target)
                    future_values = latent_stats(
                        memory_latent, target, future_only=True
                    )
                    results[mode]["memory_only"].append(values)
                    results[mode]["memory_only_future"].append(
                        future_values
                    )
                    state = memory_video_state(
                        memory_latent.to(simwam.torch_dtype),
                        first_frame,
                        handoff_sigma,
                        noise,
                    )
                    start_sigma = handoff_sigma
                timeline = rollout_video_latents_curve(
                    simwam,
                    state,
                    start_sigma,
                    eval_steps,
                    context,
                    context_mask,
                )
                for step_count in eval_steps:
                    latents = timeline[step_count]
                    values = latent_stats(latents, target)
                    future_values = latent_stats(
                        latents, target, future_only=True
                    )
                    results[mode][str(step_count)]["rollout"].append(
                        values
                    )
                    results[mode][str(step_count)][
                        "rollout_future"
                    ].append(future_values)
            processed += batch_size
            elapsed = time.time() - started
            log(
                f"video processed={processed}/{len(val_records)} "
                f"elapsed={elapsed:.0f}s "
                f"rate={processed / max(elapsed, 1e-9) * 60.0:.1f} "
                "scenes/min",
                log_file,
            )
    summary = {"tokens": len(val_records), "modes": {}}
    for mode in modes:
        entry = {}
        for key, values in results[mode].items():
            if isinstance(values, list) and values:
                entry[key] = {
                    metric: round(
                        float(np.mean([row[metric] for row in values])), 6
                    )
                    for metric in values[0]
                }
            elif isinstance(values, dict):
                content = {}
                for name, items in values.items():
                    if items:
                        content[name] = {
                            metric: round(
                                float(
                                    np.mean(
                                        [row[metric] for row in items]
                                    )
                                ),
                                6,
                            )
                            for metric in items[0]
                        }
                entry[key] = content
        summary["modes"][mode] = entry
    summary_file = resolve(output_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"saved {summary_file} {json.dumps(summary)}", log_file)


if __name__ == "__main__":
    main()
