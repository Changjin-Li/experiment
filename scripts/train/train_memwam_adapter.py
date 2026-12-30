"""Train MemWAM memory adapters against the frozen SimWAM action expert."""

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

from memwam.data.packed import (
    MemWAMPackedDataset,
    load_meta,
    move_batch,
    split_records_by_log,
)
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.memory.episodic.storage import (
    build_bank_mask,
    load_memory_bank_tensors,
)
from memwam.model import MemWAM
from memwam.model.checkpoint import load_state_dict_compatible
from memwam.model.simwam import SimWAMMemWAM
from memwam.paths import SIMWAM_CHECKPOINT


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def log(message: str, log_file: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/train_adapter.yaml"
    )
    parser.add_argument("--world_checkpoint", default="")
    parser.add_argument("--memory_bank", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--limit_train_batches", type=int, default=-1)
    parser.add_argument("--limit_val_batches", type=int, default=-1)
    parser.add_argument("--epochs", type=int, default=-1)
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    train_cfg = dict(config.get("training", {}))
    data_cfg = dict(config.get("data", {}))
    bank_cfg = dict(config.get("memory_bank", {}))
    log_file = resolve(train_cfg.get("log_file", ""))
    summary_file = resolve(train_cfg.get("summary_file", ""))
    output_dir = resolve(
        train_cfg.get("output_dir", "outputs/memwam_model/checkpoints")
    )
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_file = resolve(
        train_cfg.get(
            "checkpoint_file",
            os.path.join(output_dir, "adapter_last.pt"),
        )
    )
    best_checkpoint = resolve(
        train_cfg.get(
            "best_checkpoint_file",
            os.path.join(output_dir, "adapter_best.pt"),
        )
    )
    world_checkpoint = resolve(
        args.world_checkpoint
        or train_cfg.get(
            "world_checkpoint", "outputs/memwam_model/checkpoints/world_best.pt"
        )
    )
    device_name = args.device or train_cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    seed = int(train_cfg.get("seed", data_cfg.get("seed", 0)))
    torch.manual_seed(seed)
    np.random.seed(seed)

    payload = torch.load(
        world_checkpoint, map_location="cpu", weights_only=False
    )
    model = MemWAM(**payload["model_config"])
    report = load_state_dict_compatible(model, payload["state_dict"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = list(model.memory_to_action.parameters()) + list(
        model.memory_bridge.action_adapter.parameters()
    )
    for parameter in trainable:
        parameter.requires_grad_(True)
    log(
        f"world={world_checkpoint} missing={len(report['missing_keys'])} "
        f"skipped={len(report['unexpected_keys'])} "
        f"adapter_params={sum(p.numel() for p in trainable)}",
        log_file,
    )

    bank_keys, bank_values, bank_records = load_memory_bank_tensors(
        resolve(args.memory_bank or bank_cfg.get("path", "")), device
    )
    model.set_memory_bank(bank_keys, bank_values)

    cache_dir = resolve(data_cfg.get("packed_cache", ""))
    records = list(load_meta(cache_dir)["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(records))[:max_records]
        records = [records[int(index)] for index in order]
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        seed,
    )
    if not val_records:
        val_records = train_records[:1]
    dataset_kwargs = {
        "route_bev_path": resolve(data_cfg.get("route_bev", "")),
        "agent_tokens_path": resolve(data_cfg.get("agent_tokens", "")),
        "visual_features_path": resolve(data_cfg.get("visual_features", "")),
        "use_route_bev": bool(data_cfg.get("use_route_bev", True)),
        "use_agents": bool(data_cfg.get("use_agents", True)),
        "use_visual": bool(data_cfg.get("use_visual", True)),
    }
    train_dataset = MemWAMPackedDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = MemWAMPackedDataset(
        val_records, cache_dir, **dataset_kwargs
    )
    loader_kwargs = {
        "batch_size": max(int(train_cfg.get("batch_size", 8)), 1),
        "num_workers": int(train_cfg.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )

    simwam_checkpoint = resolve(train_cfg.get("simwam_checkpoint", ""))
    if not simwam_checkpoint:
        simwam_checkpoint = SIMWAM_CHECKPOINT
    host = SimWAMHost(
        SimWAMHostConfig(
            checkpoint=simwam_checkpoint,
            device=str(device),
            load_text_encoder=False,
        )
    ).load()
    wrapper = SimWAMMemWAM(model, host)
    simwam = host._model
    simwam.eval()
    text_context, text_mask = load_cached_context(
        DEFAULT_PROMPT, device=str(device)
    )
    text_context = text_context[None]
    text_mask = text_mask[None]
    fuse_flag = bool(
        getattr(simwam.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    bridge = model.memory_bridge
    log(
        f"simwam bridge patched={bridge._patched_mot is not None} "
        f"blocks={len(bridge._modality_by_id)}",
        log_file,
    )

    def run_batch(batch: dict, *, training: bool):
        moved = move_batch(batch, device)
        tokens = [str(token) for token in batch["token"]]
        logs = [str(value) for value in batch["log"]]
        batch_size = len(tokens)
        with torch.no_grad():
            scene = model.encode_scene(moved)
            bank_mask = (
                build_bank_mask(
                    bank_records, tokens, logs, device
                )
                if bank_records
                else None
            )
            memory = model.encode_memory(
                scene,
                moved["memory_latent"],
                bank_keys=bank_keys,
                bank_values=bank_values,
                bank_mask=bank_mask,
                memory_reliability=moved.get("memory_reliability"),
                memory_variance=moved.get("memory_variance"),
                memory_band_precision=moved.get("memory_band_precision"),
            )
            action_memory = model.memory_to_action(
                memory["memory_tokens"]
            ).detach()
            action_memory_mask = torch.ones(
                action_memory.shape[:2],
                device=action_memory.device,
                dtype=torch.bool,
            )
            action = moved["action_target"].to(
                device=device, dtype=simwam.torch_dtype
            )
            first_latents = moved["video_target"][:, :, 0:1].to(
                device=device, dtype=simwam.torch_dtype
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
            timestep_video = torch.zeros(
                (batch_size,),
                dtype=first_latents.dtype,
                device=device,
            )
            video_pre = simwam.video_expert.pre_dit(
                x=first_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_flag,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            attention_mask = simwam._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=int(action.shape[1]),
                video_tokens_per_frame=int(
                    video_pre["meta"]["tokens_per_frame"]
                ),
                device=video_pre["tokens"].device,
            )
            video_kv_cache = simwam.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=attention_mask[
                    :video_seq_len, :video_seq_len
                ],
            )
        if training:
            noise_action = torch.randn_like(action)
            timestep_action = simwam.train_action_scheduler.sample_training_t(
                batch_size=batch_size,
                device=device,
                dtype=action.dtype,
            )
        else:
            generator = torch.Generator(device=device).manual_seed(seed + 17)
            noise_action = torch.randn(
                action.shape,
                generator=generator,
                device=device,
                dtype=action.dtype,
            )
            timestep_action = torch.full(
                (batch_size,),
                0.5 * simwam.train_action_scheduler.num_train_timesteps,
                device=device,
                dtype=action.dtype,
            )
        noisy_action = simwam.train_action_scheduler.add_noise(
            action, noise_action, timestep_action
        )
        if simwam.action_prediction_type == "sample":
            target_action = action
        else:
            target_action = simwam.train_action_scheduler.training_target(
                action, noise_action, timestep_action
            )
        grad_context = (
            torch.enable_grad() if training else torch.no_grad()
        )
        with grad_context:
            action_pre = simwam.action_expert.pre_dit(
                action_tokens=noisy_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )
            memory_tokens = (
                model.memory_to_action(memory["memory_tokens"])
                if training
                else action_memory
            )
            with bridge.with_memory(
                None,
                action_memory_mask,
                action_memory_tokens=memory_tokens,
            ):
                tokens_out = simwam.mot.forward_action_with_video_cache(
                    action_tokens=action_pre["tokens"],
                    action_freqs=action_pre["freqs"],
                    action_t_mod=action_pre["t_mod"],
                    action_context_payload={
                        "context": action_pre["context"],
                        "mask": action_pre["context_mask"],
                    },
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                )
                pred_action = simwam.action_expert.post_dit(
                    tokens_out, action_pre
                )
            token_loss = F.mse_loss(
                pred_action.float(),
                target_action.float(),
                reduction="none",
            ).mean(dim=2)
            if simwam.action_prediction_type == "sample":
                sigma = simwam._action_sigma(timestep_action).to(
                    token_loss.device
                )
                token_loss = token_loss / (sigma * sigma).unsqueeze(1)
            weight = simwam.train_action_scheduler.training_weight(
                timestep_action
            ).to(device=device, dtype=torch.float32)
            loss = (token_loss.mean(dim=1) * weight).mean()
        return loss, float(token_loss.detach().mean())

    gate_parameters = [
        parameter
        for name, parameter in model.memory_bridge.action_adapter.named_parameters()
        if name == "gate"
    ]
    gate_ids = {id(parameter) for parameter in gate_parameters}
    adapter_parameters = [
        parameter for parameter in trainable if id(parameter) not in gate_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": adapter_parameters,
                "lr": float(train_cfg.get("lr", 1e-3)),
                "weight_decay": float(
                    train_cfg.get("weight_decay", 1e-4)
                ),
            },
            {
                "params": gate_parameters,
                "lr": float(train_cfg.get("gate_lr", 2e-2)),
                "weight_decay": 0.0,
            },
        ]
    )
    epochs = int(
        args.epochs if args.epochs >= 0 else train_cfg.get("epochs", 5)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    limit_train = (
        args.limit_train_batches
        if args.limit_train_batches >= 0
        else int(train_cfg.get("limit_train_batches", 0))
    )
    limit_val = (
        args.limit_val_batches
        if args.limit_val_batches >= 0
        else int(train_cfg.get("limit_val_batches", 0))
    )
    log_every = max(int(train_cfg.get("log_every_batches", 20)), 1)
    history = []
    best_metric = float("inf")
    for epoch in range(epochs):
        model.eval()
        model.memory_bridge.train()
        model.memory_to_action.train()
        started = time.time()
        running_loss = 0.0
        running_mse = 0.0
        batches = 0
        for batch_index, batch in enumerate(train_loader):
            if limit_train > 0 and batch_index >= limit_train:
                break
            optimizer.zero_grad(set_to_none=True)
            loss, mse = run_batch(batch, training=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                trainable, float(train_cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            running_loss += float(loss.detach())
            running_mse += mse
            batches += 1
            if batches % log_every == 0:
                log(
                    f"epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running_loss / batches:.5f} "
                    f"mse={running_mse / batches:.5f} "
                    f"gate={float(bridge.action_adapter.gate.detach().abs().mean()):.5f} "
                    f"elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        train_metrics = {
            "loss": running_loss / max(batches, 1),
            "mse": running_mse / max(batches, 1),
        }
        record = {"epoch": epoch, "train": train_metrics}
        eval_every = max(int(train_cfg.get("eval_every", 1)), 1)
        if (epoch + 1) % eval_every == 0:
            model.eval()
            model.memory_bridge.eval()
            model.memory_to_action.eval()
            val_loss = 0.0
            val_mse = 0.0
            val_batches = 0
            with torch.no_grad():
                for batch_index, batch in enumerate(val_loader):
                    if limit_val > 0 and batch_index >= limit_val:
                        break
                    loss, mse = run_batch(batch, training=False)
                    val_loss += float(loss)
                    val_mse += mse
                    val_batches += 1
            val_metrics = {
                "loss": val_loss / max(val_batches, 1),
                "mse": val_mse / max(val_batches, 1),
                "action_gate_abs_mean": float(
                    bridge.action_adapter.gate.detach().abs().mean()
                ),
            }
            record["validation"] = val_metrics
            if val_metrics["loss"] < best_metric:
                best_metric = val_metrics["loss"]
                model.save(
                    best_checkpoint,
                    extra={
                        "epoch": epoch,
                        "metrics": val_metrics,
                        "config": config,
                    },
                )
                log(
                    f"saved best epoch={epoch} val_loss={best_metric:.5f}",
                    log_file,
                )
        history.append(record)
        log(
            f"epoch={epoch} train_loss={train_metrics['loss']:.5f} "
            f"train_mse={train_metrics['mse']:.5f} "
            f"val_loss={record.get('validation', {}).get('loss', -1):.5f} "
            f"val_mse={record.get('validation', {}).get('mse', -1):.5f} "
            f"gate={record.get('validation', {}).get('action_gate_abs_mean', -1):.5f} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        model.save(checkpoint_file, extra={"epoch": epoch, "history": history})
    summary = {
        "config_path": config_path,
        "world_checkpoint": world_checkpoint,
        "simwam_checkpoint": simwam_checkpoint,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "adapter_params": sum(p.numel() for p in trainable),
        "history": history,
        "checkpoint": checkpoint_file,
        "best_checkpoint": best_checkpoint,
    }
    if summary_file:
        os.makedirs(
            os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
        )
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log(f"done best={best_checkpoint}", log_file)


if __name__ == "__main__":
    main()
