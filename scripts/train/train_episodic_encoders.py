"""Pretrain future-register and episode encoders for non-parametric memory."""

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
from memwam.model.memory.episodic_memory import (
    EpisodeEncoder,
    FutureRegisterEncoder,
    episodic_retrieval_loss,
    future_register_reconstruction_loss,
)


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


def dataset_kwargs(data_cfg: dict) -> dict:
    return {
        "route_bev_path": resolve(data_cfg["route_bev"]),
        "agent_tokens_path": resolve(data_cfg["agent_tokens"]),
        "visual_features_path": resolve(data_cfg["visual_features"]),
        "use_route_bev": True,
        "use_agents": True,
        "use_visual": True,
        "require_targets": True,
        "include_memory_latent": False,
        "include_video_target": True,
        "video_first_frame_only": False,
    }


def scene_inputs(moved: dict) -> dict:
    return {
        key: moved[key]
        for key in (
            "route_bev",
            "agent_features",
            "agent_mask",
            "proprio",
            "context",
            "visual_features",
        )
    }


def build_future_encoder(config: dict, cfg: dict) -> FutureRegisterEncoder:
    dims = dict(config["model"])
    return FutureRegisterEncoder(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        blocks=int(cfg.get("blocks", 2)),
        register_tokens=int(cfg.get("register_tokens", 16)),
        static_tokens=int(cfg.get("static_tokens", 8)),
        latent_channels=int(cfg.get("latent_channels", 48)),
        latent_frames=int(cfg.get("latent_frames", 2)),
        latent_height=int(cfg.get("latent_height", 24)),
        latent_width=int(cfg.get("latent_width", 42)),
        patch_h=int(cfg.get("patch_h", 4)),
        patch_w=int(cfg.get("patch_w", 7)),
        agent_steps=int(dims.get("agent_steps", 8)),
        agent_slots=int(dims.get("agent_slots", 4)),
        agent_feat=int(dims.get("agent_feat", 6)),
    )


def build_scene_encoder(config: dict, cfg: dict) -> EpisodeEncoder:
    dims = dict(config["model"])
    return EpisodeEncoder(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        blocks=int(cfg.get("blocks", 2)),
        visual_dim=int(dims["visual_dim"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        max_agents=int(dims["max_agents"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
        register_tokens=int(cfg.get("register_tokens", 16)),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/episodic_encoders.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--phase", default="all")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    future_cfg = dict(config["future_encoder"])
    scene_cfg = dict(config["scene_encoder"])
    device_name = args.device or future_cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        order = np.random.default_rng(
            int(data_cfg.get("seed", 0))
        ).permutation(len(records))[:max_records]
        records = [records[int(index)] for index in order]
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    kwargs = dataset_kwargs(data_cfg)
    train_dataset = MemWAMPackedDataset(
        train_records, cache_dir, **kwargs
    )
    val_dataset = MemWAMPackedDataset(
        val_records, cache_dir, **kwargs
    )

    def build_loaders(cfg: dict):
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=max(int(cfg.get("batch_size", 64)), 1),
            shuffle=True,
            num_workers=int(cfg.get("num_workers", 2)),
            pin_memory=device.type == "cuda",
            drop_last=len(train_dataset) > int(cfg.get("batch_size", 64)),
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=max(int(cfg.get("val_batch_size", 64)), 1),
            shuffle=False,
            num_workers=0,
        )
        return train_loader, val_loader

    if args.phase in ("all", "future"):
        torch.manual_seed(int(future_cfg.get("seed", 0)))
        np.random.seed(int(future_cfg.get("seed", 0)))
        output_cfg = dict(future_cfg["output"])
        log_file = resolve(output_cfg["log_file"])
        if os.path.isfile(log_file):
            os.remove(log_file)
        encoder = build_future_encoder(config, future_cfg).to(device)
        train_loader, val_loader = build_loaders(future_cfg)
        optimizer = torch.optim.AdamW(
            encoder.parameters(),
            lr=float(future_cfg.get("lr", 5e-4)),
            weight_decay=float(future_cfg.get("weight_decay", 1e-4)),
        )
        epochs = int(future_cfg.get("epochs", 2))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1)
        )
        log_every = max(
            int(future_cfg.get("log_every_batches", 50)), 1
        )
        limit_train = int(future_cfg.get("limit_train_batches", 0))
        limit_val = int(future_cfg.get("limit_val_batches", 0))
        log(
            f"future-register encoder train={len(train_records)} "
            f"val={len(val_records)} params="
            f"{sum(p.numel() for p in encoder.parameters())}",
            log_file,
        )
        history = []
        best = float("inf")
        best_state = None

        def future_batch(moved: dict):
            future_latent = moved["video_target"][:, :, 1:].float()
            return {
                "first_latent": moved["video_target"][:, :, :1].float(),
                "future_latent": future_latent,
                "future_agents": moved["future_agents"].float(),
                "future_mask": moved["future_mask"].bool(),
            }

        for epoch in range(epochs):
            encoder.train()
            running = {
                "total": 0.0,
                "latent": 0.0,
                "static": 0.0,
                "agent": 0.0,
            }
            batches = 0
            started = time.time()
            for index, batch in enumerate(train_loader):
                if limit_train > 0 and index >= limit_train:
                    break
                moved = move_batch(batch, device)
                inputs = future_batch(moved)
                optimizer.zero_grad(set_to_none=True)
                out = encoder(**inputs)
                losses = future_register_reconstruction_loss(
                    out,
                    inputs["future_latent"],
                    inputs["future_agents"],
                    inputs["future_mask"],
                    first_latent=inputs["first_latent"],
                    static_weight=float(
                        future_cfg.get("static_weight", 0.5)
                    ),
                )
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    encoder.parameters(),
                    float(future_cfg.get("grad_clip", 1.0)),
                )
                optimizer.step()
                for key in running:
                    running[key] += float(losses[key].detach())
                batches += 1
                if batches % log_every == 0:
                    log(
                        f"future epoch={epoch} batch={batches} "
                        f"loss={running['total'] / batches:.4f} "
                        f"latent={running['latent'] / batches:.4f} "
                        f"static={running['static'] / batches:.4f} "
                        f"agent={running['agent'] / batches:.4f} "
                        f"elapsed={time.time() - started:.0f}s",
                        log_file,
                    )
            scheduler.step()
            encoder.eval()
            val_running = {
                "total": 0.0,
                "latent": 0.0,
                "static": 0.0,
                "agent": 0.0,
            }
            val_batches = 0
            with torch.no_grad():
                for index, batch in enumerate(val_loader):
                    if limit_val > 0 and index >= limit_val:
                        break
                    moved = move_batch(batch, device)
                    inputs = future_batch(moved)
                    out = encoder(**inputs)
                    losses = future_register_reconstruction_loss(
                        out,
                        inputs["future_latent"],
                        inputs["future_agents"],
                        inputs["future_mask"],
                        first_latent=inputs["first_latent"],
                        static_weight=float(
                            future_cfg.get("static_weight", 0.5)
                        ),
                    )
                    for key in val_running:
                        val_running[key] += float(losses[key].detach())
                    val_batches += 1
            val_summary = {
                key: value / max(val_batches, 1)
                for key, value in val_running.items()
            }
            train_summary = {
                key: value / max(batches, 1)
                for key, value in running.items()
            }
            history.append(
                {
                    "epoch": epoch,
                    "train": train_summary,
                    "validation": val_summary,
                }
            )
            log(
                f"future epoch={epoch} train={json.dumps(train_summary)} "
                f"val={json.dumps(val_summary)} "
                f"seconds={time.time() - started:.0f}",
                log_file,
            )
            if val_summary["total"] < best:
                best = val_summary["total"]
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in encoder.state_dict().items()
                }
        if best_state is not None:
            encoder.load_state_dict(best_state)
        checkpoint_file = resolve(output_cfg["checkpoint_file"])
        os.makedirs(
            os.path.dirname(os.path.abspath(checkpoint_file)),
            exist_ok=True,
        )
        torch.save(
            {
                "state_dict": encoder.state_dict(),
                "config": future_cfg,
                "model_config": config["model"],
            },
            checkpoint_file,
        )
        summary_file = resolve(output_cfg["summary_file"])
        os.makedirs(
            os.path.dirname(os.path.abspath(summary_file)),
            exist_ok=True,
        )
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "checkpoint_file": checkpoint_file,
                    "history": history,
                    "best_val_total": best,
                },
                handle,
                indent=2,
            )
        log(
            f"saved {checkpoint_file} best_val_total={best:.5f}",
            log_file,
        )

    if args.phase in ("all", "scene"):
        torch.manual_seed(int(scene_cfg.get("seed", 0)))
        np.random.seed(int(scene_cfg.get("seed", 0)))
        output_cfg = dict(scene_cfg["output"])
        log_file = resolve(output_cfg["log_file"])
        if os.path.isfile(log_file):
            os.remove(log_file)
        future_checkpoint = resolve(
            future_cfg["output"]["checkpoint_file"]
        )
        future_payload = torch.load(
            future_checkpoint, map_location=device, weights_only=False
        )
        future_encoder = build_future_encoder(
            config, dict(future_payload.get("config") or future_cfg)
        ).to(device)
        future_encoder.load_state_dict(
            future_payload["state_dict"], strict=True
        )
        future_encoder.eval()
        for parameter in future_encoder.parameters():
            parameter.requires_grad_(False)
        encoder = build_scene_encoder(config, scene_cfg).to(device)
        train_loader, val_loader = build_loaders(scene_cfg)
        optimizer = torch.optim.AdamW(
            encoder.parameters(),
            lr=float(scene_cfg.get("lr", 5e-4)),
            weight_decay=float(scene_cfg.get("weight_decay", 1e-4)),
        )
        epochs = int(scene_cfg.get("epochs", 2))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1)
        )
        log_every = max(
            int(scene_cfg.get("log_every_batches", 50)), 1
        )
        limit_train = int(scene_cfg.get("limit_train_batches", 0))
        limit_val = int(scene_cfg.get("limit_val_batches", 0))
        register_weight = float(
            scene_cfg.get("register_loss_weight", 1.0)
        )
        action_weight = float(
            scene_cfg.get("action_loss_weight", 1.0)
        )
        retrieval_weight = float(
            scene_cfg.get("retrieval_loss_weight", 1.0)
        )
        retrieval_temp = float(
            scene_cfg.get("retrieval_temperature", 0.07)
        )
        hard_negative_weight = float(
            scene_cfg.get("hard_negative_weight", 0.5)
        )
        hard_negative_k = int(scene_cfg.get("hard_negative_k", 3))
        log(
            f"episode encoder train={len(train_records)} "
            f"val={len(val_records)} params="
            f"{sum(p.numel() for p in encoder.parameters())}",
            log_file,
        )
        history = []
        best = float("inf")
        best_state = None

        def batch_targets(moved: dict):
            with torch.no_grad():
                future_out = future_encoder(
                    first_latent=moved["video_target"][:, :, :1].float(),
                    future_latent=moved["video_target"][
                        :, :, 1:
                    ].float(),
                    future_agents=moved["future_agents"].float(),
                    future_mask=moved["future_mask"].bool(),
                )
                registers = future_out["registers"].detach()
                target_embedding = future_encoder.target_embedding(
                    registers
                ).detach()
            return registers, target_embedding

        for epoch in range(epochs):
            encoder.train()
            running = {
                "total": 0.0,
                "register": 0.0,
                "action": 0.0,
                "retrieval": 0.0,
                "retrieval_acc": 0.0,
            }
            batches = 0
            started = time.time()
            for index, batch in enumerate(train_loader):
                if limit_train > 0 and index >= limit_train:
                    break
                moved = move_batch(batch, device)
                target_registers, target_embedding = batch_targets(
                    moved
                )
                optimizer.zero_grad(set_to_none=True)
                encoded = encoder(**scene_inputs(moved))
                aux = encoder.auxiliary_outputs(encoded)
                register_loss = F.mse_loss(
                    aux["registers"].float(), target_registers.float()
                )
                action_loss = F.mse_loss(
                    aux["action"].float(),
                    moved["action_target"].float(),
                )
                retrieval_loss, accuracy = episodic_retrieval_loss(
                    encoded["keys"],
                    target_embedding,
                    temperature=retrieval_temp,
                    hard_negative_weight=hard_negative_weight,
                    hard_negative_k=hard_negative_k,
                )
                total = (
                    register_weight * register_loss
                    + action_weight * action_loss
                    + retrieval_weight * retrieval_loss
                )
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    encoder.parameters(),
                    float(scene_cfg.get("grad_clip", 1.0)),
                )
                optimizer.step()
                values = {
                    "total": float(total.detach()),
                    "register": float(register_loss.detach()),
                    "action": float(action_loss.detach()),
                    "retrieval": float(retrieval_loss.detach()),
                    "retrieval_acc": float(accuracy.detach()),
                }
                for key in running:
                    running[key] += values[key]
                batches += 1
                if batches % log_every == 0:
                    log(
                        f"scene epoch={epoch} batch={batches} "
                        f"loss={running['total'] / batches:.4f} "
                        f"reg={running['register'] / batches:.4f} "
                        f"action={running['action'] / batches:.4f} "
                        f"retr={running['retrieval'] / batches:.4f} "
                        f"acc={running['retrieval_acc'] / batches:.3f} "
                        f"elapsed={time.time() - started:.0f}s",
                        log_file,
                    )
            scheduler.step()
            encoder.eval()
            val_running = {
                "total": 0.0,
                "register": 0.0,
                "action": 0.0,
                "retrieval": 0.0,
                "retrieval_acc": 0.0,
            }
            val_batches = 0
            with torch.no_grad():
                for index, batch in enumerate(val_loader):
                    if limit_val > 0 and index >= limit_val:
                        break
                    moved = move_batch(batch, device)
                    target_registers, target_embedding = batch_targets(
                        moved
                    )
                    encoded = encoder(**scene_inputs(moved))
                    aux = encoder.auxiliary_outputs(encoded)
                    register_loss = F.mse_loss(
                        aux["registers"].float(),
                        target_registers.float(),
                    )
                    action_loss = F.mse_loss(
                        aux["action"].float(),
                        moved["action_target"].float(),
                    )
                    retrieval_loss, accuracy = episodic_retrieval_loss(
                        encoded["keys"],
                        target_embedding,
                        temperature=retrieval_temp,
                        hard_negative_weight=hard_negative_weight,
                        hard_negative_k=hard_negative_k,
                    )
                    total = (
                        register_weight * register_loss
                        + action_weight * action_loss
                        + retrieval_weight * retrieval_loss
                    )
                    values = {
                        "total": float(total),
                        "register": float(register_loss),
                        "action": float(action_loss),
                        "retrieval": float(retrieval_loss),
                        "retrieval_acc": float(accuracy),
                    }
                    for key in val_running:
                        val_running[key] += values[key]
                    val_batches += 1
            train_summary = {
                key: value / max(batches, 1)
                for key, value in running.items()
            }
            val_summary = {
                key: value / max(val_batches, 1)
                for key, value in val_running.items()
            }
            history.append(
                {
                    "epoch": epoch,
                    "train": train_summary,
                    "validation": val_summary,
                }
            )
            log(
                f"scene epoch={epoch} train={json.dumps(train_summary)} "
                f"val={json.dumps(val_summary)} "
                f"seconds={time.time() - started:.0f}",
                log_file,
            )
            if val_summary["total"] < best:
                best = val_summary["total"]
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in encoder.state_dict().items()
                }
        if best_state is not None:
            encoder.load_state_dict(best_state)
        checkpoint_file = resolve(output_cfg["checkpoint_file"])
        os.makedirs(
            os.path.dirname(os.path.abspath(checkpoint_file)),
            exist_ok=True,
        )
        torch.save(
            {
                "state_dict": encoder.state_dict(),
                "config": scene_cfg,
                "model_config": config["model"],
            },
            checkpoint_file,
        )
        summary_file = resolve(output_cfg["summary_file"])
        os.makedirs(
            os.path.dirname(os.path.abspath(summary_file)),
            exist_ok=True,
        )
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "checkpoint_file": checkpoint_file,
                    "history": history,
                    "best_val_total": best,
                },
                handle,
                indent=2,
            )
        log(
            f"saved {checkpoint_file} best_val_total={best:.5f}",
            log_file,
        )


if __name__ == "__main__":
    main()
