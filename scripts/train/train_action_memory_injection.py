"""Train and validate the action-side HSHF strategy memory injection module."""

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
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.memory.prototype.storage import load_strategy_bank
from memwam.model.memory.assignment import diversity_loss
from memwam.model.memory.prototype_retrieval import PrototypeLogIndex
from memwam.model.memory.strategy import BehaviorKeyEncoder
from memwam.model.memory.strategy_injection import (
    HSHFStrategyMemoryInjection,
)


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


def move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def build_key_encoder(strategy_payload: dict) -> BehaviorKeyEncoder:
    saved = dict(strategy_payload["config"])
    dims = dict(saved["model"])
    encoder = BehaviorKeyEncoder(
        d_model=int(saved["d_model"]),
        heads=4,
        dropout=0.05,
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
    )
    state = {
        key[len("key_encoder.") :]: value
        for key, value in strategy_payload["memory_state_dict"].items()
        if key.startswith("key_encoder.")
    }
    encoder.load_state_dict(state, strict=True)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def build_action_model(
    config: dict, cfg: dict, device: torch.device
):
    strategy_payload = torch.load(
        resolve(cfg["strategy_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    key_encoder = build_key_encoder(strategy_payload)
    bank = load_strategy_bank(resolve(cfg["strategy_bank"]))
    bank_keys = torch.from_numpy(bank["keys"])
    strategy_probs = torch.from_numpy(bank["strategy_probs"])
    strategy_trajectories = torch.from_numpy(
        bank["strategy_trajectories"]
    )
    log_index = PrototypeLogIndex(
        bank["member_logs"],
        bank["member_proto"],
        bank_keys.shape[0],
    )
    dims = dict(strategy_payload["config"]["model"])
    model = HSHFStrategyMemoryInjection(
        key_encoder=key_encoder,
        bank_keys=bank_keys,
        strategy_probs=strategy_probs,
        strategy_trajectories=strategy_trajectories,
        log_index=log_index,
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        visual_dim=int(config["model"].get("visual_dim", 7055)),
        retrieval_top_m=int(cfg.get("retrieval_top_m", 4)),
        num_slots=int(cfg.get("num_slots", 8)),
        slot_rounds=int(cfg.get("slot_rounds", 2)),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
    ).to(device)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/inject_prototype_memory.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["action_injection"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(output_cfg["log_file"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_action_model(config, cfg, device)
    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    max_records = int(data_cfg.get("max_records", 0))
    if max_records > 0:
        order = np.random.default_rng(seed).permutation(len(records))[:max_records]
        records = [records[int(i)] for i in order]
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    dataset_kwargs = {
        "route_bev_path": resolve(data_cfg["route_bev"]),
        "agent_tokens_path": resolve(data_cfg["agent_tokens"]),
        "visual_features_path": resolve(data_cfg["visual_features"]),
        "mode": "action",
        "require_targets": True,
    }
    train_dataset = InjectionDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = InjectionDataset(
        val_records, cache_dir, **dataset_kwargs
    )
    loader_kwargs = {
        "batch_size": max(int(cfg.get("batch_size", 128)), 1),
        "num_workers": int(cfg.get("num_workers", 2)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    log(
        f"action injection train={len(train_records)} val={len(val_records)} "
        f"trainable_params={sum(p.numel() for p in trainable)} device={device}",
        log_file,
    )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg.get("lr", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = (
        args.epochs if args.epochs > 0 else int(cfg.get("epochs", 10))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    on_prob = float(cfg.get("memory_on_prob", 0.8))
    off_prob = float(cfg.get("memory_off_prob", 0.1))
    shuffle_prob = max(1.0 - on_prob - off_prob, 0.0)
    probabilities = np.asarray([on_prob, off_prob, shuffle_prob])
    probabilities = probabilities / max(probabilities.sum(), 1e-8)
    modes = ["on", "off", "shuffled"]
    eval_modes = list(cfg.get("eval_modes", modes))
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    selection_weight = float(cfg.get("selection_weight", 0.2))
    critic_weight = float(cfg.get("critic_weight", 0.5))
    diversity_weight = float(cfg.get("diversity_weight", 0.02))
    log_every = max(int(cfg.get("log_every_batches", 40)), 1)

    def candidate_losses(
        candidates: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        return F.smooth_l1_loss(
            candidates.float(),
            target[:, None].float(),
            beta=0.05,
            reduction="none",
        ).mean(dim=(-1, -2))

    def evaluate() -> dict:
        model.eval()
        summary = {}
        with torch.no_grad():
            for mode in eval_modes:
                selected_ades = []
                selected_l1 = []
                oracle_ades = []
                selection_acc = []
                for batch in val_loader:
                    moved = move(batch, device)
                    out = model(
                        route_bev=moved["route_bev"],
                        agent_features=moved["agent_features"],
                        agent_mask=moved["agent_mask"],
                        proprio=moved["proprio"],
                        context=moved["context"],
                        visual_features=moved["visual_features"],
                        logs=[str(v) for v in batch["log"]],
                        memory_mode=mode,
                        shuffle_seed=shuffle_seed,
                    )
                    target = moved["action_target"].float()
                    candidates = out["candidates"]
                    losses = candidate_losses(candidates, target)
                    best = losses.argmin(dim=1)
                    chosen = out["scores"].argmax(dim=1)
                    index = torch.arange(len(chosen), device=device)
                    selected = candidates[index, chosen]
                    oracle = candidates[index, best]
                    selected_ades.append(
                        float(
                            torch.linalg.norm(
                                selected[..., :2] - target[..., :2],
                                dim=-1,
                            ).mean()
                        )
                    )
                    selected_l1.append(
                        float(
                            F.l1_loss(selected.float(), target.float())
                        )
                    )
                    oracle_ades.append(
                        float(
                            torch.linalg.norm(
                                oracle[..., :2] - target[..., :2],
                                dim=-1,
                            ).mean()
                        )
                    )
                    selection_acc.append(
                        float((chosen == best).float().mean())
                    )
                summary[mode] = {
                    "selected_ade": float(np.mean(selected_ades)),
                    "selected_l1": float(np.mean(selected_l1)),
                    "oracle_topk_ade": float(np.mean(oracle_ades)),
                    "selection_accuracy": float(np.mean(selection_acc)),
                }
        return summary

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        running = 0.0
        batches = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader):
            moved = move(batch, device)
            mode = str(
                np.random.default_rng(seed + epoch * 100000 + batch_index)
                .choice(modes, p=probabilities)
            )
            optimizer.zero_grad(set_to_none=True)
            out = model(
                route_bev=moved["route_bev"],
                agent_features=moved["agent_features"],
                agent_mask=moved["agent_mask"],
                proprio=moved["proprio"],
                context=moved["context"],
                visual_features=moved["visual_features"],
                logs=[str(v) for v in batch["log"]],
                memory_mode=mode,
                shuffle_seed=seed + epoch * 100000 + batch_index,
            )
            target = moved["action_target"].float()
            losses = candidate_losses(out["candidates"], target)
            best = losses.argmin(dim=1)
            trajectory_loss = losses.gather(
                1, best[:, None]
            ).mean()
            selection_loss = F.cross_entropy(
                out["scores"].float(), best
            )
            normalized_loss = (
                losses - losses.mean(dim=1, keepdim=True)
            ) / losses.std(dim=1, keepdim=True).clamp_min(1e-6)
            critic_loss = F.mse_loss(
                out["scores"].float(), -normalized_loss.detach()
            )
            slot_diversity = diversity_loss(
                out["slots"].mean(dim=0)
            )
            loss = (
                trajectory_loss
                + selection_weight * selection_loss
                + critic_weight * critic_loss
                + diversity_weight * slot_diversity
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                trainable, float(cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if batches % log_every == 0:
                log(
                    f"action epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running / batches:.5f} mode={mode} "
                    f"elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        val_metrics = evaluate()
        record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "validation": val_metrics,
        }
        history.append(record)
        log(
            f"action epoch={epoch} train={record['train_loss']:.5f} "
            f"val={json.dumps(val_metrics)} seconds={time.time() - started:.1f}",
            log_file,
        )
        on_ade = val_metrics.get("on", {}).get(
            "selected_ade", float("inf")
        )
        if on_ade < best_metric:
            best_metric = on_ade
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
                if not key.startswith("key_encoder.")
            }
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True)
    torch.save(
        {
            "state_dict": {
                key: value
                for key, value in model.state_dict().items()
                if not key.startswith("key_encoder.")
            },
            "config": cfg,
            "model_config": dict(config["model"]),
        },
        checkpoint_file,
    )
    summary = {
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "best_val_on_selected_ade": best_metric,
        "history": history,
        "final_validation": history[-1]["validation"] if history else {},
    }
    summary_file = resolve(output_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(
        f"action injection saved checkpoint={checkpoint_file} "
        f"best_val_ade={best_metric:.6f}",
        log_file,
    )


if __name__ == "__main__":
    main()
