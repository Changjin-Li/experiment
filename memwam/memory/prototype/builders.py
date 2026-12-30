"""Build static-structure and strategy prototype memory banks."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from memwam.data.packed import load_meta, split_records_by_log
from memwam.memory.prototype.dataset import PrototypeDataset
from memwam.memory.prototype.storage import (
    save_static_structure_bank,
    save_strategy_bank,
)
from memwam.model.memory.assignment import (
    assignment_balance_loss,
    diversity_loss,
)
from memwam.model.memory.static_structure import (
    StaticStructurePrototypeMemory,
)
from memwam.model.memory.strategy import (
    StrategyPrototypeMemory,
    TrajectoryStrategyTokenizer,
)


def resolve(value: str, repo_root: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(repo_root, value)


def make_logger(log_file: str) -> Callable[[str], None]:
    def _log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        if log_file:
            os.makedirs(
                os.path.dirname(os.path.abspath(log_file)), exist_ok=True
            )
            with open(log_file, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    return _log


def usage_stats(usage: np.ndarray, hard_usage: np.ndarray) -> dict:
    usage = np.asarray(usage, dtype=np.float64)
    hard = np.asarray(hard_usage, dtype=np.float64)
    entropy = -(usage * np.log(np.clip(usage, 1e-12, None))).sum()
    norm_entropy = float(
        entropy / max(math.log(max(len(usage), 2)), 1e-8)
    )
    hard_entropy = -(hard * np.log(np.clip(hard, 1e-12, None))).sum()
    hard_norm = float(
        hard_entropy / max(math.log(max(len(hard), 2)), 1e-8)
    )
    return {
        "soft_active_prototypes": int((usage > 1e-6).sum()),
        "soft_usage_entropy": norm_entropy,
        "soft_usage_max": float(usage.max()) if len(usage) else 0.0,
        "soft_usage_min": float(usage.min()) if len(usage) else 0.0,
        "hard_active_prototypes": int((hard > 0).sum()),
        "hard_usage_entropy": hard_norm,
        "hard_usage_max": float(hard.max()) if len(hard) else 0.0,
    }


def key_similarity_stats(keys: np.ndarray) -> dict:
    normalized = torch.nn.functional.normalize(
        torch.from_numpy(np.asarray(keys, dtype=np.float32)), dim=-1
    )
    similarity = normalized @ normalized.T
    count = similarity.shape[0]
    if count <= 1:
        return {"mean": 0.0, "max": 0.0}
    mask = ~torch.eye(count, dtype=torch.bool)
    values = similarity[mask]
    return {
        "pairwise_cosine_mean": float(values.mean()),
        "pairwise_cosine_std": float(values.std()),
        "pairwise_cosine_max": float(values.max()),
    }


def _resolve_device(value: str) -> torch.device:
    if value.startswith("cuda") and torch.cuda.is_available():
        return torch.device(value)
    return torch.device("cpu")


def _move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _model_dims(config: dict) -> dict:
    model = dict(config.get("model", {}))
    return {
        "latent_channels": int(model.get("latent_channels", 48)),
        "patch_t": int(model.get("patch_t", 1)),
        "patch_h": int(model.get("patch_h", 4)),
        "patch_w": int(model.get("patch_w", 7)),
        "latent_frames": int(model.get("latent_frames", 3)),
        "latent_height": int(model.get("latent_height", 24)),
        "latent_width": int(model.get("latent_width", 42)),
        "route_in_channels": int(model.get("route_in_channels", 8)),
        "route_patch_size": int(model.get("route_patch_size", 8)),
        "agent_dim": int(model.get("agent_dim", 11)),
        "proprio_dim": int(model.get("proprio_dim", 8)),
        "context_dim": int(model.get("context_dim", 9)),
        "action_horizon": int(model.get("action_horizon", 8)),
        "action_dim": int(model.get("action_dim", 3)),
    }


def _split_records(
    config: dict, repo_root: str
) -> tuple[list[dict], list[dict], str, dict]:
    data_cfg = dict(config.get("data", {}))
    cache_dir = resolve(data_cfg.get("packed_cache", ""), repo_root)
    records = list(load_meta(cache_dir)["records"])
    max_records = int(data_cfg.get("max_records", 0))
    seed = int(data_cfg.get("seed", 0))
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
    return train_records, val_records, cache_dir, data_cfg


def build_static_structure_memory(
    config: dict,
    *,
    repo_root: str,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    cfg = dict(config.get("static_structure", {}))
    output_cfg = dict(cfg.get("output", {}))
    log_file = resolve(output_cfg.get("log_file", ""), repo_root)
    if log_fn is None:
        log_fn = make_logger(log_file)
    device = _resolve_device(str(cfg.get("device", "cuda")))
    seed = int(cfg.get("seed", config.get("data", {}).get("seed", 0)))
    torch.manual_seed(seed)
    np.random.seed(seed)
    dims = _model_dims(config)
    train_records, val_records, cache_dir, data_cfg = _split_records(
        config, repo_root
    )
    route_path = resolve(data_cfg.get("route_bev", ""), repo_root)
    train_dataset = PrototypeDataset(
        train_records,
        cache_dir,
        route_bev_path=route_path,
        mode="static",
    )
    val_dataset = PrototypeDataset(
        val_records,
        cache_dir,
        route_bev_path=route_path,
        mode="static",
    )
    batch_size = max(int(cfg.get("batch_size", 128)), 1)
    num_workers = int(cfg.get("num_workers", 0))
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    train_eval_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=False, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    num_prototypes = int(cfg.get("num_prototypes", 256))
    static_dims = {
        key: dims[key]
        for key in (
            "latent_channels",
            "patch_t",
            "patch_h",
            "patch_w",
            "latent_frames",
            "latent_height",
            "latent_width",
            "route_in_channels",
            "route_patch_size",
        )
    }
    model = StaticStructurePrototypeMemory(
        d_model=int(cfg.get("d_model", 96)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        num_prototypes=num_prototypes,
        sinkhorn_iterations=int(cfg.get("sinkhorn_iterations", 3)),
        temperature=float(cfg.get("temperature", 0.1)),
        **static_dims,
    ).to(device)
    log_fn(
        f"static structure train={len(train_records)} val={len(val_records)} "
        f"params={sum(p.numel() for p in model.parameters())} "
        f"prototypes={num_prototypes} device={device}"
    )

    # Warm-start prototypes from real train structure tokens/keys.
    with torch.no_grad():
        warm_tokens = []
        warm_keys = []
        sample_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=min(max(num_prototypes, 1), 64),
            shuffle=True,
            num_workers=0,
        )
        for batch in sample_loader:
            moved = _move(batch, device)
            tokens, keys = model.encoder(
                moved["static_latent"], moved["route_bev"]
            )
            warm_tokens.append(tokens.cpu())
            warm_keys.append(keys.cpu())
            if sum(t.shape[0] for t in warm_tokens) >= num_prototypes:
                break
        tokens_cat = torch.cat(warm_tokens, dim=0)[:num_prototypes]
        keys_cat = torch.cat(warm_keys, dim=0)[:num_prototypes]
        if tokens_cat.shape[0] < num_prototypes:
            repeat = math.ceil(num_prototypes / tokens_cat.shape[0])
            tokens_cat = tokens_cat.repeat(repeat, 1, 1)[:num_prototypes]
            keys_cat = keys_cat.repeat(repeat, 1)[:num_prototypes]
        model.prototype_tokens.data.copy_(tokens_cat.to(device))
        model.prototype_keys.data.copy_(
            F.normalize(keys_cat.float(), dim=-1).to(device)
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(cfg.get("epochs", 10))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    token_weight = float(cfg.get("token_recon_weight", 0.5))
    balance_weight = float(cfg.get("balance_weight", 0.02))
    diversity_weight = float(cfg.get("diversity_weight", 0.02))
    log_every = max(int(cfg.get("log_every_batches", 20)), 1)

    def evaluate() -> dict[str, float]:
        model.eval()
        losses = []
        token_losses = []
        assignments = []
        with torch.no_grad():
            for batch in val_loader:
                moved = _move(batch, device)
                out = model(
                    moved["static_latent"], moved["route_bev"]
                )
                latent_loss = F.smooth_l1_loss(
                    out["reconstructed_latent"].float(),
                    moved["static_latent"].float(),
                    beta=0.05,
                )
                token_loss = F.smooth_l1_loss(
                    out["reconstructed_tokens"].float(),
                    out["tokens"].float(),
                    beta=0.05,
                )
                losses.append(float(latent_loss))
                token_losses.append(float(token_loss))
                assignments.append(
                    out["assignment"].detach().cpu().numpy()
                )
        assignment = np.concatenate(assignments, axis=0)
        usage = assignment.mean(axis=0)
        hard = np.bincount(
            assignment.argmax(axis=1), minlength=num_prototypes
        ).astype(np.float64)
        hard = hard / max(hard.sum(), 1.0)
        stats = usage_stats(usage, hard)
        return {
            "latent_loss": float(np.mean(losses)),
            "token_loss": float(np.mean(token_losses)),
            **stats,
        }

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        running = 0.0
        batches = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader):
            moved = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = model(moved["static_latent"], moved["route_bev"])
            latent_loss = F.smooth_l1_loss(
                out["reconstructed_latent"].float(),
                moved["static_latent"].float(),
                beta=0.05,
            )
            token_loss = F.smooth_l1_loss(
                out["reconstructed_tokens"].float(),
                out["tokens"].detach().float(),
                beta=0.05,
            )
            balance = assignment_balance_loss(out["usage"])
            diversity = diversity_loss(
                model.prototype_keys
            ) + diversity_loss(model.prototype_tokens.mean(dim=1))
            loss = (
                latent_loss
                + token_weight * token_loss
                + balance_weight * balance
                + diversity_weight * diversity
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if batches % log_every == 0:
                log_fn(
                    f"static epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running / batches:.5f} "
                    f"elapsed={time.time() - started:.1f}s"
                )
        scheduler.step()
        val_metrics = evaluate()
        record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "validation": val_metrics,
        }
        history.append(record)
        log_fn(
            f"static epoch={epoch} train_loss={record['train_loss']:.5f} "
            f"val_latent_loss={val_metrics['latent_loss']:.5f} "
            f"val_token_loss={val_metrics['token_loss']:.5f} "
            f"val_active={val_metrics['hard_active_prototypes']} "
            f"seconds={time.time() - started:.1f}"
        )
        if val_metrics["latent_loss"] < best_metric:
            best_metric = val_metrics["latent_loss"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    keys_list = []
    assignment_list = []
    with torch.no_grad():
        for batch in train_eval_loader:
            moved = _move(batch, device)
            _, keys = model.encoder(
                moved["static_latent"], moved["route_bev"]
            )
            assignment = model.assign(keys)
            keys_list.append(F.normalize(keys.float(), dim=-1).cpu().numpy())
            assignment_list.append(
                assignment.detach().cpu().numpy()
            )
    keys_np = np.concatenate(keys_list, axis=0)
    assignment_np = np.concatenate(assignment_list, axis=0)
    member_tokens = [str(r["token"]) for r in train_records]
    member_logs = [str(r.get("log", "")) for r in train_records]
    member_proto = assignment_np.argmax(axis=1).astype(np.int32)
    prototype_usage = assignment_np.mean(axis=0).astype(np.float32)
    hard_usage = np.bincount(
        member_proto, minlength=num_prototypes
    ).astype(np.float64)
    hard_usage = hard_usage / max(hard_usage.sum(), 1.0)
    prototype_keys = F.normalize(
        model.prototype_keys.detach().float(), dim=-1
    ).cpu().numpy()
    prototype_tokens = model.prototype_tokens.detach().float().cpu().numpy()
    prototype_latents = model.prototype_latents().float().cpu().numpy()
    checkpoint_file = resolve(
        output_cfg.get(
            "checkpoint_file",
            "outputs/memwam_model/checkpoints/static_structure_memory.pt",
        ),
        repo_root,
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "model": dims,
                "d_model": int(cfg.get("d_model", 96)),
                "key_dim": int(cfg.get("key_dim", 128)),
                "num_prototypes": num_prototypes,
            },
        },
        checkpoint_file,
    )
    bank_file = resolve(
        output_cfg.get(
            "bank_file",
            "outputs/memwam_model/memory_bank/static_structure_memory.npz",
        ),
        repo_root,
    )
    bank_stats = save_static_structure_bank(
        bank_file,
        keys=prototype_keys,
        tokens=prototype_tokens,
        prototype_latents=prototype_latents,
        prototype_usage=prototype_usage,
        member_tokens=member_tokens,
        member_logs=member_logs,
        member_proto=member_proto,
    )
    summary = {
        "bank_file": bank_file,
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "num_prototypes": num_prototypes,
        "history": history,
        "best_val_latent_loss": best_metric,
        "train_member_usage": usage_stats(
            prototype_usage, hard_usage
        ),
        "key_similarity": key_similarity_stats(prototype_keys),
        "bank_stats": bank_stats,
    }
    summary_file = resolve(
        output_cfg.get(
            "summary_file",
            "outputs/memwam_model/summaries/build_static_structure_memory.json",
        ),
        repo_root,
    )
    if summary_file:
        os.makedirs(
            os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
        )
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log_fn(
        f"static structure memory saved entries={bank_stats['prototypes']} "
        f"members={bank_stats['members']} bank={bank_file}"
    )
    return summary


def build_strategy_memory(
    config: dict,
    *,
    repo_root: str,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    cfg = dict(config.get("strategy", {}))
    output_cfg = dict(cfg.get("output", {}))
    log_file = resolve(output_cfg.get("log_file", ""), repo_root)
    if log_fn is None:
        log_fn = make_logger(log_file)
    device = _resolve_device(str(cfg.get("device", "cuda")))
    seed = int(cfg.get("seed", config.get("data", {}).get("seed", 0)))
    torch.manual_seed(seed)
    np.random.seed(seed)
    dims = _model_dims(config)
    train_records, val_records, cache_dir, data_cfg = _split_records(
        config, repo_root
    )
    dataset_kwargs = {
        "route_bev_path": resolve(data_cfg.get("route_bev", ""), repo_root),
        "agent_tokens_path": resolve(
            data_cfg.get("agent_tokens", ""), repo_root
        ),
        "mode": "strategy",
    }
    train_dataset = PrototypeDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = PrototypeDataset(
        val_records, cache_dir, **dataset_kwargs
    )
    batch_size = max(int(cfg.get("batch_size", 128)), 1)
    num_workers = int(cfg.get("num_workers", 0))
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    train_eval_loader = torch.utils.data.DataLoader(
        train_dataset, shuffle=False, **loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    d_model = int(cfg.get("d_model", 128))
    num_codes = int(cfg.get("num_codes", 64))
    tokenizer = TrajectoryStrategyTokenizer(
        action_horizon=dims["action_horizon"],
        action_dim=dims["action_dim"],
        d_model=d_model,
        num_codes=num_codes,
        temperature=float(cfg.get("tokenizer_temperature", 0.1)),
    ).to(device)
    tokenizer_epochs = int(cfg.get("tokenizer_epochs", 12))
    tokenizer_optimizer = torch.optim.AdamW(
        tokenizer.parameters(),
        lr=float(cfg.get("tokenizer_lr", 5e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    tokenizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        tokenizer_optimizer, T_max=max(tokenizer_epochs, 1)
    )
    tokenizer_history = []
    best_tokenizer_ade = float("inf")
    best_tokenizer_state = None
    for epoch in range(tokenizer_epochs):
        tokenizer.train()
        running = 0.0
        batches = 0
        started = time.time()
        for batch in train_loader:
            moved = _move(batch, device)
            tokenizer_optimizer.zero_grad(set_to_none=True)
            out = tokenizer(moved["action_target"])
            reconstruction = F.smooth_l1_loss(
                out["reconstructed"].float(),
                moved["action_target"].float(),
                beta=0.05,
            )
            codebook_loss = F.mse_loss(
                out["quantized"].float(),
                out["embeddings"].detach().float(),
            )
            commitment_loss = F.mse_loss(
                out["embeddings"].float(),
                out["quantized"].detach().float(),
            )
            balance = assignment_balance_loss(
                out["code_soft"].mean(dim=0)
            )
            loss = (
                reconstruction
                + float(cfg.get("codebook_weight", 0.25))
                * codebook_loss
                + float(cfg.get("commitment_weight", 0.25))
                * commitment_loss
                + float(cfg.get("tokenizer_balance_weight", 0.02))
                * balance
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                tokenizer.parameters(),
                float(cfg.get("grad_clip", 1.0)),
            )
            tokenizer_optimizer.step()
            running += float(loss.detach())
            batches += 1
        tokenizer_scheduler.step()
        tokenizer.eval()
        val_ades = []
        val_losses = []
        val_codes = []
        with torch.no_grad():
            for batch in val_loader:
                moved = _move(batch, device)
                out = tokenizer(moved["action_target"])
                val_losses.append(
                    float(
                        F.smooth_l1_loss(
                            out["reconstructed"].float(),
                            moved["action_target"].float(),
                            beta=0.05,
                        )
                    )
                )
                ade = torch.linalg.norm(
                    out["reconstructed"][..., :2]
                    - moved["action_target"][..., :2],
                    dim=-1,
                ).mean()
                val_ades.append(float(ade))
                val_codes.append(out["code_indices"].cpu().numpy())
        mean_ade = float(np.mean(val_ades))
        codes = np.concatenate(val_codes, axis=0)
        hard_usage = np.bincount(codes, minlength=num_codes).astype(
            np.float64
        )
        hard_usage = hard_usage / max(hard_usage.sum(), 1.0)
        record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "val_loss": float(np.mean(val_losses)),
            "val_ade": mean_ade,
            "active_codes": int((hard_usage > 0).sum()),
        }
        tokenizer_history.append(record)
        log_fn(
            f"tokenizer epoch={epoch} train={record['train_loss']:.5f} "
            f"val={record['val_loss']:.5f} ade={mean_ade:.5f} "
            f"codes={record['active_codes']}/{num_codes} "
            f"seconds={time.time() - started:.1f}"
        )
        if mean_ade < best_tokenizer_ade:
            best_tokenizer_ade = mean_ade
            best_tokenizer_state = {
                key: value.detach().cpu().clone()
                for key, value in tokenizer.state_dict().items()
            }
    if best_tokenizer_state is not None:
        tokenizer.load_state_dict(best_tokenizer_state)
    tokenizer.eval()

    num_prototypes = int(cfg.get("num_prototypes", 256))
    memory = StrategyPrototypeMemory(
        d_model=d_model,
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        num_prototypes=num_prototypes,
        num_codes=num_codes,
        sinkhorn_iterations=int(cfg.get("sinkhorn_iterations", 3)),
        temperature=float(cfg.get("temperature", 0.1)),
        route_in_channels=dims["route_in_channels"],
        route_patch_size=dims["route_patch_size"],
        agent_dim=dims["agent_dim"],
        proprio_dim=dims["proprio_dim"],
        context_dim=dims["context_dim"],
    ).to(device)
    with torch.no_grad():
        warm_keys = []
        for batch in train_loader:
            moved = _move(batch, device)
            keys = memory.key_encoder(
                moved["route_bev"],
                moved["agent_features"],
                moved["agent_mask"],
                moved["proprio"],
                moved["context"],
            )
            warm_keys.append(keys.cpu())
            if sum(k.shape[0] for k in warm_keys) >= num_prototypes:
                break
        keys_cat = torch.cat(warm_keys, dim=0)[:num_prototypes]
        if keys_cat.shape[0] < num_prototypes:
            repeat = math.ceil(num_prototypes / keys_cat.shape[0])
            keys_cat = keys_cat.repeat(repeat, 1)[:num_prototypes]
        memory.prototype_keys.data.copy_(
            F.normalize(keys_cat.float(), dim=-1).to(device)
        )
    log_fn(
        f"strategy train={len(train_records)} val={len(val_records)} "
        f"params={sum(p.numel() for p in memory.parameters())} "
        f"prototypes={num_prototypes} codes={num_codes}"
    )
    epochs = int(cfg.get("epochs", 15))
    optimizer = torch.optim.AdamW(
        memory.parameters(),
        lr=float(cfg.get("lr", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    balance_weight = float(cfg.get("balance_weight", 0.02))
    diversity_weight = float(cfg.get("diversity_weight", 0.02))
    log_every = max(int(cfg.get("log_every_batches", 20)), 1)

    def decode_metrics(
        code_probs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            modes = tokenizer.decode_codes().float()
            top_values, top_indices = code_probs.topk(3, dim=-1)
            top1 = modes[top_indices[:, 0]]
            top3 = modes[top_indices]
            top1_ade = torch.linalg.norm(
                top1[..., :2] - actions[..., :2], dim=-1
            ).mean(dim=-1)
            top3_ade = torch.linalg.norm(
                top3[:, :, :, :2] - actions[:, None, :, :2],
                dim=-1,
            ).mean(dim=-1).min(dim=1).values
            return top1_ade, top3_ade

    def evaluate_memory() -> dict[str, float]:
        memory.eval()
        losses = []
        top1_ades = []
        top3_ades = []
        random_ades = []
        assignments = []
        with torch.no_grad():
            for batch in val_loader:
                moved = _move(batch, device)
                out = memory(
                    moved["route_bev"],
                    moved["agent_features"],
                    moved["agent_mask"],
                    moved["proprio"],
                    moved["context"],
                )
                token_out = tokenizer(moved["action_target"])
                loss = F.nll_loss(
                    out["record_strategy_log_probs"],
                    token_out["code_indices"],
                )
                losses.append(float(loss))
                assignments.append(
                    out["assignment"].detach().cpu().numpy()
                )
                record_probs = out["record_strategy_log_probs"].exp()
                top1, top3 = decode_metrics(
                    record_probs, moved["action_target"]
                )
                top1_ades.append(top1.cpu().numpy())
                top3_ades.append(top3.cpu().numpy())
                modes = tokenizer.decode_codes()
                batch_size = moved["action_target"].shape[0]
                random_indices = torch.arange(
                    batch_size, device=device
                ) % num_codes
                random_modes = modes[random_indices]
                random_ade = torch.linalg.norm(
                    random_modes[..., :2]
                    - moved["action_target"][..., :2],
                    dim=-1,
                ).mean(dim=-1)
                random_ades.append(random_ade.cpu().numpy())
        assignment = np.concatenate(assignments, axis=0)
        usage = assignment.mean(axis=0)
        hard = np.bincount(
            assignment.argmax(axis=1), minlength=num_prototypes
        ).astype(np.float64)
        hard = hard / max(hard.sum(), 1.0)
        stats = usage_stats(usage, hard)
        return {
            "strategy_nll": float(np.mean(losses)),
            "top1_mode_ade": float(np.concatenate(top1_ades).mean()),
            "top3_mode_ade": float(np.concatenate(top3_ades).mean()),
            "random_mode_ade": float(np.concatenate(random_ades).mean()),
            **stats,
        }

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        memory.train()
        tokenizer.eval()
        running = 0.0
        batches = 0
        started = time.time()
        for batch in train_loader:
            moved = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = memory(
                moved["route_bev"],
                moved["agent_features"],
                moved["agent_mask"],
                moved["proprio"],
                moved["context"],
            )
            with torch.no_grad():
                token_out = tokenizer(moved["action_target"])
            strategy_loss = F.nll_loss(
                out["record_strategy_log_probs"],
                token_out["code_indices"],
            )
            balance = assignment_balance_loss(out["usage"])
            diversity = diversity_loss(memory.prototype_keys)
            loss = (
                strategy_loss
                + balance_weight * balance
                + diversity_weight * diversity
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                memory.parameters(), float(cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if batches % log_every == 0:
                log_fn(
                    f"strategy epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running / batches:.5f} "
                    f"elapsed={time.time() - started:.1f}s"
                )
        scheduler.step()
        val_metrics = evaluate_memory()
        record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "validation": val_metrics,
        }
        history.append(record)
        log_fn(
            f"strategy epoch={epoch} train={record['train_loss']:.5f} "
            f"val_nll={val_metrics['strategy_nll']:.5f} "
            f"top1_ade={val_metrics['top1_mode_ade']:.5f} "
            f"top3_ade={val_metrics['top3_mode_ade']:.5f} "
            f"active={val_metrics['hard_active_prototypes']} "
            f"seconds={time.time() - started:.1f}"
        )
        if val_metrics["strategy_nll"] < best_metric:
            best_metric = val_metrics["strategy_nll"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in memory.state_dict().items()
            }
    if best_state is not None:
        memory.load_state_dict(best_state)
    memory.eval()

    keys_list = []
    assignment_list = []
    with torch.no_grad():
        for batch in train_eval_loader:
            moved = _move(batch, device)
            keys = memory.key_encoder(
                moved["route_bev"],
                moved["agent_features"],
                moved["agent_mask"],
                moved["proprio"],
                moved["context"],
            )
            assignment = memory.assign(keys)
            keys_list.append(F.normalize(keys.float(), dim=-1).cpu().numpy())
            assignment_list.append(
                assignment.detach().cpu().numpy()
            )
    assignment_np = np.concatenate(assignment_list, axis=0)
    member_tokens = [str(r["token"]) for r in train_records]
    member_logs = [str(r.get("log", "")) for r in train_records]
    member_proto = assignment_np.argmax(axis=1).astype(np.int32)
    prototype_usage = assignment_np.mean(axis=0).astype(np.float32)
    hard_usage = np.bincount(
        member_proto, minlength=num_prototypes
    ).astype(np.float64)
    hard_usage = hard_usage / max(hard_usage.sum(), 1.0)
    prototype_keys = F.normalize(
        memory.prototype_keys.detach().float(), dim=-1
    ).cpu().numpy()
    prototype_strategy_probs = torch.softmax(
        memory.prototype_strategy_logits.detach().float(), dim=-1
    ).cpu().numpy()
    strategy_trajectories = (
        tokenizer.decode_codes().detach().float().cpu().numpy()
    )
    val_codes = []
    with torch.no_grad():
        for batch in val_loader:
            moved = _move(batch, device)
            token_out = tokenizer(moved["action_target"])
            val_codes.append(token_out["code_indices"].cpu().numpy())
    val_codes_np = np.concatenate(val_codes, axis=0)
    code_usage = np.bincount(val_codes_np, minlength=num_codes).astype(
        np.float64
    )
    code_usage = code_usage / max(code_usage.sum(), 1.0)
    checkpoint_file = resolve(
        output_cfg.get(
            "checkpoint_file",
            "outputs/memwam_model/checkpoints/strategy_memory.pt",
        ),
        repo_root,
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "tokenizer_state_dict": tokenizer.state_dict(),
            "memory_state_dict": memory.state_dict(),
            "config": {
                "model": dims,
                "d_model": d_model,
                "key_dim": int(cfg.get("key_dim", 128)),
                "num_prototypes": num_prototypes,
                "num_codes": num_codes,
            },
        },
        checkpoint_file,
    )
    bank_file = resolve(
        output_cfg.get(
            "bank_file",
            "outputs/memwam_model/memory_bank/strategy_memory.npz",
        ),
        repo_root,
    )
    bank_stats = save_strategy_bank(
        bank_file,
        keys=prototype_keys,
        strategy_probs=prototype_strategy_probs,
        strategy_trajectories=strategy_trajectories,
        prototype_usage=prototype_usage,
        member_tokens=member_tokens,
        member_logs=member_logs,
        member_proto=member_proto,
    )
    summary = {
        "bank_file": bank_file,
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "num_prototypes": num_prototypes,
        "num_codes": num_codes,
        "tokenizer_history": tokenizer_history,
        "best_tokenizer_val_ade": best_tokenizer_ade,
        "history": history,
        "best_val_strategy_nll": best_metric,
        "train_member_usage": usage_stats(
            prototype_usage, hard_usage
        ),
        "tokenizer_code_usage": {
            "active_codes": int((code_usage > 0).sum()),
            "entropy": float(
                -(code_usage * np.log(np.clip(code_usage, 1e-12, None))).sum()
                / max(math.log(num_codes), 1e-8)
            ),
        },
        "key_similarity": key_similarity_stats(prototype_keys),
        "bank_stats": bank_stats,
    }
    summary_file = resolve(
        output_cfg.get(
            "summary_file",
            "outputs/memwam_model/summaries/build_strategy_memory.json",
        ),
        repo_root,
    )
    if summary_file:
        os.makedirs(
            os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
        )
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log_fn(
        f"strategy memory saved entries={bank_stats['prototypes']} "
        f"members={bank_stats['members']} bank={bank_file}"
    )
    return summary
