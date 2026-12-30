"""Build action-prior prototype memory with local multimodal modes."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from memwam.memory.prototype.builders import (
    _model_dims,
    _move,
    _resolve_device,
    _split_records,
    key_similarity_stats,
    make_logger,
    resolve,
    usage_stats,
)
from memwam.memory.prototype.dataset import PrototypeDataset
from memwam.memory.prototype.storage import save_action_prior_bank
from memwam.model.memory.action_prior import ActionPriorPrototypeMemory
from memwam.model.memory.assignment import assignment_balance_loss


def _evaluate(
    model: ActionPriorPrototypeMemory,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    *,
    top_m: int,
    shuffle_seed: int,
) -> dict[str, float]:
    model.eval()
    metrics = {
        "nll": [],
        "top1_ade": [],
        "top1_fde": [],
        "top1_proto_oracle_ade": [],
        "beam_oracle_ade": [],
        "random_beam_oracle_ade": [],
        "random_mode_ade": [],
        "usage": [],
    }
    generator = torch.Generator(device=device)
    generator.manual_seed(int(shuffle_seed))
    with torch.no_grad():
        for batch in loader:
            moved = _move(batch, device)
            out = model(
                moved["route_bev"],
                moved["agent_features"],
                moved["agent_mask"],
                moved["proprio"],
                moved["context"],
                moved["visual_features"],
            )
            actions = moved["action_target"].float()
            batch_size = actions.shape[0]
            nll = model.mixture_negative_log_likelihood(
                actions, out["posterior"]
            )
            metrics["nll"].append(float(nll))
            modes = model.modes.float()
            mode_probs = model.mode_probs()
            posterior = out["posterior"]
            scores = posterior[:, :, None] * mode_probs[None]
            flat = scores.reshape(batch_size, -1)
            best_flat = flat.argmax(dim=-1)
            proto = best_flat // model.num_modes
            mode_index = best_flat % model.num_modes
            top1 = modes[proto, mode_index]
            difference = top1[..., :2] - actions[..., :2]
            metrics["top1_ade"].append(
                float(torch.linalg.norm(difference, dim=-1).mean())
            )
            metrics["top1_fde"].append(
                float(torch.linalg.norm(difference[:, -1], dim=-1).mean())
            )
            selected = posterior.topk(
                min(int(top_m), model.num_prototypes), dim=-1
            ).indices
            candidates = modes[selected]
            ade_matrix = torch.linalg.norm(
                candidates[..., :2]
                - actions[:, None, None, :, :2],
                dim=-1,
            ).mean(dim=-1)
            metrics["top1_proto_oracle_ade"].append(
                float(ade_matrix[:, 0].min(dim=-1).values.mean())
            )
            metrics["beam_oracle_ade"].append(
                float(ade_matrix.reshape(batch_size, -1).min(dim=-1).values.mean())
            )
            random_selected = torch.randint(
                0,
                model.num_prototypes,
                (batch_size, selected.shape[1]),
                generator=generator,
                device=device,
            )
            random_candidates = modes[random_selected]
            random_matrix = torch.linalg.norm(
                random_candidates[..., :2]
                - actions[:, None, None, :, :2],
                dim=-1,
            ).mean(dim=-1)
            metrics["random_beam_oracle_ade"].append(
                float(random_matrix.reshape(batch_size, -1).min(dim=-1).values.mean())
            )
            random_modes = modes[
                random_selected[:, 0],
                torch.randint(
                    0,
                    model.num_modes,
                    (batch_size,),
                    generator=generator,
                    device=device,
                ),
            ]
            metrics["random_mode_ade"].append(
                float(
                    torch.linalg.norm(
                        random_modes[..., :2] - actions[..., :2], dim=-1
                    ).mean()
                )
            )
            metrics["usage"].append(out["usage"].cpu().numpy())
    usage_rows = np.stack(metrics.pop("usage"), axis=0)
    usage = usage_rows.mean(axis=0)
    result = {
        key: float(np.mean(np.asarray(values)))
        for key, values in metrics.items()
    }
    result.update(
        {
            "retrieval_beam_gain": result["random_beam_oracle_ade"]
            - result["beam_oracle_ade"],
            "usage_entropy": float(
                -(
                    usage * np.log(np.clip(usage, 1e-12, None))
                ).sum()
                / max(math.log(max(usage.shape[0], 2)), 1e-8)
            ),
            "active_prototypes": int((usage > 1e-6).sum()),
            "usage_max": float(usage.max()),
        }
    )
    return result


def build_action_prior_memory(
    config: dict,
    *,
    repo_root: str,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    cfg = dict(config.get("action_prior", {}))
    output_cfg = dict(cfg.get("output", {}))
    log_file = resolve(output_cfg.get("log_file", ""), repo_root)
    if log_fn is None:
        log_fn = make_logger(log_file)
    device = _resolve_device(str(cfg.get("device", "cuda")))
    seed = int(cfg.get("seed", config.get("data", {}).get("seed", 0)))
    torch.manual_seed(seed)
    np.random.seed(seed)
    dims = _model_dims(config)
    dims["visual_dim"] = int(
        config.get("model", {}).get("visual_dim", 7055)
    )
    train_records, val_records, cache_dir, data_cfg = _split_records(
        config, repo_root
    )
    visual_path = resolve(data_cfg.get("visual_features", ""), repo_root)
    if not visual_path or not os.path.isfile(visual_path):
        raise FileNotFoundError(
            f"action-prior memory requires visual features: {visual_path}"
        )
    dataset_kwargs = {
        "route_bev_path": resolve(data_cfg.get("route_bev", ""), repo_root),
        "agent_tokens_path": resolve(
            data_cfg.get("agent_tokens", ""), repo_root
        ),
        "visual_features_path": visual_path,
        "mode": "strategy",
    }
    train_dataset = PrototypeDataset(
        train_records, cache_dir, **dataset_kwargs
    )
    val_dataset = PrototypeDataset(val_records, cache_dir, **dataset_kwargs)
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
    num_modes = int(cfg.get("num_modes", 8))
    model = ActionPriorPrototypeMemory(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        num_blocks=int(cfg.get("num_blocks", 2)),
        num_prototypes=num_prototypes,
        num_modes=num_modes,
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        visual_dim=int(dims["visual_dim"]),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
        sinkhorn_iterations=int(cfg.get("sinkhorn_iterations", 3)),
        temperature=float(cfg.get("temperature", 0.1)),
        bandwidth=float(cfg.get("bandwidth", 0.12)),
    ).to(device)

    # Warm-start prototype keys and local modes from real training scenes.
    with torch.no_grad():
        warm_keys = []
        warm_actions = []
        collected = 0
        sample_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=min(batch_size, 128),
            shuffle=True,
            num_workers=0,
        )
        target_samples = max(
            int(cfg.get("warm_start_samples", 4096)),
            num_prototypes * num_modes,
        )
        for batch in sample_loader:
            moved = _move(batch, device)
            _, _, pooled = model.key_encoder.encode_tokens(
                moved["route_bev"],
                moved["agent_features"],
                moved["agent_mask"],
                moved["proprio"],
                moved["context"],
                moved["visual_features"],
            )
            keys = F.normalize(
                model.key_encoder.key_mlp(pooled).float(), dim=-1
            )
            warm_keys.append(keys.cpu())
            warm_actions.append(
                moved["action_target"].float().reshape(keys.shape[0], -1).cpu()
            )
            collected += keys.shape[0]
            if collected >= target_samples:
                break
        keys_sample = torch.cat(warm_keys, dim=0)[:target_samples].to(device)
        actions_sample = torch.cat(warm_actions, dim=0)[:target_samples].to(
            device
        )
        order = torch.randperm(keys_sample.shape[0], device=device)
        first = int(order[0])
        selected = [first]
        farthest_similarity = keys_sample @ keys_sample[first]
        for _ in range(num_prototypes - 1):
            candidate = int(
                torch.argmin(farthest_similarity).item()
            )
            selected.append(candidate)
            farthest_similarity = torch.maximum(
                farthest_similarity,
                keys_sample @ keys_sample[candidate],
            )
        prototype_keys = keys_sample[selected]
        similarity = prototype_keys @ keys_sample.T
        nearest = similarity.topk(num_modes, dim=-1).indices
        warm_modes = actions_sample[nearest]
        model.prototype_keys.data.copy_(
            F.normalize(prototype_keys.float(), dim=-1)
        )
        model.mode_trajectories.data.copy_(warm_modes)
        log_fn(
            f"warm start prototypes={num_prototypes} modes={num_modes} "
            f"samples={keys_sample.shape[0]}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 5e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(cfg.get("epochs", 20))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    kl_weight = float(cfg.get("adaptation_kl_weight", 0.5))
    balance_weight = float(cfg.get("balance_weight", 0.2))
    key_diversity_weight = float(cfg.get("key_diversity_weight", 0.02))
    mode_diversity_weight = float(cfg.get("mode_diversity_weight", 0.01))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    log_every = max(int(cfg.get("log_every_batches", 20)), 1)
    eval_top_m = int(cfg.get("eval_top_m", 4))
    shuffle_seed = int(cfg.get("shuffle_seed", 1234))
    log_fn(
        f"action-prior train={len(train_records)} val={len(val_records)} "
        f"prototypes={num_prototypes} modes={num_modes} "
        f"params={sum(p.numel() for p in model.parameters())} "
        f"device={device}"
    )
    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        running = {}
        batches = 0
        started = time.time()
        for batch in train_loader:
            moved = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                moved["route_bev"],
                moved["agent_features"],
                moved["agent_mask"],
                moved["proprio"],
                moved["context"],
                moved["visual_features"],
            )
            nll = model.mixture_negative_log_likelihood(
                moved["action_target"], out["posterior"]
            )
            adaptation = model.adaptation_kl(
                out["sinkhorn"], out["posterior"]
            )
            balance = assignment_balance_loss(out["usage"])
            key_diversity = model.prototype_diversity_loss()
            mode_diversity = model.mode_diversity_loss()
            loss = (
                nll
                + kl_weight * adaptation
                + balance_weight * balance
                + key_diversity_weight * key_diversity
                + mode_diversity_weight * mode_diversity
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            values = {
                "loss": float(loss.detach()),
                "nll": float(nll.detach()),
                "kl": float(adaptation.detach()),
                "balance": float(balance.detach()),
                "key_div": float(key_diversity.detach()),
                "mode_div": float(mode_diversity.detach()),
                "temperature": float(model.temperature().detach()),
            }
            for key, value in values.items():
                running[key] = running.get(key, 0.0) + value
            batches += 1
            if batches % log_every == 0:
                log_fn(
                    f"action-prior epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running['loss'] / batches:.5f} "
                    f"nll={running['nll'] / batches:.5f} "
                    f"temp={running['temperature'] / batches:.4f} "
                    f"elapsed={time.time() - started:.1f}s"
                )
        scheduler.step()
        val_metrics = _evaluate(
            model,
            val_loader,
            device,
            top_m=eval_top_m,
            shuffle_seed=shuffle_seed,
        )
        record = {
            "epoch": epoch,
            "train": {
                key: value / max(batches, 1)
                for key, value in running.items()
            },
            "validation": val_metrics,
        }
        history.append(record)
        log_fn(
            f"action-prior epoch={epoch} train_nll={record['train']['nll']:.5f} "
            f"val_nll={val_metrics['nll']:.5f} "
            f"top1_ade={val_metrics['top1_ade']:.5f} "
            f"beam_oracle_ade={val_metrics['beam_oracle_ade']:.5f} "
            f"random_beam_oracle_ade={val_metrics['random_beam_oracle_ade']:.5f} "
            f"active={val_metrics['active_prototypes']} "
            f"seconds={time.time() - started:.1f}"
        )
        if val_metrics["nll"] < best_metric:
            best_metric = val_metrics["nll"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_assignments = []
    with torch.no_grad():
        for batch in train_eval_loader:
            moved = _move(batch, device)
            keys = model.key_encoder(
                moved["route_bev"],
                moved["agent_features"],
                moved["agent_mask"],
                moved["proprio"],
                moved["context"],
                moved["visual_features"],
            )
            train_assignments.append(
                model.assign(keys)["posterior"].cpu().numpy()
            )
    assignment_np = np.concatenate(train_assignments, axis=0)
    member_proto = assignment_np.argmax(axis=1).astype(np.int32)
    prototype_usage = assignment_np.mean(axis=0).astype(np.float32)
    hard_usage = np.bincount(
        member_proto, minlength=num_prototypes
    ).astype(np.float64)
    hard_usage = hard_usage / max(hard_usage.sum(), 1.0)
    prototype_keys = F.normalize(
        model.prototype_keys.detach().float(), dim=-1
    ).cpu().numpy()
    mode_trajectories = model.modes.detach().float().cpu().numpy()
    mode_probs = model.mode_probs().detach().float().cpu().numpy()
    checkpoint_file = resolve(
        output_cfg.get(
            "checkpoint_file",
            "outputs/memwam_model/checkpoints/action_prior_memory.pt",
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
                "d_model": int(cfg.get("d_model", 128)),
                "heads": int(cfg.get("heads", 4)),
                "dropout": float(cfg.get("dropout", 0.05)),
                "num_blocks": int(cfg.get("num_blocks", 2)),
                "key_dim": int(cfg.get("key_dim", 128)),
                "num_prototypes": num_prototypes,
                "num_modes": num_modes,
                "temperature": float(model.temperature().detach()),
                "bandwidth": float(cfg.get("bandwidth", 0.12)),
            },
        },
        checkpoint_file,
    )
    bank_file = resolve(
        output_cfg.get(
            "bank_file",
            "outputs/memwam_model/memory_bank/action_prior_memory.npz",
        ),
        repo_root,
    )
    bank_stats = save_action_prior_bank(
        bank_file,
        keys=prototype_keys,
        mode_trajectories=mode_trajectories,
        mode_probs=mode_probs,
        prototype_usage=prototype_usage,
        member_tokens=[str(r["token"]) for r in train_records],
        member_logs=[str(r.get("log", "")) for r in train_records],
        member_proto=member_proto,
    )
    summary = {
        "bank_file": bank_file,
        "checkpoint_file": checkpoint_file,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "num_prototypes": num_prototypes,
        "num_modes": num_modes,
        "history": history,
        "best_val_nll": best_metric,
        "final_validation": history[-1]["validation"] if history else {},
        "train_member_usage": usage_stats(
            prototype_usage, hard_usage
        ),
        "key_similarity": key_similarity_stats(prototype_keys),
        "bank_stats": bank_stats,
    }
    summary_file = resolve(
        output_cfg.get(
            "summary_file",
            "outputs/memwam_model/summaries/build_action_prior_memory.json",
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
        f"action-prior memory saved entries={bank_stats['prototypes']} "
        f"members={bank_stats['members']} modes={num_modes} bank={bank_file}"
    )
    return summary
