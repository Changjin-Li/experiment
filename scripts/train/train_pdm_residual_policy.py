"""Distill PDM-best candidate directions into a residual memory policy."""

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

from memwam.data.action_utils import denormalize_action_poses
from memwam.data.packed import load_meta, move_batch
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.model.memory.action_prior_injection import (
    build_action_prior_reader,
)
from memwam.model.memory.action_residual_refiner import (
    ActionResidualRefiner,
)
from memwam.model.memory.pdm_critic import PDMUtilityCritic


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/pdm_residual_policy.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--safety_weight", type=float, default=-1.0)
    parser.add_argument("--loss_beta", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--zero_target_weight", type=float, default=-1.0)
    parser.add_argument("--residual_l2_weight", type=float, default=-1.0)
    parser.add_argument("--lr", type=float, default=-1.0)
    parser.add_argument("--epochs_override", type=int, default=-1)
    parser.add_argument("--init_policy", default="")
    parser.add_argument("--checkpoint_out", default="")
    parser.add_argument("--log_out", default="")
    parser.add_argument("--summary_out", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["pdm_residual_policy"])
    cfg["output"] = dict(cfg["output"])
    if args.safety_weight >= 0.0:
        cfg["safety_weight"] = args.safety_weight
    if args.loss_beta >= 0.0:
        cfg["loss_beta"] = args.loss_beta
    if args.seed >= 0:
        cfg["seed"] = args.seed
    if args.zero_target_weight >= 0.0:
        cfg["zero_target_weight"] = args.zero_target_weight
    if args.residual_l2_weight >= 0.0:
        cfg["residual_l2_weight"] = args.residual_l2_weight
    if args.lr >= 0.0:
        cfg["lr"] = args.lr
    if args.epochs_override >= 0:
        args.epochs = args.epochs_override
    if args.init_policy:
        cfg["init_policy_checkpoint"] = (
            "" if args.init_policy == "none" else args.init_policy
        )
    if args.checkpoint_out:
        cfg["output"]["checkpoint_file"] = args.checkpoint_out
    if args.log_out:
        cfg["output"]["log_file"] = args.log_out
    if args.summary_out:
        cfg["output"]["summary_file"] = args.summary_out
    data_cfg = dict(config["data"])
    with open(resolve(cfg["refiner_config"]), "r", encoding="utf-8") as handle:
        refiner_config = yaml.safe_load(handle)
    refiner_cfg = dict(refiner_config["action_residual_refiner"])
    log_file = resolve(cfg["output"]["log_file"])
    if os.path.isfile(log_file):
        os.remove(log_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    payload = torch.load(
        resolve(cfg["refiner_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    reader, _ = build_action_prior_reader(
        resolve(refiner_cfg["memory_checkpoint"]),
        resolve(refiner_cfg["memory_bank"]),
        retrieval_top_m=int(refiner_cfg.get("retrieval_top_m", 8)),
        refinement_blocks=int(refiner_cfg.get("refinement_blocks", 2)),
        heads=int(refiner_cfg.get("heads", 4)),
        dropout=float(refiner_cfg.get("dropout", 0.05)),
        ap_config=dict(refiner_config.get("action_prior", {})),
        device=device,
    )
    reader.load_state_dict(payload["memory_state_dict"], strict=True)
    reader.eval()
    for parameter in reader.parameters():
        parameter.requires_grad_(False)

    critic = None
    if float(cfg.get("safety_weight", 0.0)) > 0.0:
        with open(
            resolve(cfg["critic_config"]), "r", encoding="utf-8"
        ) as handle:
            critic_config = yaml.safe_load(handle)
        critic_cfg = dict(critic_config["candidate_pdm_critic"])
        critic_payload = torch.load(
            resolve(cfg["critic_checkpoint"]),
            map_location="cpu",
            weights_only=False,
        )
        critic_dims = dict(critic_payload["model_config"])
        critic = PDMUtilityCritic(
            d_model=int(critic_cfg.get("d_model", 192)),
            heads=int(critic_cfg.get("heads", 4)),
            dropout=float(critic_cfg.get("dropout", 0.15)),
            num_blocks=int(critic_cfg.get("num_blocks", 3)),
            **{
                key: int(critic_dims[key])
                for key in (
                    "visual_dim",
                    "route_in_channels",
                    "route_patch_size",
                    "agent_dim",
                    "proprio_dim",
                    "context_dim",
                    "action_horizon",
                    "action_dim",
                )
            },
        ).to(device)
        critic.load_state_dict(
            critic_payload["state_dict"], strict=True
        )
        critic.eval()
        for parameter in critic.parameters():
            parameter.requires_grad_(False)

    cache_dir = resolve(data_cfg["packed_cache"])
    records_all = list(load_meta(cache_dir)["records"])
    record_by_token = {str(r["token"]): r for r in records_all}

    def precompute(label_path: str):
        data = np.load(resolve(label_path), allow_pickle=True)
        tokens = [str(t) for t in data["tokens"].tolist()]
        actions = np.asarray(data["actions"], dtype=np.float32)
        pdms = np.asarray(data["labels"][:, :, 0], dtype=np.float32)
        best_index = pdms.argmax(axis=1)
        base = actions[:, 0].astype(np.float32)
        targets = actions[
            np.arange(len(tokens)), best_index
        ].astype(np.float32)
        records = [record_by_token[t] for t in tokens]
        dataset = InjectionDataset(
            records,
            cache_dir,
            route_bev_path=resolve(data_cfg["route_bev"]),
            agent_tokens_path=resolve(data_cfg["agent_tokens"]),
            visual_features_path=resolve(data_cfg["visual_features"]),
            mode="action",
            require_targets=False,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=int(cfg.get("batch_size", 64)),
            shuffle=False,
            num_workers=0,
        )
        tokens_out = []
        masks_out = []
        scene_tokens = []
        scene_masks = []
        scene_keys = []
        scene_pooled = []
        with torch.no_grad():
            for batch in loader:
                moved = move_batch(batch, device)
                out = reader(
                    route_bev=moved["route_bev"],
                    agent_features=moved["agent_features"],
                    agent_mask=moved["agent_mask"],
                    proprio=moved["proprio"],
                    context=moved["context"],
                    visual_features=moved["visual_features"],
                    logs=[str(v) for v in batch["log"]],
                    memory_mode="on",
                    shuffle_seed=int(cfg.get("shuffle_seed", 1234)),
                )
                tokens_out.append(
                    out["memory_tokens"].detach().cpu()
                )
                masks_out.append(
                    out["memory_token_mask"].detach().cpu()
                )
                if critic is not None:
                    scene = critic.encode_scene(
                        route_bev=moved["route_bev"],
                        agent_features=moved["agent_features"],
                        agent_mask=moved["agent_mask"],
                        proprio=moved["proprio"],
                        context=moved["context"],
                        visual_features=moved["visual_features"],
                    )
                    scene_tokens.append(scene["tokens"].cpu())
                    scene_masks.append(scene["mask"].cpu())
                    scene_keys.append(scene["key"].cpu())
                    scene_pooled.append(scene["pooled"].cpu())
        memory_tokens = torch.cat(tokens_out, dim=0)
        memory_mask = torch.cat(masks_out, dim=0)
        log(
            f"precomputed {label_path} tokens={len(tokens)} "
            f"oracle_pdms={float(pdms.max(axis=1).mean()):.4f}",
            log_file,
        )
        return {
            "tokens": tokens,
            "logs": [str(r["log"]) for r in records],
            "memory_tokens": memory_tokens,
            "memory_mask": memory_mask,
            "base": torch.from_numpy(base),
            "targets": torch.from_numpy(targets),
            "pdms": pdms,
            "scene_tokens": torch.cat(scene_tokens, dim=0)
            if scene_tokens
            else None,
            "scene_mask": torch.cat(scene_masks, dim=0)
            if scene_masks
            else None,
            "scene_key": torch.cat(scene_keys, dim=0)
            if scene_keys
            else None,
            "scene_pooled": torch.cat(scene_pooled, dim=0)
            if scene_pooled
            else None,
        }

    train_label_paths = cfg["train_labels"]
    if isinstance(train_label_paths, str):
        train_label_paths = [train_label_paths]
    train_label_paths = list(train_label_paths) + list(
        cfg.get("extra_train_labels", [])
    )
    train_parts = [precompute(path) for path in train_label_paths]
    if len(train_parts) > 1:
        train_data = {
            key: [
                item for part in train_parts for item in part[key]
            ]
            for key in ("tokens", "logs")
        }
        for key in (
            "memory_tokens",
            "memory_mask",
            "base",
            "targets",
        ):
            train_data[key] = torch.cat(
                [part[key] for part in train_parts], dim=0
            )
        if critic is not None:
            for key in (
                "scene_tokens",
                "scene_mask",
                "scene_key",
                "scene_pooled",
            ):
                train_data[key] = torch.cat(
                    [part[key] for part in train_parts], dim=0
                )
        log(
            f"combined train tokens={len(train_data['tokens'])}",
            log_file,
        )
    else:
        train_data = train_parts[0]
    val_data = precompute(cfg["val_labels"])
    dims = config["model"]
    policy = ActionResidualRefiner(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        blocks=int(cfg.get("policy_blocks", 2)),
        memory_dim=int(cfg.get("memory_dim", 0)),
    ).to(device)
    init_policy = resolve(cfg.get("init_policy_checkpoint", ""))
    if init_policy:
        init_payload = torch.load(
            init_policy, map_location="cpu", weights_only=False
        )
        report = policy.load_state_dict(
            init_payload["state_dict"], strict=False
        )
        log(
            f"init_policy={init_policy} "
            f"missing={len(report.missing_keys)} "
            f"unexpected={len(report.unexpected_keys)}",
            log_file,
        )
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = (
        args.epochs if args.epochs >= 0 else int(cfg.get("epochs", 100))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    train_memory = train_data["memory_tokens"].to(device)
    train_mask = train_data["memory_mask"].to(device)
    train_base = train_data["base"].to(device)
    train_delta = (train_data["targets"] - train_data["base"]).to(device)
    val_memory = val_data["memory_tokens"].to(device)
    val_mask = val_data["memory_mask"].to(device)
    val_base = val_data["base"].to(device)
    val_delta = (val_data["targets"] - val_data["base"]).to(device)
    train_scene = None
    if critic is not None:
        train_scene = {
            "tokens": train_data["scene_tokens"].to(device),
            "mask": train_data["scene_mask"].to(device),
            "key": train_data["scene_key"].to(device),
            "pooled": train_data["scene_pooled"].to(device),
        }
    safety_weight = float(cfg.get("safety_weight", 0.0))
    apply_alpha = float(cfg.get("apply_alpha", 0.25))
    best_metric = float("inf")
    best_state = None
    history = []
    for epoch in range(epochs):
        policy.train()
        permutation = torch.randperm(train_memory.shape[0], device=device)
        running = {
            "loss": 0.0,
            "l1": 0.0,
            "safety": 0.0,
        }
        batches = 0
        for start in range(
            0, train_memory.shape[0], int(cfg.get("batch_size", 64))
        ):
            index = permutation[start : start + int(cfg.get("batch_size", 64))]
            optimizer.zero_grad(set_to_none=True)
            prediction = policy(
                train_base[index],
                train_memory[index],
                train_mask[index],
            )
            loss_beta = float(cfg.get("loss_beta", 0.0))
            target = train_delta[index]
            zero_weight = float(cfg.get("zero_target_weight", 0.0))
            if zero_weight > 0.0:
                sample_weight = torch.ones(
                    target.shape[0],
                    device=device,
                    dtype=target.dtype,
                )
                is_zero = target.abs().sum(dim=(1, 2)) < 1e-8
                sample_weight = torch.where(
                    is_zero,
                    torch.full_like(sample_weight, 1.0 + zero_weight),
                    sample_weight,
                )
            else:
                sample_weight = None
            if loss_beta > 0.0:
                element_loss = F.smooth_l1_loss(
                    prediction,
                    target,
                    beta=loss_beta,
                    reduction="none",
                ).mean(dim=(1, 2))
            else:
                element_loss = F.l1_loss(
                    prediction, target, reduction="none"
                ).mean(dim=(1, 2))
            if sample_weight is not None:
                l1_loss = (
                    element_loss * sample_weight
                ).sum() / sample_weight.sum()
            else:
                l1_loss = element_loss.mean()
            safety_loss = l1_loss.new_zeros(())
            if critic is not None and safety_weight > 0.0:
                refined = train_base[index] + apply_alpha * prediction
                scene_batch = {
                    key: value[index]
                    for key, value in train_scene.items()
                }
                ref_scores = critic.score_trajectories(
                    refined, scene_batch
                )
                with torch.no_grad():
                    base_scores = critic.score_trajectories(
                        train_base[index], scene_batch
                    )
                ref_prob = ref_scores["probabilities"]
                base_prob = base_scores["probabilities"]
                component_weights = list(
                    cfg.get(
                        "safety_component_weights",
                        [1.0, 1.0, 0.0, 1.0, 1.0],
                    )
                )
                penalty = F.relu(
                    base_scores["pdms"] - ref_scores["pdms"]
                )
                for column, weight in enumerate(component_weights):
                    if float(weight) != 0.0:
                        penalty = penalty + float(weight) * F.relu(
                            base_prob[:, column] - ref_prob[:, column]
                        )
                safety_loss = penalty.mean()
            l2_weight = float(cfg.get("residual_l2_weight", 0.0))
            norm_loss = (prediction ** 2).mean()
            loss = (
                l1_loss
                + safety_weight * safety_loss
                + l2_weight * norm_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), float(cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            running["loss"] += float(loss.detach())
            running["l1"] += float(l1_loss.detach())
            running["safety"] += float(safety_loss.detach())
            batches += 1
        scheduler.step()
        policy.eval()
        with torch.no_grad():
            val_prediction = policy(
                val_base, val_memory, val_mask
            )
            val_l1 = float(F.l1_loss(val_prediction, val_delta))
        history.append(
            {
                "epoch": epoch,
                "train_loss": running["loss"] / max(batches, 1),
                "train_l1": running["l1"] / max(batches, 1),
                "train_safety": running["safety"] / max(batches, 1),
                "val_l1": val_l1,
            }
        )
        if epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1:
            log(
                f"pdm-residual-policy epoch={epoch} "
                f"train_loss={history[-1]['train_loss']:.5f} "
                f"l1={history[-1]['train_l1']:.5f} "
                f"safety={history[-1]['train_safety']:.4f} "
                f"val_l1={val_l1:.5f}",
                log_file,
            )
        if val_l1 < best_metric:
            best_metric = val_l1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in policy.state_dict().items()
            }
    if best_state is not None:
        policy.load_state_dict(best_state)
    checkpoint_file = resolve(cfg["output"]["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "state_dict": best_state,
            "config": cfg,
            "model_config": dims,
        },
        checkpoint_file,
    )
    val_pdm = None
    if cfg.get("score_val_pdm", True):
        from memwam.eval.pdm_pool import PdmPool

        policy.eval()
        alphas = [
            float(value)
            for value in cfg.get("eval_alphas", [0.1, 0.25, 0.5, 1.0])
        ]
        with torch.no_grad():
            residual = policy(val_base, val_memory, val_mask)
        items = []
        for i in range(residual.shape[0]):
            poses = []
            for alpha in alphas:
                action = (
                    val_base[i].cpu().numpy()
                    + alpha * residual[i].cpu().numpy()
                )
                poses.append(
                    denormalize_action_poses(action).astype(np.float32)
                )
            items.append(
                (val_data["logs"][i], val_data["tokens"][i], poses)
            )
        started = time.time()
        with PdmPool(
            str(cfg.get("pdm_split", "trainval")),
            workers=int(cfg.get("pdm_workers", 24)),
        ) as pool:
            scored = pool.score_many(items)
        base_pdms = val_data["pdms"][:, 0]
        results = {
            "base_pdms": float(base_pdms.mean()),
            "oracle_pdms": float(val_data["pdms"].max(axis=1).mean()),
            "alphas": {},
            "elapsed": time.time() - started,
        }
        for ai, alpha in enumerate(alphas):
            pdms = np.asarray(
                [row[ai]["pdms"] for row in scored], dtype=np.float32
            )
            results["alphas"][str(alpha)] = {
                "pdms": float(pdms.mean()),
                "delta_vs_base": float(pdms.mean() - base_pdms.mean()),
            }
        val_pdm = results
        log(f"val_pdm={json.dumps(val_pdm)}", log_file)
    summary = {
        "checkpoint_file": checkpoint_file,
        "best_val_l1": best_metric,
        "history": history,
        "val_pdm": val_pdm,
    }
    summary_file = resolve(cfg["output"]["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"saved checkpoint={checkpoint_file}", log_file)


if __name__ == "__main__":
    main()
