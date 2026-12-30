"""Distill PDM-best retrieved trajectories into a scene-memory policy head."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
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
from memwam.model.blocks import ConditionBlock
from memwam.model.memory.action_prior_injection import (
    build_action_prior_reader,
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


class PDMPolicyHead(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.1,
        action_horizon: int = 8,
        action_dim: int = 3,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.action_flat = int(action_horizon) * int(action_dim)
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    d_model,
                    heads,
                    ffn_dim=2 * d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(blocks), 1))
            ]
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.action_flat),
        )

    def forward(
        self,
        memory_tokens: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> torch.Tensor:
        query = self.query.expand(memory_tokens.shape[0], -1, -1)
        for block in self.blocks:
            query = block(
                query,
                memory_tokens=memory_tokens,
                memory_mask=memory_mask,
            )
        return self.decoder(query.squeeze(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/pdm_policy.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["pdm_policy"])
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

    cache_dir = resolve(data_cfg["packed_cache"])
    records_all = list(load_meta(cache_dir)["records"])
    record_by_token = {
        str(r["token"]): r for r in records_all
    }

    def precompute(label_path: str):
        data = np.load(resolve(label_path), allow_pickle=True)
        tokens = [str(t) for t in data["tokens"].tolist()]
        actions = np.asarray(data["actions"], dtype=np.float32)
        pdms = np.asarray(data["labels"][:, :, 0], dtype=np.float32)
        best_index = pdms.argmax(axis=1)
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
        memory_tokens = torch.cat(tokens_out, dim=0)
        memory_mask = torch.cat(masks_out, dim=0)
        log(
            f"precomputed {label_path} tokens={len(tokens)} "
            f"memory={tuple(memory_tokens.shape)} "
            f"oracle_pdms={float(pdms.max(axis=1).mean()):.4f}",
            log_file,
        )
        return {
            "tokens": tokens,
            "memory_tokens": memory_tokens,
            "memory_mask": memory_mask,
            "targets": torch.from_numpy(targets),
            "actions": actions,
            "pdms": pdms,
            "logs": [str(r["log"]) for r in records],
        }

    train_data = precompute(cfg["train_labels"])
    val_data = precompute(cfg["val_labels"])
    dims = config["model"]
    policy = PDMPolicyHead(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        blocks=int(cfg.get("policy_blocks", 2)),
    ).to(device)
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
    train_targets = train_data["targets"].to(device)
    val_memory = val_data["memory_tokens"].to(device)
    val_mask = val_data["memory_mask"].to(device)
    val_targets = val_data["targets"].to(device)
    best_metric = float("inf")
    best_state = None
    history = []
    for epoch in range(epochs):
        policy.train()
        permutation = torch.randperm(train_memory.shape[0], device=device)
        batches = 0
        running = 0.0
        for start in range(
            0, train_memory.shape[0], int(cfg.get("batch_size", 64))
        ):
            index = permutation[start : start + int(cfg.get("batch_size", 64))]
            optimizer.zero_grad(set_to_none=True)
            prediction = policy(
                train_memory[index], train_mask[index]
            ).reshape(-1, 8, 3)
            loss = F.l1_loss(prediction, train_targets[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), float(cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        scheduler.step()
        policy.eval()
        with torch.no_grad():
            val_prediction = policy(
                val_memory, val_mask
            ).reshape(-1, 8, 3)
            val_l1 = float(F.l1_loss(val_prediction, val_targets))
            val_ade = float(
                torch.linalg.norm(
                    val_prediction[..., :2] - val_targets[..., :2],
                    dim=-1,
                ).mean()
            )
        record = {
            "epoch": epoch,
            "train_l1": running / max(batches, 1),
            "val_l1": val_l1,
            "val_oracle_ade": val_ade,
        }
        history.append(record)
        if epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1:
            log(
                f"pdm-policy epoch={epoch} train_l1={record['train_l1']:.5f} "
                f"val_l1={val_l1:.5f} val_oracle_ade={val_ade:.5f}",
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
    # Score val policy predictions against official PDM on cached val tokens.
    val_pdm = None
    if cfg.get("score_val_pdm", True):
        from memwam.eval.pdm_pool import PdmPool

        policy.eval()
        with torch.no_grad():
            prediction = policy(
                val_memory, val_mask
            ).reshape(-1, 8, 3)
        poses_list = [
            denormalize_action_poses(prediction[i].cpu().numpy()).astype(
                np.float32
            )
            for i in range(prediction.shape[0])
        ]
        items = [
            (val_data["logs"][i], val_data["tokens"][i], [poses_list[i]])
            for i in range(len(poses_list))
        ]
        started = time.time()
        with PdmPool(
            str(cfg.get("pdm_split", "trainval")),
            workers=int(cfg.get("pdm_workers", 24)),
        ) as pool:
            scored = pool.score_many(items)
        policy_pdms = np.asarray(
            [row[0]["pdms"] for row in scored], dtype=np.float32
        )
        base_pdms = val_data["pdms"][:, 0]
        oracle_pdms = val_data["pdms"].max(axis=1)
        val_pdm = {
            "policy_pdms": float(policy_pdms.mean()),
            "base_pdms": float(base_pdms.mean()),
            "oracle_pdms": float(oracle_pdms.mean()),
            "delta_vs_base": float(
                policy_pdms.mean() - base_pdms.mean()
            ),
            "elapsed": time.time() - started,
        }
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
