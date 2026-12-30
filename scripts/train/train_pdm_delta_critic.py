"""Train pairwise PDM-delta critic on labeled memory candidates."""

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

from memwam.data.packed import load_meta
from memwam.model.memory.pdm_delta_critic import PDMDeltaCritic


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


class DeltaCriticDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        *,
        tokens: list[str],
        actions: np.ndarray,
        pdms: np.ndarray,
        token_to_record: dict[str, int],
        route_bev: np.ndarray,
        route_rows: np.ndarray,
        agent_features: np.ndarray,
        agent_mask: np.ndarray,
        agent_rows: np.ndarray,
        visual_features: np.ndarray,
        visual_rows: np.ndarray,
        proprio: np.ndarray,
        context: np.ndarray,
        packed_rows: np.ndarray,
    ) -> None:
        self.tokens = tokens
        self.actions = actions
        self.pdms = pdms
        self.record_rows = np.asarray(
            [token_to_record[token] for token in tokens], dtype=np.int64
        )
        self.route_bev = route_bev
        self.route_rows = route_rows
        self.agent_features = agent_features
        self.agent_mask = agent_mask
        self.agent_rows = agent_rows
        self.visual_features = visual_features
        self.visual_rows = visual_rows
        self.proprio = proprio
        self.context = context
        self.packed_rows = packed_rows

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, index: int) -> dict:
        row = int(index)
        record_row = int(self.record_rows[row])
        route_row = int(self.route_rows[record_row])
        agent_row = int(self.agent_rows[record_row])
        visual_row = int(self.visual_rows[record_row])
        packed_row = int(self.packed_rows[record_row])
        return {
            "token": str(self.tokens[row]),
            "route_bev": torch.from_numpy(
                np.asarray(self.route_bev[route_row], dtype=np.float32)
            ),
            "agent_features": torch.from_numpy(
                np.asarray(self.agent_features[agent_row], dtype=np.float32)
            ),
            "agent_mask": torch.from_numpy(
                np.asarray(self.agent_mask[agent_row], dtype=np.bool_)
            ),
            "proprio": torch.from_numpy(
                np.array(self.proprio[packed_row], dtype=np.float32, copy=True)
            ),
            "context": torch.from_numpy(
                np.array(self.context[packed_row], dtype=np.float32, copy=True)
            ),
            "visual_features": torch.from_numpy(
                np.asarray(
                    self.visual_features[visual_row], dtype=np.float32
                )
            ),
            "actions": torch.from_numpy(
                self.actions[row].astype(np.float32)
            ),
            "pdms": torch.from_numpy(
                self.pdms[row].astype(np.float32)
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/pdm_delta_critic.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["pdm_delta_critic"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(output_cfg["log_file"])
    if os.path.isfile(log_file):
        os.remove(log_file)
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    cache_dir = resolve(data_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    record_tokens = [str(r["token"]) for r in records]
    token_to_record = {
        token: row for row, token in enumerate(record_tokens)
    }
    route = np.load(resolve(data_cfg["route_bev"]), allow_pickle=True)
    route_tokens = [str(t) for t in route["tokens"].tolist()]
    route_index = {token: row for row, token in enumerate(route_tokens)}
    route_rows = np.asarray(
        [route_index[token] for token in record_tokens], dtype=np.int64
    )
    route_bev = np.asarray(route["route_bev"])
    agent = np.load(
        resolve(data_cfg["agent_tokens"]), allow_pickle=True
    )
    agent_tokens = [str(t) for t in agent["tokens"].tolist()]
    agent_index = {token: row for row, token in enumerate(agent_tokens)}
    agent_rows = np.asarray(
        [agent_index[token] for token in record_tokens], dtype=np.int64
    )
    agent_features = np.asarray(agent["agent_features"])
    agent_mask = np.asarray(agent["agent_mask"])
    visual = np.load(
        resolve(data_cfg["visual_features"]), allow_pickle=True
    )
    visual_tokens = [str(t) for t in visual["tokens"].tolist()]
    visual_index = {token: row for row, token in enumerate(visual_tokens)}
    visual_rows = np.asarray(
        [visual_index[token] for token in record_tokens], dtype=np.int64
    )
    visual_key = (
        "features" if "features" in visual.files else visual.files[-1]
    )
    visual_features = np.asarray(visual[visual_key])
    proprio = np.load(
        os.path.join(cache_dir, "proprio.npy"), mmap_mode="r"
    )
    context = np.load(
        os.path.join(cache_dir, "context.npy"), mmap_mode="r"
    )
    packed_rows = np.asarray(
        [int(r["packed_index"]) for r in records], dtype=np.int64
    )
    shared = {
        "token_to_record": token_to_record,
        "route_bev": route_bev,
        "route_rows": route_rows,
        "agent_features": agent_features,
        "agent_mask": agent_mask,
        "agent_rows": agent_rows,
        "visual_features": visual_features,
        "visual_rows": visual_rows,
        "proprio": proprio,
        "context": context,
        "packed_rows": packed_rows,
    }

    def load_split(path: str) -> DeltaCriticDataset:
        payload = np.load(resolve(path), allow_pickle=True)
        return DeltaCriticDataset(
            tokens=[str(t) for t in payload["tokens"].tolist()],
            actions=np.asarray(payload["actions"], dtype=np.float32),
            pdms=np.asarray(
                payload["labels"][:, :, 0], dtype=np.float32
            ),
            **shared,
        )

    train_dataset = load_split(cfg["train_labels"])
    val_dataset = load_split(cfg["val_labels"])
    batch_size = max(int(cfg.get("batch_size", 32)), 1)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 2)),
        pin_memory=device.type == "cuda",
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    dims = {
        key: int(config["model"][key])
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
    }
    model = PDMDeltaCritic(
        d_model=int(cfg.get("d_model", 192)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.15)),
        num_blocks=int(cfg.get("num_blocks", 3)),
        **dims,
    ).to(device)
    init_checkpoint = resolve(cfg.get("init_scene_checkpoint", ""))
    if init_checkpoint:
        payload = torch.load(
            init_checkpoint, map_location="cpu", weights_only=False
        )
        scene_state = {
            key[len("scene_encoder.") :]: value
            for key, value in payload["state_dict"].items()
            if key.startswith("scene_encoder.")
        }
        report = model.scene_encoder.load_state_dict(
            scene_state, strict=False
        )
        log(
            f"scene_init={init_checkpoint} "
            f"missing={len(report.missing_keys)} "
            f"unexpected={len(report.unexpected_keys)}",
            log_file,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 1e-4)),
        weight_decay=float(cfg.get("weight_decay", 0.002)),
    )
    epochs = (
        args.epochs if args.epochs >= 0 else int(cfg.get("epochs", 25))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    grad_clip = float(cfg.get("grad_clip", 1.0))
    log_every = max(int(cfg.get("log_every_batches", 10)), 1)
    log(
        f"delta-critic train_tokens={len(train_dataset)} "
        f"val_tokens={len(val_dataset)} params="
        f"{sum(p.numel() for p in model.parameters())}",
        log_file,
    )

    def evaluate() -> dict:
        model.eval()
        selected_pdms = []
        base_pdms = []
        oracle_pdms = []
        chosen_fractions = np.zeros(4)
        sign_accuracy = []
        with torch.no_grad():
            for batch in val_loader:
                moved = {
                    key: value.to(device)
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
                scene = model.encode_scene(
                    route_bev=moved["route_bev"],
                    agent_features=moved["agent_features"],
                    agent_mask=moved["agent_mask"],
                    proprio=moved["proprio"],
                    context=moved["context"],
                    visual_features=moved["visual_features"],
                )
                actions = moved["actions"]
                base = actions[:, 0]
                candidates = actions[:, 1:]
                out = model.score_deltas(base, candidates, scene)
                predicted_delta = out["delta"]
                true_pdms = moved["pdms"].float()
                scores = torch.cat(
                    [
                        torch.zeros(
                            predicted_delta.shape[0],
                            1,
                            device=device,
                        ),
                        predicted_delta,
                    ],
                    dim=1,
                )
                chosen = scores.argmax(dim=1)
                index = torch.arange(chosen.shape[0], device=device)
                selected_pdms.append(
                    true_pdms[index, chosen].cpu().numpy()
                )
                base_pdms.append(true_pdms[:, 0].cpu().numpy())
                oracle_pdms.append(
                    true_pdms.max(dim=1).values.cpu().numpy()
                )
                chosen_fractions[0] += float((chosen == 0).sum())
                chosen_fractions[1] += float((chosen == 1).sum())
                chosen_fractions[2] += float((chosen == 2).sum())
                chosen_fractions[3] += float((chosen >= 3).sum())
                true_delta = true_pdms[:, 1:] - true_pdms[:, :1]
                informative = true_delta.abs() > 0.05
                if informative.any():
                    sign_accuracy.append(
                        float(
                            (
                                (predicted_delta > 0)
                                == (true_delta > 0)
                            )[informative]
                            .float()
                            .mean()
                        )
                    )
        total = chosen_fractions.sum()
        selected = np.concatenate(selected_pdms)
        base = np.concatenate(base_pdms)
        oracle = np.concatenate(oracle_pdms)
        return {
            "selected_pdms": float(selected.mean()),
            "base_pdms": float(base.mean()),
            "oracle_pdms": float(oracle.mean()),
            "selected_minus_base": float(
                selected.mean() - base.mean()
            ),
            "chosen_base": float(chosen_fractions[0] / total),
            "chosen_refined": float(chosen_fractions[1] / total),
            "chosen_prior": float(chosen_fractions[2] / total),
            "chosen_memory": float(chosen_fractions[3] / total),
            "delta_sign_accuracy": float(np.mean(sign_accuracy))
            if sign_accuracy
            else 0.5,
        }

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        running = {}
        batches = 0
        started = time.time()
        for batch in train_loader:
            moved = {
                key: value.to(device)
                for key, value in batch.items()
                if torch.is_tensor(value)
            }
            optimizer.zero_grad(set_to_none=True)
            scene = model.encode_scene(
                route_bev=moved["route_bev"],
                agent_features=moved["agent_features"],
                agent_mask=moved["agent_mask"],
                proprio=moved["proprio"],
                context=moved["context"],
                visual_features=moved["visual_features"],
            )
            actions = moved["actions"]
            base = actions[:, 0]
            candidates = actions[:, 1:]
            true_pdms = moved["pdms"].float()
            true_delta = true_pdms[:, 1:] - true_pdms[:, :1]
            out = model.score_deltas(base, candidates, scene)
            delta_loss = F.smooth_l1_loss(
                out["delta"], true_delta, beta=0.05
            )
            scores = torch.cat(
                [
                    torch.zeros(
                        out["delta"].shape[0], 1, device=device
                    ),
                    out["delta"],
                ],
                dim=1,
            )
            target_temperature = float(
                cfg.get("rank_temperature", 0.05)
            )
            soft_target = torch.softmax(
                (true_pdms - true_pdms.max(dim=1, keepdim=True).values)
                / max(target_temperature, 1e-4),
                dim=1,
            )
            ranking_loss = -(
                soft_target
                * F.log_softmax(scores, dim=1)
            ).sum(dim=1).mean()
            sign_target = (true_delta > 0).float()
            sign_loss = F.binary_cross_entropy_with_logits(
                out["delta"] / 0.05, sign_target
            )
            loss = (
                delta_loss
                + float(cfg.get("ranking_weight", 0.2))
                * ranking_loss
                + float(cfg.get("sign_weight", 0.2)) * sign_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )
            optimizer.step()
            for key, value in (
                ("loss", float(loss.detach())),
                ("delta", float(delta_loss.detach())),
                ("ranking", float(ranking_loss.detach())),
                ("sign", float(sign_loss.detach())),
            ):
                running[key] = running.get(key, 0.0) + value
            batches += 1
            if batches % log_every == 0:
                log(
                    f"delta-critic epoch={epoch} "
                    f"batch={batches}/{len(train_loader)} "
                    f"loss={running['loss'] / batches:.5f} "
                    f"delta={running['delta'] / batches:.5f} "
                    f"rank={running['ranking'] / batches:.4f} "
                    f"sign={running['sign'] / batches:.4f} "
                    f"elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        metrics = evaluate()
        record = {
            "epoch": epoch,
            "train": {
                key: value / max(batches, 1)
                for key, value in running.items()
            },
            "validation": metrics,
        }
        history.append(record)
        log(
            f"delta-critic epoch={epoch} "
            f"train_loss={record['train']['loss']:.5f} "
            f"sel={metrics['selected_pdms']:.4f} "
            f"base={metrics['base_pdms']:.4f} "
            f"oracle={metrics['oracle_pdms']:.4f} "
            f"delta={metrics['selected_minus_base']:.4f} "
            f"sign_acc={metrics['delta_sign_accuracy']:.3f} "
            f"chosen={metrics['chosen_base']:.2f}/"
            f"{metrics['chosen_refined']:.2f}/"
            f"{metrics['chosen_prior']:.2f}/"
            f"{metrics['chosen_memory']:.2f} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        primary = -metrics["selected_pdms"]
        if primary < best_metric:
            best_metric = primary
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(
        {
            "state_dict": best_state
            if best_state is not None
            else model.state_dict(),
            "config": cfg,
            "model_config": dims,
        },
        checkpoint_file,
    )
    summary = {
        "checkpoint_file": checkpoint_file,
        "train_tokens": len(train_dataset),
        "val_tokens": len(val_dataset),
        "best_val_selected_pdms": -best_metric,
        "history": history,
        "final_validation": history[-1]["validation"]
        if history
        else {},
    }
    summary_file = resolve(output_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(
        f"saved checkpoint={checkpoint_file} "
        f"best_val_selected_pdms={-best_metric:.5f}",
        log_file,
    )


if __name__ == "__main__":
    main()
