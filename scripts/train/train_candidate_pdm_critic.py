"""Train a PDM critic on official labels of retrieved memory candidates."""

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

from memwam.data.action_utils import normalize_action_poses
from memwam.data.packed import load_meta, split_records_by_log
from memwam.model.memory.pdm_critic import PDMUtilityCritic

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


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


class CandidateCriticDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        *,
        tokens: list[str],
        actions: np.ndarray,
        labels: np.ndarray,
        valid: np.ndarray | None,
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
        self.labels = labels
        if valid is None:
            self.valid = np.isfinite(labels).all(axis=-1)
        else:
            self.valid = np.asarray(valid, dtype=bool)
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
            "labels": torch.from_numpy(
                self.labels[row].astype(np.float32)
            ),
            "valid": torch.from_numpy(self.valid[row].astype(np.bool_)),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/candidate_pdm_critic.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["candidate_pdm_critic"])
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

    def load_split(path: str) -> CandidateCriticDataset:
        payload = np.load(resolve(path), allow_pickle=True)
        tokens = [str(t) for t in payload["tokens"].tolist()]
        valid = (
            np.asarray(payload["valid"], dtype=bool)
            if "valid" in payload.files
            else None
        )
        return CandidateCriticDataset(
            tokens=tokens,
            actions=np.asarray(payload["actions"], dtype=np.float32),
            labels=np.asarray(payload["labels"], dtype=np.float32),
            valid=valid,
            **shared,
        )

    def load_raw(path: str):
        payload = np.load(resolve(path), allow_pickle=True)
        tokens = [str(t) for t in payload["tokens"].tolist()]
        actions = np.asarray(payload["actions"], dtype=np.float32)
        labels = np.asarray(payload["labels"], dtype=np.float32)
        valid = (
            np.asarray(payload["valid"], dtype=bool)
            if "valid" in payload.files
            else np.isfinite(labels).all(axis=-1)
        )
        return tokens, actions, labels, valid

    train_tokens, train_actions, train_labels, train_valid = load_raw(
        cfg["train_labels"]
    )
    proposal_paths = (
        data_cfg.get("route_proposals", ""),
        data_cfg.get("pdm_labels", ""),
    )
    if all(proposal_paths) and cfg.get("use_proposals", True):
        proposals = np.load(
            resolve(proposal_paths[0]), allow_pickle=True
        )
        proposal_tokens = [
            str(t) for t in proposals["tokens"].tolist()
        ]
        proposal_index = {
            token: row for row, token in enumerate(proposal_tokens)
        }
        proposal_waypoints = proposals["waypoints"]
        proposal_yaw = proposals["yaw"]
        proposal_valid = np.asarray(proposals["valid"], dtype=bool)
        proposal_labels = np.load(
            resolve(proposal_paths[1]), allow_pickle=True
        )
        label_tokens = [
            str(t) for t in proposal_labels["tokens"].tolist()
        ]
        label_index = {
            token: row for row, token in enumerate(label_tokens)
        }
        slot_labels = [
            int(v) for v in proposal_labels["slot_labels"].tolist()
        ]
        positive_columns = [
            (column, slot)
            for column, slot in enumerate(slot_labels)
            if slot >= 0
        ]
        label_arrays = {
            key: np.asarray(proposal_labels[key], dtype=np.float32)
            for key in KEYS
        }
        train_records, _ = split_records_by_log(
            records,
            float(data_cfg.get("val_log_fraction", 0.05)),
            int(data_cfg.get("seed", 0)),
        )
        count = train_actions.shape[1]
        extra_tokens = []
        extra_actions = []
        extra_labels = []
        extra_valid = []
        for record in train_records:
            token = str(record["token"])
            proposal_row = proposal_index.get(token)
            label_row = label_index.get(token)
            if proposal_row is None or label_row is None:
                continue
            rows = []
            for column, slot in positive_columns:
                if not proposal_valid[proposal_row, slot]:
                    continue
                label_values = [
                    label_arrays[key][label_row, column]
                    for key in KEYS
                ]
                if not all(
                    np.isfinite(value) for value in label_values
                ):
                    continue
                rows.append((column, slot, label_values))
            if not rows:
                continue
            rows = rows[:count]
            actions = np.zeros(
                (count, train_actions.shape[2], train_actions.shape[3]),
                dtype=np.float32,
            )
            labels = np.zeros((count, len(KEYS)), dtype=np.float32)
            valid = np.zeros((count,), dtype=bool)
            for index, (column, slot, label_values) in enumerate(rows):
                trajectory = np.concatenate(
                    [
                        np.asarray(
                            proposal_waypoints[proposal_row, slot],
                            dtype=np.float32,
                        ),
                        np.asarray(
                            proposal_yaw[proposal_row, slot],
                            dtype=np.float32,
                        )[..., None],
                    ],
                    axis=-1,
                )
                actions[index] = normalize_action_poses(trajectory)
                labels[index] = np.asarray(
                    label_values, dtype=np.float32
                )
                valid[index] = True
            extra_tokens.append(token)
            extra_actions.append(actions)
            extra_labels.append(labels)
            extra_valid.append(valid)
        if extra_tokens:
            train_tokens = train_tokens + extra_tokens
            train_actions = np.concatenate(
                [train_actions, np.stack(extra_actions, axis=0)], axis=0
            )
            train_labels = np.concatenate(
                [train_labels, np.stack(extra_labels, axis=0)], axis=0
            )
            train_valid = np.concatenate(
                [train_valid, np.stack(extra_valid, axis=0)], axis=0
            )
            log(
                f"added proposal groups={len(extra_tokens)}", log_file
            )
    train_dataset = CandidateCriticDataset(
        tokens=train_tokens,
        actions=train_actions,
        labels=train_labels,
        valid=train_valid,
        **shared,
    )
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
    model = PDMUtilityCritic(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        num_blocks=int(cfg.get("num_blocks", 2)),
        **dims,
    ).to(device)
    init_checkpoint = resolve(cfg.get("init_checkpoint", ""))
    if init_checkpoint:
        init_payload = torch.load(
            init_checkpoint, map_location="cpu", weights_only=False
        )
        report = model.load_state_dict(
            init_payload["state_dict"], strict=False
        )
        log(
            f"init={init_checkpoint} missing={len(report.missing_keys)} "
            f"unexpected={len(report.unexpected_keys)}",
            log_file,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = (
        args.epochs if args.epochs >= 0 else int(cfg.get("epochs", 30))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    ranking_weight = float(cfg.get("ranking_weight", 0.5))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    log_every = max(int(cfg.get("log_every_batches", 10)), 1)
    log(
        f"candidate-critic train_tokens={len(train_dataset)} "
        f"val_tokens={len(val_dataset)} candidates="
        f"{train_dataset.actions.shape[1]} "
        f"params={sum(p.numel() for p in model.parameters())}",
        log_file,
    )

    def evaluate() -> dict:
        model.eval()
        all_predictions = []
        all_labels = []
        selection = {
            "selected_pdms": [],
            "base_pdms": [],
            "oracle_pdms": [],
            "mean_pdms": [],
            "selected_indices": [],
            "selected_components": [],
            "base_components": [],
        }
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
                out = model.score_trajectories(
                    moved["actions"], scene
                )
                predicted_pdms = out["pdms"]
                raw_labels = moved["labels"]
                valid = moved["valid"].bool() & torch.isfinite(
                    raw_labels
                ).all(dim=-1)
                labels = torch.nan_to_num(raw_labels, nan=0.0)
                true_pdms = labels[:, :, 0]
                masked_pred = predicted_pdms.masked_fill(
                    ~valid, -1.0
                )
                chosen = masked_pred.argmax(dim=1)
                index = torch.arange(chosen.shape[0], device=device)
                has_valid = valid.any(dim=1)
                selection["selected_pdms"].append(
                    true_pdms[index, chosen][has_valid].cpu().numpy()
                )
                selection["base_pdms"].append(
                    true_pdms[:, 0][valid[:, 0]].cpu().numpy()
                )
                selection["oracle_pdms"].append(
                    true_pdms.masked_fill(~valid, -1.0)
                    .max(dim=1)
                    .values[has_valid]
                    .cpu()
                    .numpy()
                )
                selection["mean_pdms"].append(
                    (
                        (true_pdms * valid.float()).sum(dim=1)
                        / valid.float().sum(dim=1).clamp_min(1.0)
                    )[has_valid]
                    .cpu()
                    .numpy()
                )
                selection["selected_indices"].append(
                    chosen[has_valid].cpu().numpy()
                )
                selection["selected_components"].append(
                    labels[index, chosen, 1:][has_valid].cpu().numpy()
                )
                selection["base_components"].append(
                    labels[:, 0, 1:][valid[:, 0]].cpu().numpy()
                )
                all_predictions.append(
                    torch.cat(
                        [predicted_pdms[:, :, None], out["probabilities"]],
                        dim=-1,
                    )[valid]
                    .cpu()
                    .numpy()
                )
                all_labels.append(labels[valid].cpu().numpy())
        predicted = np.concatenate(all_predictions, axis=0)
        truth = np.concatenate(all_labels, axis=0)
        mae = np.abs(predicted - truth).mean(axis=0)
        corr = float(
            np.corrcoef(predicted[:, 0], truth[:, 0])[0, 1]
        )
        selected_pdms = np.concatenate(selection["selected_pdms"])
        base_pdms = np.concatenate(selection["base_pdms"])
        oracle_pdms = np.concatenate(selection["oracle_pdms"])
        mean_pdms = np.concatenate(selection["mean_pdms"])
        indices = np.concatenate(selection["selected_indices"])
        components = np.concatenate(
            selection["selected_components"], axis=0
        )
        base_components = np.concatenate(
            selection["base_components"], axis=0
        )
        return {
            "pdms_mae": float(mae[0]),
            "component_mae": {
                key: float(mae[index + 1])
                for index, key in enumerate(KEYS[1:])
            },
            "pdms_corr": corr,
            "selected_pdms": float(selected_pdms.mean()),
            "base_pdms": float(base_pdms.mean()),
            "oracle_pdms": float(oracle_pdms.mean()),
            "mean_pdms": float(mean_pdms.mean()),
            "selected_minus_base": float(
                selected_pdms.mean() - base_pdms.mean()
            ),
            "base_chosen_fraction": float((indices == 0).mean()),
            "refined_chosen_fraction": float((indices == 1).mean()),
            "prior_chosen_fraction": float((indices == 2).mean()),
            "memory_chosen_fraction": float((indices >= 3).mean()),
            "selected_components": {
                key: float(components[:, index].mean())
                for index, key in enumerate(KEYS[1:])
            },
            "base_components": {
                key: float(base_components[:, index].mean())
                for index, key in enumerate(KEYS[1:])
            },
        }

    history = []
    best_metric = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        running = {}
        batches = 0
        started = time.time()
        for batch_index, batch in enumerate(train_loader):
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
            out = model.score_trajectories(moved["actions"], scene)
            raw_labels = moved["labels"].float()
            valid = moved["valid"].bool() & torch.isfinite(
                raw_labels
            ).all(dim=-1)
            labels = torch.nan_to_num(raw_labels, nan=0.0)
            component_raw = F.binary_cross_entropy_with_logits(
                out["logits"], labels[:, :, 1:], reduction="none"
            )
            failure_weights = cfg.get("component_failure_weights")
            if failure_weights is not None:
                weight_tensor = torch.tensor(
                    failure_weights,
                    device=component_raw.device,
                    dtype=component_raw.dtype,
                )
                component_raw = component_raw * (
                    1.0
                    + weight_tensor[None, None, :]
                    * (1.0 - labels[:, :, 1:])
                )
            component_bce = component_raw.mean(dim=-1)
            component_loss = (
                component_bce * valid.float()
            ).sum() / valid.float().sum().clamp_min(1.0)
            pdms_bce = F.binary_cross_entropy(
                out["pdms"].clamp(1e-4, 1.0 - 1e-4),
                labels[:, :, 0],
                reduction="none",
            )
            pdms_loss = (
                pdms_bce * valid.float()
            ).sum() / valid.float().sum().clamp_min(1.0)
            temperature = float(cfg.get("rank_temperature", 0.05))
            target_logits = labels[:, :, 0] / max(temperature, 1e-4)
            target_logits = target_logits.masked_fill(~valid, -1e9)
            soft_target = torch.softmax(target_logits, dim=1)
            log_probs = F.log_softmax(out["pdms_logit"], dim=1)
            ranking_loss = (
                -(soft_target * log_probs).sum(dim=1)
            )[valid.any(dim=1)].mean()
            loss = (
                component_loss
                + pdms_loss
                + ranking_weight * ranking_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )
            optimizer.step()
            for key, value in (
                ("loss", float(loss.detach())),
                ("component", float(component_loss.detach())),
                ("pdms", float(pdms_loss.detach())),
                ("ranking", float(ranking_loss.detach())),
            ):
                running[key] = running.get(key, 0.0) + value
            batches += 1
            if batches % log_every == 0:
                log(
                    f"candidate-critic epoch={epoch} "
                    f"batch={batches}/{len(train_loader)} "
                    f"loss={running['loss'] / batches:.5f} "
                    f"rank={running['ranking'] / batches:.5f} "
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
            f"candidate-critic epoch={epoch} "
            f"train_loss={record['train']['loss']:.5f} "
            f"val_pdms_mae={metrics['pdms_mae']:.4f} "
            f"corr={metrics['pdms_corr']:.3f} "
            f"sel={metrics['selected_pdms']:.4f} "
            f"base={metrics['base_pdms']:.4f} "
            f"oracle={metrics['oracle_pdms']:.4f} "
            f"delta={metrics['selected_minus_base']:.4f} "
            f"chosen={{'base': {metrics['base_chosen_fraction']:.2f}, "
            f"'ref': {metrics['refined_chosen_fraction']:.2f}, "
            f"'prior': {metrics['prior_chosen_fraction']:.2f}, "
            f"'mem': {metrics['memory_chosen_fraction']:.2f}}} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        if True:
            pass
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
