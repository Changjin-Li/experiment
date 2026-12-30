"""Train a scene-conditioned PDM critic on cached official PDM labels."""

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


class PDMCriticDataset(torch.utils.data.Dataset):
    """Candidate trajectories with official PDM component labels."""

    def __init__(
        self,
        *,
        sample_indices: np.ndarray,
        record_indices: np.ndarray,
        trajectories: np.ndarray,
        labels: np.ndarray,
        record_tokens: list[str],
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
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        self.record_indices = np.asarray(record_indices, dtype=np.int64)
        self.trajectories = trajectories
        self.labels = labels
        self.record_tokens = record_tokens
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
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> dict:
        sample_row = int(self.sample_indices[int(index)])
        record_row = int(self.record_indices[sample_row])
        route_row = int(self.route_rows[record_row])
        agent_row = int(self.agent_rows[record_row])
        visual_row = int(self.visual_rows[record_row])
        packed_row = int(self.packed_rows[record_row])
        return {
            "token": str(self.record_tokens[record_row]),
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
            "trajectory": torch.from_numpy(
                self.trajectories[sample_row].astype(np.float32)
            ),
            "labels": torch.from_numpy(
                self.labels[sample_row].astype(np.float32)
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/pdm_critic.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--limit_train_batches", type=int, default=-1)
    parser.add_argument("--limit_val_batches", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["pdm_critic"])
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
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    train_tokens = {str(r["token"]) for r in train_records}
    val_tokens = {str(r["token"]) for r in val_records}

    proposals = np.load(
        resolve(data_cfg["route_proposals"]), allow_pickle=True
    )
    proposal_tokens = [str(t) for t in proposals["tokens"].tolist()]
    proposal_index = {
        token: row for row, token in enumerate(proposal_tokens)
    }
    waypoints = proposals["waypoints"]
    yaw = proposals["yaw"]
    valid = np.asarray(proposals["valid"], dtype=bool)
    labels_payload = np.load(
        resolve(data_cfg["pdm_labels"]), allow_pickle=True
    )
    label_tokens = [str(t) for t in labels_payload["tokens"].tolist()]
    label_index = {
        token: row for row, token in enumerate(label_tokens)
    }
    slot_labels = [
        int(value) for value in labels_payload["slot_labels"].tolist()
    ]
    keys = ["pdms", "nc", "dac", "ep", "ttc", "comfort"]
    label_arrays = {
        key: np.asarray(labels_payload[key], dtype=np.float32)
        for key in keys
    }
    positive_columns = [
        (column, slot)
        for column, slot in enumerate(slot_labels)
        if slot >= 0
    ]
    sample_records = []
    sample_slots = []
    sample_columns = []
    for record_row, token in enumerate(record_tokens):
        proposal_row = proposal_index.get(token)
        label_row = label_index.get(token)
        if proposal_row is None or label_row is None:
            continue
        for column, slot in positive_columns:
            row_valid = bool(valid[proposal_row, slot])
            row_labels = [
                label_arrays[key][label_row, column] for key in keys
            ]
            if not row_valid or not all(
                np.isfinite(value) for value in row_labels
            ):
                continue
            sample_records.append(record_row)
            sample_slots.append(slot)
            sample_columns.append(column)
    sample_records = np.asarray(sample_records, dtype=np.int64)
    sample_slots = np.asarray(sample_slots, dtype=np.int64)
    sample_columns = np.asarray(sample_columns, dtype=np.int64)
    record_proposal_rows = np.asarray(
        [
            proposal_index.get(token, -1)
            for token in record_tokens
        ],
        dtype=np.int64,
    )
    trajectories = np.zeros(
        (len(sample_records), 8, 3), dtype=np.float32
    )
    labels = np.zeros((len(sample_records), len(keys)), dtype=np.float32)
    for index in range(len(sample_records)):
        record_row = int(sample_records[index])
        proposal_row = int(record_proposal_rows[record_row])
        slot = int(sample_slots[index])
        trajectory = np.concatenate(
            [
                np.asarray(
                    waypoints[proposal_row, slot], dtype=np.float32
                ),
                np.asarray(yaw[proposal_row, slot], dtype=np.float32)[
                    ..., None
                ],
            ],
            axis=-1,
        )
        trajectories[index] = normalize_action_poses(trajectory)
        for key_index, key in enumerate(keys):
            labels[index, key_index] = label_arrays[key][
                int(label_index[record_tokens[record_row]]),
                int(sample_columns[index]),
            ]
    train_mask = np.asarray(
        [record_tokens[row] in train_tokens for row in sample_records],
        dtype=bool,
    )
    val_mask = np.asarray(
        [record_tokens[row] in val_tokens for row in sample_records],
        dtype=bool,
    )
    train_sample_indices = np.nonzero(train_mask)[0]
    val_sample_indices = np.nonzero(val_mask)[0]
    log(
        f"pdm critic pairs total={len(sample_records)} "
        f"train={len(train_sample_indices)} val={len(val_sample_indices)}",
        log_file,
    )

    route = np.load(
        resolve(data_cfg["route_bev"]), allow_pickle=True
    )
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
        "record_indices": sample_records,
        "trajectories": trajectories,
        "labels": labels,
        "record_tokens": record_tokens,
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
    train_dataset = PDMCriticDataset(
        sample_indices=train_sample_indices, **shared
    )
    val_dataset = PDMCriticDataset(
        sample_indices=val_sample_indices, **shared
    )
    batch_size = max(int(cfg.get("batch_size", 256)), 1)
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
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 5e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = (
        args.epochs if args.epochs >= 0 else int(cfg.get("epochs", 8))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    grad_clip = float(cfg.get("grad_clip", 1.0))
    log_every = max(int(cfg.get("log_every_batches", 50)), 1)
    limit_train = (
        args.limit_train_batches
        if args.limit_train_batches >= 0
        else int(cfg.get("limit_train_batches", 0))
    )
    limit_val = (
        args.limit_val_batches
        if args.limit_val_batches >= 0
        else int(cfg.get("limit_val_batches", 0))
    )

    def evaluate() -> dict:
        model.eval()
        predictions = []
        targets = []
        tokens = []
        with torch.no_grad():
            for batch_index, batch in enumerate(val_loader):
                if limit_val > 0 and batch_index >= limit_val:
                    break
                moved = {
                    key: value.to(device)
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
                out = model(
                    route_bev=moved["route_bev"],
                    agent_features=moved["agent_features"],
                    agent_mask=moved["agent_mask"],
                    proprio=moved["proprio"],
                    context=moved["context"],
                    visual_features=moved["visual_features"],
                    trajectory=moved["trajectory"],
                )
                predictions.append(
                    torch.cat(
                        [out["pdms"][:, None], out["probabilities"]],
                        dim=-1,
                    )
                    .cpu()
                    .numpy()
                )
                targets.append(
                    torch.cat(
                        [
                            moved["labels"][:, :1],
                            moved["labels"][:, :1]
                            * 0.0
                            + moved["labels"][:, 1:],
                        ],
                        dim=-1,
                    )
                    .cpu()
                    .numpy()
                )
                tokens.extend([str(value) for value in batch["token"]])
        pred = np.concatenate(predictions, axis=0)
        target = np.concatenate(targets, axis=0)
        mae = np.abs(pred - target).mean(axis=0)
        corr = float(
            np.corrcoef(pred[:, 0], target[:, 0])[0, 1]
        )
        token_groups: dict[str, list[int]] = {}
        for row, token in enumerate(tokens):
            token_groups.setdefault(token, []).append(row)
        selected = []
        means = []
        oracles = []
        for rows in token_groups.values():
            if len(rows) < 2:
                continue
            rows_array = np.asarray(rows, dtype=np.int64)
            true_values = target[rows_array, 0]
            predicted_values = pred[rows_array, 0]
            selected.append(
                float(true_values[int(np.argmax(predicted_values))])
            )
            means.append(float(true_values.mean()))
            oracles.append(float(true_values.max()))
        selection = {
            "tokens": len(selected),
            "selected_pdms": float(np.mean(selected))
            if selected
            else 0.0,
            "mean_pdms": float(np.mean(means)) if means else 0.0,
            "oracle_pdms": float(np.mean(oracles)) if oracles else 0.0,
            "selection_gain": float(
                np.mean(selected) - np.mean(means)
            )
            if selected
            else 0.0,
        }
        return {
            "pdms_mae": float(mae[0]),
            "component_mae": {
                key: float(mae[index + 1])
                for index, key in enumerate(keys[1:])
            },
            "pdms_corr": corr,
            "selection": selection,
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
            if limit_train > 0 and batch_index >= limit_train:
                break
            moved = {
                key: value.to(device)
                for key, value in batch.items()
                if torch.is_tensor(value)
            }
            optimizer.zero_grad(set_to_none=True)
            out = model(
                route_bev=moved["route_bev"],
                agent_features=moved["agent_features"],
                agent_mask=moved["agent_mask"],
                proprio=moved["proprio"],
                context=moved["context"],
                visual_features=moved["visual_features"],
                trajectory=moved["trajectory"],
            )
            labels = moved["labels"].float()
            component_loss = F.binary_cross_entropy_with_logits(
                out["logits"], labels[:, 1:]
            )
            pdms_loss = F.binary_cross_entropy(
                out["pdms"].clamp(1e-4, 1.0 - 1e-4), labels[:, 0]
            )
            loss = component_loss + pdms_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if batches % log_every == 0:
                log(
                    f"pdm-critic epoch={epoch} batch={batches}/{len(train_loader)} "
                    f"loss={running / batches:.5f} "
                    f"elapsed={time.time() - started:.1f}s",
                    log_file,
                )
        scheduler.step()
        metrics = evaluate()
        record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "validation": metrics,
        }
        history.append(record)
        log(
            f"pdm-critic epoch={epoch} "
            f"train={record['train_loss']:.5f} "
            f"val_pdms_mae={metrics['pdms_mae']:.5f} "
            f"corr={metrics['pdms_corr']:.4f} "
            f"sel={metrics['selection']['selected_pdms']:.5f} "
            f"mean={metrics['selection']['mean_pdms']:.5f} "
            f"oracle={metrics['selection']['oracle_pdms']:.5f} "
            f"seconds={time.time() - started:.1f}",
            log_file,
        )
        if metrics["pdms_mae"] < best_metric:
            best_metric = metrics["pdms_mae"]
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
        "train_pairs": int(len(train_sample_indices)),
        "val_pairs": int(len(val_sample_indices)),
        "best_val_pdms_mae": best_metric,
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
        f"best_val_pdms_mae={best_metric:.5f}",
        log_file,
    )


if __name__ == "__main__":
    main()
