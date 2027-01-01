"""Train the route key encoder with cross-log route-overlap positives."""

from __future__ import annotations

import argparse
import collections
import json
import math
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
from memwam.model.memory.route_familiarity import RouteKeyEncoder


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


def load_route_centerline(path: str) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    payload = np.load(path, allow_pickle=True)
    tokens = [str(token) for token in payload["tokens"].tolist()]
    index = {token: row for row, token in enumerate(tokens)}
    points = np.asarray(payload["points"], dtype=np.float32)
    speeds = np.asarray(payload["speeds"], dtype=np.float32)
    return index, points, speeds


def load_poses(path: str) -> dict[str, list[float]]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    poses = {}
    for entries in raw.values():
        for entry in entries:
            token = str(entry.get("token", ""))
            if token and token not in poses:
                poses[token] = list(entry["pose"]) + list(entry["cmd"])
    return poses


def build_pairs(
    records: list[dict],
    route_index: dict[str, int],
    points: np.ndarray,
    poses: dict[str, list[float]],
    cfg: dict,
    log_file: str,
) -> np.ndarray:
    cell = float(cfg.get("cell_size", 10.0))
    bins = int(cfg.get("heading_bins", 16))
    max_distance = float(cfg.get("max_route_shape_distance", 1.2))
    limit = int(cfg.get("pairs_per_anchor", 2))
    groups: dict[tuple, list[tuple[int, str]]] = collections.defaultdict(list)
    sampled = {}
    for record in records:
        token = str(record["token"])
        row = route_index.get(token)
        pose = poses.get(token)
        if row is None or pose is None:
            continue
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        command = "-".join(
            str(int(round(float(value)))) for value in pose[3:7]
        )
        ix = int(math.floor(x / cell))
        iy = int(math.floor(y / cell))
        hb = int(
            math.floor(
                (((float(yaw) + math.pi) % (2.0 * math.pi)))
                / (2.0 * math.pi)
                * bins
            )
        ) % bins
        groups[(ix, iy, hb, command)].append(
            (row, str(record.get("log", "")))
        )
        sampled[row] = points[row][::8].reshape(-1)
    pairs = []
    rng = np.random.default_rng(1234)
    for group in groups.values():
        if len(group) < 2:
            continue
        for anchor_position, (anchor_row, anchor_log) in enumerate(group):
            candidates = []
            for position, (other_row, other_log) in enumerate(group):
                if position == anchor_position or other_log == anchor_log:
                    continue
                distance = float(
                    np.abs(sampled[anchor_row] - sampled[other_row]).mean()
                )
                if distance <= max_distance:
                    candidates.append((distance, other_row))
            if not candidates:
                continue
            candidates.sort(key=lambda item: (item[0], item[1]))
            chosen = candidates[:limit]
            for _, other_row in chosen:
                pairs.append((anchor_row, other_row))
    pair_array = np.asarray(pairs, dtype=np.int64)
    log(
        f"pairs={len(pair_array)} anchors="
        f"{len({int(row) for row in pair_array[:, 0]})} "
        f"groups={len(groups)}",
        log_file,
    )
    return pair_array


def encode_all(
    encoder: RouteKeyEncoder,
    points: torch.Tensor,
    speeds: torch.Tensor,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    encoder.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            rows = torch.from_numpy(
                np.asarray(indices[start : start + batch_size], dtype=np.int64)
            ).to(device)
            keys = encoder(points[rows], speeds[rows])
            outputs.append(keys.cpu())
    encoder.train()
    return torch.cat(outputs, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/route_familiarity_memory.yaml"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=-1)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    cfg = dict(config["key_encoder"])
    model_dims = dict(config["model"])
    output_cfg = dict(cfg["output"])
    log_file = resolve(output_cfg["log_file"])
    if os.path.isfile(log_file):
        os.remove(log_file)
    device = torch.device(
        args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    seed = int(data_cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    records = list(
        load_meta(resolve(data_cfg["packed_cache"]))["records"]
    )
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    route_index, points_np, speeds_np = load_route_centerline(
        resolve(data_cfg["route_centerline"])
    )
    poses = load_poses(resolve(data_cfg["clip_index"]))
    pairs = build_pairs(
        train_records, route_index, points_np, poses, cfg, log_file
    )
    train_rows = np.asarray(
        [
            route_index[str(record["token"])]
            for record in train_records
            if str(record["token"]) in route_index
        ],
        dtype=np.int64,
    )
    val_rows = np.asarray(
        [
            route_index[str(record["token"])]
            for record in val_records
            if str(record["token"]) in route_index
        ],
        dtype=np.int64,
    )
    pairs_file = resolve(output_cfg["pairs_file"])
    os.makedirs(os.path.dirname(os.path.abspath(pairs_file)), exist_ok=True)
    np.savez_compressed(
        pairs_file,
        anchors=pairs[:, 0],
        positives=pairs[:, 1],
        train_rows=train_rows,
        val_rows=val_rows,
    )

    points_t = torch.from_numpy(points_np).float()
    speeds_t = torch.from_numpy(speeds_np).float()
    points_t = points_t.to(device)
    speeds_t = speeds_t.to(device)
    points_t.requires_grad_(False)
    speeds_t.requires_grad_(False)

    route_points_count = int(model_dims.get("route_points", 81))
    encoder = RouteKeyEncoder(
        d_model=int(cfg.get("d_model", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(cfg.get("key_dim", 128)),
        blocks=int(cfg.get("blocks", 2)),
        route_points=route_points_count,
    ).to(device)
    optimizer = torch.optim.AdamW(
        encoder.parameters(),
        lr=float(cfg.get("lr", 5e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    temperature = torch.tensor(
        float(cfg.get("temperature", 0.07)), device=device
    )
    epochs = args.epochs if args.epochs >= 0 else int(cfg.get("epochs", 4))
    batch_size = max(int(cfg.get("batch_size", 256)), 2)
    anchor_arr = pairs[:, 0]
    positive_arr = pairs[:, 1]
    log(
        f"route-key train pairs={len(pairs)} train={len(train_rows)} "
        f"val={len(val_rows)} device={device}",
        log_file,
    )
    history = []
    best_error = float("inf")
    best_state = None
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(len(pairs))
        totals = {"loss": 0.0, "accuracy": 0.0}
        batches = 0
        started = time.time()
        encoder.train()
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            if len(batch_ids) < 2:
                continue
            anchor_rows = torch.from_numpy(
                anchor_arr[batch_ids].astype(np.int64)
            ).to(device)
            positive_rows = torch.from_numpy(
                positive_arr[batch_ids].astype(np.int64)
            ).to(device)
            both = torch.cat([anchor_rows, positive_rows], dim=0)
            keys = encoder(points_t[both], speeds_t[both])
            anchor_keys, positive_keys = keys.chunk(2, dim=0)
            logits = (
                anchor_keys @ positive_keys.T
            ) / temperature.clamp_min(0.01)
            labels = torch.arange(
                logits.shape[0], device=device
            )
            loss = 0.5 * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.T, labels)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                encoder.parameters(), float(cfg.get("grad_clip", 1.0))
            )
            optimizer.step()
            accuracy = (
                logits.argmax(dim=-1) == labels
            ).float().mean()
            totals["loss"] += float(loss.detach())
            totals["accuracy"] += float(accuracy)
            batches += 1
        train_loss = totals["loss"] / max(batches, 1)
        train_accuracy = totals["accuracy"] / max(batches, 1)

        train_keys = encode_all(
            encoder, points_t, speeds_t, train_rows, device
        )
        val_keys = encode_all(encoder, points_t, speeds_t, val_rows, device)
        similarity = val_keys @ train_keys.T
        top1 = similarity.argmax(dim=1)
        val_sampled = points_t[
            torch.from_numpy(val_rows.astype(np.int64)).to(device)
        ][:, ::8].reshape(len(val_rows), -1)
        bank_sampled = points_t[
            torch.from_numpy(
                train_rows[top1.cpu().numpy()].astype(np.int64)
            ).to(device)
        ][:, ::8].reshape(len(val_rows), -1)
        geometry_error = (
            val_sampled - bank_sampled
        ).abs().mean(dim=1)
        random_columns = torch.randint(
            0,
            len(train_rows),
            (len(val_rows), 4),
            generator=torch.Generator().manual_seed(seed),
        )
        random_error = torch.stack(
            [
                (
                    val_sampled
                    - points_t[
                        torch.from_numpy(
                            train_rows[
                                random_columns[:, column].numpy()
                            ].astype(np.int64)
                        ).to(device)
                    ][:, ::8].reshape(len(val_rows), -1)
                )
                .abs()
                .mean(dim=1)
                for column in range(4)
            ],
            dim=1,
        ).mean(dim=1)
        metrics = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_accuracy, 5),
            "val_top1_geometry_error": round(
                float(geometry_error.mean()), 5
            ),
            "val_top1_geometry_median": round(
                float(geometry_error.median()), 5
            ),
            "val_random_geometry_error": round(
                float(random_error.mean()), 5
            ),
            "val_top1_cosine": round(
                float(similarity.max(dim=1).values.mean()), 5
            ),
            "val_seconds": round(time.time() - started, 1),
        }
        history.append(metrics)
        log(f"route-key epoch={epoch} {json.dumps(metrics)}", log_file)
        score = float(geometry_error.mean())
        if score < best_error:
            best_error = score
            best_state = {
                "state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in encoder.state_dict().items()
                },
                "config": {
                    "d_model": int(cfg.get("d_model", 128)),
                    "heads": int(cfg.get("heads", 4)),
                    "dropout": float(cfg.get("dropout", 0.05)),
                    "key_dim": int(cfg.get("key_dim", 128)),
                    "blocks": int(cfg.get("blocks", 2)),
                    "route_points": route_points_count,
                },
                "metrics": metrics,
            }
    checkpoint_file = resolve(output_cfg["checkpoint_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True
    )
    torch.save(best_state, checkpoint_file)
    summary = {
        "checkpoint_file": checkpoint_file,
        "pairs": int(len(pairs)),
        "history": history,
        "best_val_top1_geometry_error": best_error,
    }
    summary_file = resolve(output_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(
        f"saved route key encoder={checkpoint_file} "
        f"best_val_geometry_error={best_error:.5f}",
        log_file,
    )


if __name__ == "__main__":
    main()
