"""Build the route-familiarity memory bank and query route keys."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.data.packed import load_meta, split_records_by_log
from memwam.memory.route_familiarity import (
    denormalize_waypoints_normalized,
    frenet_waypoints,
    log_name_mapping,
    static_latent_descriptor,
    summarize_route,
)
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


def encode_keys(
    encoder: RouteKeyEncoder,
    points: np.ndarray,
    speeds: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    encoder.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(points), batch_size):
            batch_points = torch.from_numpy(
                np.asarray(
                    points[start : start + batch_size], dtype=np.float32
                )
            ).to(device)
            batch_speeds = torch.from_numpy(
                np.asarray(
                    speeds[start : start + batch_size], dtype=np.float32
                )
            ).to(device)
            outputs.append(encoder(batch_points, batch_speeds).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def compute_familiarity(
    query_keys: np.ndarray,
    bank_keys: np.ndarray,
    query_log_ids: np.ndarray,
    bank_log_ids: np.ndarray,
    top_k: int = 8,
    chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    top_keys = bank_keys
    top_count = min(int(top_k), top_keys.shape[0])
    familiarity = np.zeros(len(query_keys), dtype=np.float32)
    mean_similarity = np.zeros(len(query_keys), dtype=np.float32)
    for start in range(0, len(query_keys), chunk):
        end = min(start + chunk, len(query_keys))
        cosine = query_keys[start:end] @ top_keys.T
        query_logs = query_log_ids[start:end]
        known = query_logs >= 0
        if bool(known.any()):
            same_log = bank_log_ids[None, :] == query_logs[:, None]
            allowed = ~same_log | ~known[:, None]
            cosine = np.where(allowed, cosine, -1e9)
        top_values = np.partition(
            cosine, -top_count, axis=1
        )[:, -top_count:]
        top_values = np.sort(top_values, axis=1)[:, ::-1]
        familiarity[start:end] = top_values[:, 0]
        mean_similarity[start:end] = top_values.mean(axis=1)
    return familiarity, mean_similarity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/route_familiarity_memory.yaml"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_cfg = dict(config["data"])
    bank_cfg = dict(config["bank"])
    key_cfg = dict(config["key_encoder"])
    log_file = resolve(bank_cfg["log_file"])
    if os.path.isfile(log_file):
        os.remove(log_file)
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    key_checkpoint = resolve(key_cfg["output"]["checkpoint_file"])
    payload = torch.load(
        key_checkpoint, map_location="cpu", weights_only=False
    )
    key_config = dict(payload["config"])
    encoder = RouteKeyEncoder(**key_config).to(device)
    encoder.load_state_dict(payload["state_dict"], strict=True)
    encoder.eval()

    records = list(
        load_meta(resolve(data_cfg["packed_cache"]))["records"]
    )
    train_records, val_records = split_records_by_log(
        records,
        float(data_cfg.get("val_log_fraction", 0.05)),
        int(data_cfg.get("seed", 0)),
    )
    route = np.load(
        resolve(data_cfg["route_centerline"]), allow_pickle=True
    )
    route_tokens = [
        str(token) for token in route["tokens"].tolist()
    ]
    route_index = {token: row for row, token in enumerate(route_tokens)}
    points = np.asarray(route["points"], dtype=np.float32)
    speeds = np.asarray(route["speeds"], dtype=np.float32)
    log(f"encoding trainval route keys rows={len(points)}", log_file)
    trainval_keys = encode_keys(encoder, points, speeds, device)

    navtest_cfg = dict(data_cfg.get("navtest", {}))
    navtest_route = np.load(
        resolve(navtest_cfg["route_centerline"]), allow_pickle=True
    )
    navtest_tokens = [
        str(token) for token in navtest_route["tokens"].tolist()
    ]
    navtest_points = np.asarray(navtest_route["points"], dtype=np.float32)
    navtest_speeds = np.asarray(navtest_route["speeds"], dtype=np.float32)
    log(f"encoding navtest route keys rows={len(navtest_points)}", log_file)
    navtest_keys = encode_keys(
        encoder, navtest_points, navtest_speeds, device
    )

    train_rows = np.asarray(
        [
            route_index[str(record["token"])]
            for record in train_records
        ],
        dtype=np.int64,
    )
    action_target = np.load(
        os.path.join(
            resolve(data_cfg["packed_cache"]), "action_target.npy"
        ),
        mmap_mode="r",
    )
    memory_latents = np.load(
        os.path.join(
            resolve(data_cfg["packed_cache"]), "memory_latents.npy"
        ),
        mmap_mode="r",
    )
    static_cache: dict[int, np.ndarray] = {}
    samples = int(bank_cfg.get("route_samples", 9))
    count = len(train_records)
    bank_traj = np.zeros((count, 8, 3), dtype=np.float32)
    bank_frenet = np.zeros((count, 8, 3), dtype=np.float32)
    bank_static = np.zeros((count, 48), dtype=np.float32)
    bank_route_points = np.zeros((count, samples, 2), dtype=np.float32)
    bank_route_speeds = np.zeros((count, samples), dtype=np.float32)
    bank_log_ids = np.zeros(count, dtype=np.int64)
    bank_tokens = []
    mapping = log_name_mapping(record["log"] for record in train_records)
    started = time.time()
    for position, record in enumerate(train_records):
        row = int(route_index[str(record["token"])])
        packed_row = int(record["packed_index"])
        memory_index = int(record["memory_index"])
        normalized = np.asarray(
            action_target[packed_row], dtype=np.float32
        )
        physical = denormalize_waypoints_normalized(normalized)
        bank_traj[position] = physical
        bank_frenet[position] = frenet_waypoints(
            physical, points[row].astype(np.float64)
        )
        if memory_index not in static_cache:
            static_cache[memory_index] = static_latent_descriptor(
                np.asarray(memory_latents[memory_index], dtype=np.float32)
            )
        bank_static[position] = static_cache[memory_index]
        route_points_sampled, route_speeds_sampled = summarize_route(
            points[row], speeds[row], samples=samples
        )
        bank_route_points[position] = route_points_sampled
        bank_route_speeds[position] = route_speeds_sampled
        bank_log_ids[position] = int(mapping[str(record["log"])])
        bank_tokens.append(str(record["token"]))
        if (position + 1) % 5000 == 0 or position + 1 == count:
            log(
                f"bank values={position + 1}/{count} "
                f"elapsed={time.time() - started:.0f}s",
                log_file,
            )
    bank_keys = trainval_keys[train_rows]

    trainval_log_ids = np.asarray(
        [mapping.get(str(record["log"]), -1) for record in records],
        dtype=np.int64,
    )
    log("computing trainval familiarity", log_file)
    trainval_familiarity, trainval_mean = compute_familiarity(
        trainval_keys, bank_keys, trainval_log_ids, bank_log_ids
    )
    log("computing navtest familiarity", log_file)
    navtest_familiarity, navtest_mean = compute_familiarity(
        navtest_keys,
        bank_keys,
        np.full(len(navtest_keys), -1, dtype=np.int64),
        bank_log_ids,
    )
    bank_file = resolve(bank_cfg["route_bank_file"])
    os.makedirs(os.path.dirname(os.path.abspath(bank_file)), exist_ok=True)
    log_names = sorted(mapping, key=mapping.get)
    np.savez_compressed(
        bank_file,
        keys=bank_keys.astype(np.float32),
        traj=bank_traj,
        frenet=bank_frenet,
        static=bank_static.astype(np.float16),
        route_points=bank_route_points,
        route_speeds=bank_route_speeds,
        log_ids=bank_log_ids,
        log_names=np.asarray(log_names),
        tokens=np.asarray(bank_tokens),
    )
    trainval_keys_file = resolve(bank_cfg["trainval_keys_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(trainval_keys_file)),
        exist_ok=True,
    )
    np.savez_compressed(
        trainval_keys_file,
        tokens=np.asarray(route_tokens),
        keys=trainval_keys,
        logs=np.asarray([str(record["log"]) for record in records]),
        familiarity=trainval_familiarity,
        mean_similarity=trainval_mean,
    )
    navtest_keys_file = resolve(bank_cfg["navtest_keys_file"])
    np.savez_compressed(
        navtest_keys_file,
        tokens=np.asarray(navtest_tokens),
        keys=navtest_keys,
        familiarity=navtest_familiarity,
        mean_similarity=navtest_mean,
    )
    val_set = {str(record["token"]) for record in val_records}
    val_mask = np.asarray(
        [str(record["token"]) in val_set for record in records], dtype=bool
    )
    summary = {
        "route_bank_file": bank_file,
        "trainval_keys_file": trainval_keys_file,
        "navtest_keys_file": navtest_keys_file,
        "bank_entries": int(count),
        "bank_logs": len(mapping),
        "key_dim": int(bank_keys.shape[1]),
        "val_familiarity_quantiles": np.quantile(
            trainval_familiarity[val_mask], [0.0, 0.25, 0.5, 0.75, 1.0]
        ).tolist(),
        "navtest_familiarity_quantiles": np.quantile(
            navtest_familiarity, [0.0, 0.25, 0.5, 0.75, 1.0]
        ).tolist(),
        "seconds": round(time.time() - started, 1),
    }
    summary_file = resolve(bank_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"done {json.dumps(summary)}", log_file)


if __name__ == "__main__":
    main()
