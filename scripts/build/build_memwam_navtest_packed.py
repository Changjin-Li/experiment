"""Build the MemWAM navtest packed cache from posterior memory assets."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def pad_vector(values, size: int) -> list[float]:
    output = [0.0] * int(size)
    if values is None:
        return output
    array = [float(value) for value in list(values)[: int(size)]]
    output[: len(array)] = array
    return output


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--records", default="outputs/memflow/navtest_records.json"
    )
    parser.add_argument(
        "--features",
        default="outputs/evaluation/navtest_action_features.npz",
    )
    parser.add_argument(
        "--out", default="outputs/memwam_model/navtest_packed"
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    records_path = resolve(args.records)
    features_path = resolve(args.features)
    out_dir = resolve(args.out)
    os.makedirs(out_dir, exist_ok=True)
    with open(records_path, "r", encoding="utf-8") as handle:
        records = list(json.load(handle)["records"])
    with np.load(features_path, allow_pickle=True) as data:
        feature_tokens = [str(token) for token in data["tokens"].tolist()]
        prior_norm = np.asarray(data["prior_norm"], dtype=np.float32)
        prior_weights = np.asarray(data["prior_weights"], dtype=np.float32)
        quality = np.asarray(data["quality"], dtype=np.float32)
    feature_index = {
        token: row for row, token in enumerate(feature_tokens)
    }
    tokens = [str(record["token"]) for record in records]
    missing_features = [t for t in tokens if t not in feature_index]
    if missing_features:
        raise KeyError(
            f"{len(missing_features)} navtest tokens missing features: "
            f"{missing_features[:4]}"
        )
    count = len(records)
    log(f"navtest records={count} out={out_dir}")

    with np.load(
        os.path.join(REPO_ROOT, records[0]["memory_latent"])
        if not os.path.isabs(records[0]["memory_latent"])
        else records[0]["memory_latent"]
    ) as sample:
        latent_shape = sample["latents"].shape
        reliability_shape = sample["reliability"].shape
        band_shape = sample["band_precision"].shape
    memory_latents = np.lib.format.open_memmap(
        os.path.join(out_dir, "memory_latents.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(count, *latent_shape),
    )
    memory_reliability = np.lib.format.open_memmap(
        os.path.join(out_dir, "memory_reliability.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(count, *reliability_shape),
    )
    memory_variance = np.lib.format.open_memmap(
        os.path.join(out_dir, "memory_variance.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(count, *reliability_shape),
    )
    memory_band_precision = np.lib.format.open_memmap(
        os.path.join(out_dir, "memory_band_precision.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(count, *band_shape),
    )

    def write_row(row: int) -> None:
        record = records[row]
        path = str(record["memory_latent"])
        if not os.path.isabs(path):
            path = os.path.join(REPO_ROOT, path)
        with np.load(path) as data:
            memory_latents[row] = np.asarray(
                data["latents"], dtype=np.float16
            )
            memory_reliability[row] = np.asarray(
                data["reliability"], dtype=np.float16
            )
            memory_variance[row] = np.asarray(
                data["variance"], dtype=np.float16
            )
            memory_band_precision[row] = np.asarray(
                data["band_precision"], dtype=np.float16
            )

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(int(args.workers), 1)) as pool:
        futures = [pool.submit(write_row, row) for row in range(count)]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 500 == 0 or done == count:
                log(f"filled memory rows={done}/{count}")
    for array in (
        memory_latents,
        memory_reliability,
        memory_variance,
        memory_band_precision,
    ):
        array.flush()
    del (
        memory_latents,
        memory_reliability,
        memory_variance,
        memory_band_precision,
    )
    rows = [feature_index[token] for token in tokens]
    np.save(
        os.path.join(out_dir, "action_prior.npy"),
        prior_norm[rows].astype(np.float32),
    )
    np.save(
        os.path.join(out_dir, "action_prior_weights.npy"),
        prior_weights[rows].astype(np.float32),
    )
    np.save(
        os.path.join(out_dir, "action_quality.npy"),
        quality[rows].astype(np.float32),
    )
    context = np.stack(
        [pad_vector(record.get("context"), 9) for record in records],
        axis=0,
    ).astype(np.float32)
    proprio = np.stack(
        [pad_vector(record.get("proprio"), 8) for record in records],
        axis=0,
    ).astype(np.float32)
    np.save(os.path.join(out_dir, "context.npy"), context)
    np.save(os.path.join(out_dir, "proprio.npy"), proprio)
    meta_records = [
        {
            "token": token,
            "log": str(record.get("log", "")),
            "memory_index": row,
            "packed_index": row,
        }
        for row, (record, token) in enumerate(zip(records, tokens))
    ]
    with open(
        os.path.join(out_dir, "meta.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump({"records": meta_records}, handle)
    summary = {
        "records": count,
        "source_records": records_path,
        "source_features": features_path,
        "out": out_dir,
        "latent_shape": list(latent_shape),
        "seconds": round(time.time() - started, 1),
    }
    with open(
        os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
    log(f"done {summary}")


if __name__ == "__main__":
    main()
