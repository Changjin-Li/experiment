"""Pack full MAC-Flow trainval records into contiguous local memmaps."""

from __future__ import annotations

import argparse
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

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.data import (
    _latent_confidence,
    _pad_last,
    _pad_poses,
    _pad_weights,
    _retime_schedule,
    load_clip_posterior,
    load_records,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _write_targets(
    records: list[dict],
    path: str,
    shape: tuple[int, ...],
    workers: int,
) -> None:
    target = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(len(records), *shape)
    )

    def write_one(row: int) -> None:
        with np.load(records[row]["target_latent"]) as data:
            array = np.asarray(data["latents"], dtype=np.float16)
        if array.shape != shape:
            raise ValueError(
                f"target {records[row]['target_latent']} shape {array.shape} != {shape}"
            )
        target[row] = array

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(int(workers), 1)) as pool:
        futures = [pool.submit(write_one, row) for row in range(len(records))]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 500 == 0 or done == len(records):
                log(
                    f"packed targets={done}/{len(records)} "
                    f"elapsed={time.time() - started:.0f}s"
                )
    target.flush()
    del target


def _write_memory(
    paths: list[str],
    out_dir: str,
    bands: int,
    workers: int,
) -> dict:
    first = load_clip_posterior(paths[0], bands=bands)
    shapes = [array.shape for array in first]
    arrays = {
        "latents": np.lib.format.open_memmap(
            os.path.join(out_dir, "memory_latents.npy"),
            mode="w+",
            dtype=np.float16,
            shape=(len(paths), *shapes[0]),
        ),
        "reliability": np.lib.format.open_memmap(
            os.path.join(out_dir, "memory_reliability.npy"),
            mode="w+",
            dtype=np.float16,
            shape=(len(paths), *shapes[1]),
        ),
        "variance": np.lib.format.open_memmap(
            os.path.join(out_dir, "memory_variance.npy"),
            mode="w+",
            dtype=np.float16,
            shape=(len(paths), *shapes[2]),
        ),
        "band_precision": np.lib.format.open_memmap(
            os.path.join(out_dir, "memory_band_precision.npy"),
            mode="w+",
            dtype=np.float16,
            shape=(len(paths), *shapes[3]),
        ),
    }

    keys = ("latents", "reliability", "variance", "band_precision")

    def write_one(row: int) -> None:
        values = load_clip_posterior(paths[row], bands=bands)
        for position, key in enumerate(keys):
            array = np.asarray(values[position], dtype=np.float16)
            if array.shape != shapes[position]:
                raise ValueError(
                    f"memory {paths[row]} field {key} shape {array.shape} mismatch"
                )
            arrays[key][row] = array

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(int(workers), 1)) as pool:
        futures = [pool.submit(write_one, row) for row in range(len(paths))]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 200 == 0 or done == len(paths):
                log(
                    f"packed memory={done}/{len(paths)} "
                    f"elapsed={time.time() - started:.0f}s"
                )
    for array in arrays.values():
        array.flush()
        del array
    return {
        "latents_shape": list(shapes[0]),
        "reliability_shape": list(shapes[1]),
        "variance_shape": list(shapes[2]),
        "band_precision_shape": list(shapes[3]),
    }


def build_packed_cache(args) -> dict:
    records_path = os.path.abspath(args.records)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    records = load_records(records_path)
    if int(args.max_records) > 0:
        records = records[: int(args.max_records)]
    if not records:
        raise RuntimeError(f"no records in {records_path}")
    unique_memory: list[str] = []
    memory_map: dict[str, int] = {}
    for record in records:
        path = str(record["memory_latent"])
        if path not in memory_map:
            memory_map[path] = len(unique_memory)
            unique_memory.append(path)
    with np.load(records[0]["target_latent"]) as data:
        target_shape = tuple(int(value) for value in data["latents"].shape)
    log(
        f"packing records={len(records)} unique_memory={len(unique_memory)} "
        f"target_shape={target_shape} out={out_dir}"
    )
    _write_targets(
        records,
        os.path.join(out_dir, "target_latents.npy"),
        target_shape,
        int(args.workers),
    )
    memory_shapes = _write_memory(
        unique_memory, out_dir, int(args.bands), int(args.workers)
    )
    latent_frames = target_shape[1]
    action_horizon = int(args.action_horizon)
    action_dim = int(args.action_dim)
    context_dim = int(args.context_dim)
    proprio_dim = int(args.proprio_dim)
    retime_frames = int(args.retime_frames)
    action_target = np.zeros(
        (len(records), action_horizon, action_dim), dtype=np.float32
    )
    action_prior = np.zeros(
        (len(records), action_horizon, action_dim), dtype=np.float32
    )
    action_weights = np.zeros((len(records), action_horizon), dtype=np.float32)
    action_quality = np.zeros((len(records),), dtype=np.float32)
    context = np.zeros((len(records), context_dim), dtype=np.float32)
    proprio = np.zeros((len(records), proprio_dim), dtype=np.float32)
    retime = np.zeros((len(records), retime_frames), dtype=np.float32)
    frame_confidence = np.zeros((len(records), latent_frames), dtype=np.float32)
    meta_records = []
    for row, record in enumerate(records):
        target = _pad_poses(
            record["action_target_norm"], action_horizon, action_dim
        )
        prior = _pad_poses(
            record.get("action_prior_norm", target), action_horizon, action_dim
        )
        action_target[row] = target
        action_prior[row] = prior
        action_weights[row] = _pad_weights(
            record.get("action_prior_weights", np.ones(action_horizon)),
            action_horizon,
        )
        action_quality[row] = float(record.get("action_quality", 1.0))
        context[row] = _pad_last(record.get("context") or [], context_dim)
        proprio[row] = _pad_last(record.get("proprio") or [], proprio_dim)
        retime[row] = _retime_schedule(record.get("retime"), retime_frames)
        frame_confidence[row] = _latent_confidence(
            record.get("frame_confidence"), latent_frames
        )
        meta_records.append(
            {
                "token": str(record.get("token", "")),
                "log": str(record.get("log", "")),
                "memory_index": int(memory_map[str(record["memory_latent"])]),
                "packed_index": row,
            }
        )
    np.save(os.path.join(out_dir, "action_target.npy"), action_target)
    np.save(os.path.join(out_dir, "action_prior.npy"), action_prior)
    np.save(os.path.join(out_dir, "action_prior_weights.npy"), action_weights)
    np.save(os.path.join(out_dir, "action_quality.npy"), action_quality)
    np.save(os.path.join(out_dir, "context.npy"), context)
    np.save(os.path.join(out_dir, "proprio.npy"), proprio)
    np.save(os.path.join(out_dir, "retime.npy"), retime)
    np.save(os.path.join(out_dir, "frame_confidence.npy"), frame_confidence)
    dims = {
        "latent_channels": target_shape[0],
        "latent_frames": latent_frames,
        "latent_height": target_shape[2],
        "latent_width": target_shape[3],
        "action_horizon": action_horizon,
        "action_dim": action_dim,
        "bands": int(args.bands),
        "context_dim": context_dim,
        "proprio_dim": proprio_dim,
        "retime_frames": retime_frames,
    }
    summary = {
        "records": meta_records,
        "unique_memory": len(unique_memory),
        "dims": dims,
        "memory_shapes": memory_shapes,
    }
    save_json(os.path.join(out_dir, "meta.json"), summary, config=vars(args))
    log(
        f"wrote packed cache records={len(meta_records)} "
        f"unique_memory={len(unique_memory)}"
    )
    return {"records": len(meta_records), "unique_memory": len(unique_memory)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--records", default="outputs/memflow/joint_trainval.json")
    parser.add_argument("--out", default="/tmp/memflow_packed")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--action-dim", type=int, default=3)
    parser.add_argument("--context-dim", type=int, default=9)
    parser.add_argument("--proprio-dim", type=int, default=8)
    parser.add_argument("--retime-frames", type=int, default=9)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("records", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    build_packed_cache(args)


if __name__ == "__main__":
    main()
