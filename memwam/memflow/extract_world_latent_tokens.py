"""Extract memory-injected future video latent tokens for planning/critics."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.memflow.data import load_clip_posterior, load_packed_records
from memwam.memflow.evaluate import (
    build_prior,
    pad_vector,
    prepare_condition,
    read_frame,
)
from memwam.memflow.route_planner_data import load_planner_records
from memwam.paths import SIMWAM_CHECKPOINT


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def prepare_condition_parallel(records, current, prior, device):
    def load_memory(record):
        memory, reliability, variance, band = load_clip_posterior(
            os.path.join(REPO_ROOT, record["memory_latent"]), bands=prior.bands
        )
        return memory, reliability, variance, band

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(32, len(records))
    ) as pool:
        memory_rows = list(pool.map(load_memory, records))

    def tensor(values):
        return torch.from_numpy(
            np.stack(values, axis=0).astype(np.float32)
        ).to(device=device)

    condition = {
        "memory_latent": tensor([r[0] for r in memory_rows]),
        "current_latent": current.to(device=device, dtype=torch.float32),
        "memory_reliability": tensor([r[1] for r in memory_rows]),
        "memory_variance": tensor([r[2] for r in memory_rows]),
        "memory_band_precision": tensor([r[3] for r in memory_rows]),
        "retime": tensor(
            [pad_vector(r.get("retime"), 9) for r in records]
        ),
        "frame_confidence": tensor(
            [pad_vector(r.get("frame_confidence"), prior.latent_frames) for r in records]
        ),
        "action_prior_norm": tensor(
            [
                np.asarray(r["action_prior_norm"], dtype=np.float32).reshape(
                    prior.action_horizon, prior.action_dim
                )
                for r in records
            ]
        ),
        "action_prior_weights": tensor(
            [pad_vector(r.get("action_prior_weights"), prior.action_horizon) for r in records]
        ),
        "action_quality": torch.tensor(
            [float(r.get("action_quality", 1.0)) for r in records],
            device=device,
            dtype=torch.float32,
        ),
        "context": tensor([pad_vector(r.get("context"), prior.context_dim) for r in records]),
        "proprio": tensor([pad_vector(r.get("proprio"), prior.proprio_dim) for r in records]),
    }
    return condition


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--split", choices=("trainval", "navtest"), required=True)
    parser.add_argument(
        "--checkpoint", default="outputs/memflow/train_spectral/checkpoint_best.pt"
    )
    parser.add_argument("--simwam_checkpoint", default="")
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument("--packed_cache", default="/tmp/memflow_packed")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in ("checkpoint", "simwam_checkpoint", "records", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    device = torch.device(args.device)
    if args.split == "trainval":
        records = load_packed_records(os.path.join(REPO_ROOT, args.packed_cache))
    else:
        records = load_planner_records(args.records)
    if int(args.limit) > 0:
        records = records[: int(args.limit)]
    prior = build_prior(args.checkpoint, device)
    simwam = None
    if args.split == "navtest":
        from memwam.memory.encoding import build_vae

        simwam = None
        vae = build_vae(str(device))
    packed = None
    packed_arrays = None
    if args.split == "trainval":
        cache_dir = os.path.join(REPO_ROOT, args.packed_cache)
        packed_arrays = {}
        for name in (
            "target_latents",
            "memory_latents",
            "memory_reliability",
            "memory_variance",
            "memory_band_precision",
            "action_prior_norm",
            "action_prior_weights",
            "action_quality",
            "context",
            "proprio",
            "retime",
            "frame_confidence",
        ):
            filename = "action_prior.npy" if name == "action_prior_norm" else f"{name}.npy"
            packed_arrays[name] = np.load(
                os.path.join(cache_dir, filename), mmap_mode="r"
            )
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tokens_out = [str(r["token"]) for r in records]
    n = len(records)
    canvas = np.lib.format.open_memmap(
        out, mode="w+", dtype=np.float16, shape=(n, 3, 24, 42, 48)
    )
    log(
        f"split={args.split} records={n} prior_bands={prior.bands} "
        f"out={out}",
    )
    started = time.time()
    batch_size = max(int(args.batch_size), 1)
    for offset in range(0, n, batch_size):
        batch = records[offset : offset + batch_size]
        end = offset + len(batch)
        if args.split == "trainval":
            rows = np.asarray(
                [int(r.get("packed_index", offset + i)) for i, r in enumerate(batch)],
                dtype=np.int64,
            )
            mem_rows = np.asarray(
                [int(r["memory_index"]) for r in batch], dtype=np.int64
            )
            current = torch.from_numpy(
                np.asarray(packed_arrays["target_latents"][rows, :, 0:1, :, :], dtype=np.float32)
            ).to(device)
        else:
            paths = [str(r["paths"][0]) for r in batch]
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(32, len(paths))
            ) as pool:
                images = list(pool.map(read_frame, paths))
            image_tensor = torch.stack(
                [
                    torch.from_numpy(np.asarray(img).astype(np.float32))
                    .permute(2, 0, 1)
                    / 127.5
                    - 1.0
                    for img in images
                ],
                dim=0,
            )
            with torch.no_grad():
                latent = vae.single_encode(
                    image_tensor.to(device=device, dtype=torch.bfloat16).unsqueeze(2),
                    device=str(device),
                )
            if latent.ndim == 4:
                latent = latent.unsqueeze(0)
            current = latent.float()
        if args.split == "trainval":
            def tensor_from(name, index_array=None):
                values = packed_arrays[name]
                if index_array is not None:
                    values = values[index_array]
                else:
                    values = values[rows]
                return torch.from_numpy(np.asarray(values, dtype=np.float32)).to(device)

            condition = {
                "memory_latent": tensor_from("memory_latents", mem_rows),
                "current_latent": current,
                "memory_reliability": tensor_from("memory_reliability", mem_rows),
                "memory_variance": tensor_from("memory_variance", mem_rows),
                "memory_band_precision": tensor_from(
                    "memory_band_precision", mem_rows
                ),
                "retime": tensor_from("retime"),
                "frame_confidence": tensor_from("frame_confidence"),
                "action_prior_norm": tensor_from("action_prior_norm"),
                "action_prior_weights": tensor_from("action_prior_weights"),
                "action_quality": tensor_from("action_quality"),
                "context": tensor_from("context"),
                "proprio": tensor_from("proprio"),
            }
        else:
            condition = prepare_condition_parallel(batch, current, prior, device)
        with torch.no_grad():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=str(device).startswith("cuda"),
            ):
                result = prior.predict_clean(
                    memory_latent=condition["memory_latent"],
                    current_latent=condition["current_latent"],
                    retime=condition["retime"],
                    retime_frames=int(condition["retime"].shape[1]),
                    frame_confidence=condition["frame_confidence"],
                    memory_reliability=condition["memory_reliability"],
                    memory_variance=condition["memory_variance"],
                    memory_band_precision=condition["memory_band_precision"],
                    action_prior_norm=condition["action_prior_norm"],
                    action_prior_weights=condition["action_prior_weights"],
                    action_quality=condition["action_quality"],
                    context=condition["context"],
                    proprio=condition["proprio"],
                )
            z_hat = result["video_latent"].float()
        tokens = z_hat.permute(0, 2, 3, 4, 1).cpu().numpy().astype(np.float16)
        if tokens.shape[0] != len(batch):
            raise ValueError(f"z_hat batch {tokens.shape} != {len(batch)}")
        canvas[offset:end] = tokens
        if ((offset // batch_size) + 1) % 4 == 0 or end == n:
            elapsed = time.time() - started
            rate = end / max(elapsed, 1e-9)
            log(
                f"done {end}/{n} elapsed={elapsed:.0f}s rate={rate:.2f}/s "
                f"eta={(n - end) / max(rate, 1e-9):.0f}s"
            )
    canvas.flush()
    np.save(out.replace(".npy", "_tokens.npy"), np.asarray(tokens_out))
    log(f"wrote {out} tokens={n} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
