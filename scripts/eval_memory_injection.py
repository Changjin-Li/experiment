"""Evaluate memory-injected video rollouts on the full navtest split.

Baseline per-scene metrics can be reused from an existing rows file; only the
memory-injected condition is rolled out. Memory retrieval is causal and classed
into three outcomes:

* no prototype or below retrieval threshold -> guide equals base (tie);
* prototype clip lazy-encoded -> batched with the frozen VAE before rollout;
* batched frozen SimWAM rollout with the trained spectral adapter.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time

import cv2
import numpy as np
import torch

from memwam.eval.video_metrics import LpipsMetric, psnr, ssim
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig, load_cached_context
from memwam.injection import SpectralMemoryAdapter, context_vector, memory_conditioned_rollout
from memwam.injection.config import AdapterConfig
from memwam.injection.latent_init.video_adapter import PosteriorVideoInitializer
from memwam.injection.rollout import denoise_from_state
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.memory.appearance import image_descriptor
from memwam.memory.encoding import encode_clips_batch, fusion_cache_name
from memwam.memory.structure import fuse_prototype_from_visits
from memwam.memory3d.posterior import (
    derive_variance_from_reliability,
    spectral_precision_summary,
)
from memwam.paths import OUTPUTS_ROOT, SIMWAM_CHECKPOINT, clip_index_path

FRAME_SIZE = (672, 384)  # cv2 (width, height)
FUTURE_FRAMES = tuple(range(1, 9))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_frame(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, FRAME_SIZE, interpolation=cv2.INTER_AREA)


def load_base_rows(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "base" in row:
                rows.append(row)
    return rows


def load_token_index(path: str) -> dict[str, tuple[str, list[dict], int]]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    mapping = {}
    for log_name in sorted(raw):
        entries = raw[log_name]
        for position, entry in enumerate(entries):
            mapping[str(entry["token"])] = (log_name, entries, position)
    return mapping


def sample_confidence(values: list, source_frames: int, target_frames: int) -> list[float]:
    if not values:
        return [1.0] * target_frames
    array = np.asarray(
        [np.nan if value is None else float(value) for value in values], dtype=np.float64
    )
    valid = np.isfinite(array)
    if not np.any(valid):
        return [0.0] * target_frames
    positions = np.linspace(0.0, max(source_frames - 1, 0), target_frames)
    sampled = np.interp(positions, np.flatnonzero(valid), array[valid])
    return [float(np.clip(value, 0.0, 1.0)) for value in sampled]


def ssim_pair(pair: tuple[np.ndarray, np.ndarray]) -> float:
    return ssim(pair[0], pair[1])


def score_decoded(
    decoded: torch.Tensor,
    real_frames_list: list[list[np.ndarray]],
    lpips_metric: LpipsMetric,
) -> list[dict]:
    decoded = decoded.detach().float().clamp(-1.0, 1.0)
    decoded = ((decoded + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    if decoded.ndim != 5:
        raise ValueError(f"decoded batch must be 5-D, got {decoded.shape}")
    all_generated = []
    for index in range(len(real_frames_list)):
        if decoded.shape[0] in (1, len(real_frames_list)):
            sample_frames = decoded[index] if decoded.shape[0] > 1 else decoded[0]
        else:
            raise ValueError(f"unexpected decoded batch shape {decoded.shape}")
        if sample_frames.shape[0] == 3:
            frames = [
                np.transpose(sample_frames[:, t], (1, 2, 0))
                for t in range(sample_frames.shape[1])
            ]
        else:
            frames = [
                np.transpose(sample_frames[t], (1, 2, 0))
                for t in range(sample_frames.shape[0])
            ]
        all_generated.append(frames)
    ssim_jobs = []
    for index in range(len(all_generated)):
        for t in FUTURE_FRAMES:
            ssim_jobs.append((all_generated[index][t], real_frames_list[index][t]))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(32, len(ssim_jobs) or 1)
    ) as pool:
        ssim_flat = list(pool.map(ssim_pair, ssim_jobs))
    lpips_jobs_gen = []
    lpips_jobs_real = []
    for index in range(len(all_generated)):
        for t in FUTURE_FRAMES:
            lpips_jobs_gen.append(all_generated[index][t])
            lpips_jobs_real.append(real_frames_list[index][t])
    lpips_flat = lpips_metric.per_frame(lpips_jobs_gen, lpips_jobs_real)
    frames_per_scene = len(FUTURE_FRAMES)
    results = []
    for index in range(len(all_generated)):
        frames = all_generated[index]
        real_frames = real_frames_list[index]
        psnr_values = [psnr(frames[t], real_frames[t]) for t in FUTURE_FRAMES]
        ssim_values = ssim_flat[index * frames_per_scene : (index + 1) * frames_per_scene]
        lpips_values = lpips_flat[index * frames_per_scene : (index + 1) * frames_per_scene]
        results.append(
            {
                "psnr": float(np.mean(psnr_values)),
                "ssim": float(np.mean(ssim_values)),
                "lpips": float(np.mean(lpips_values)),
                "psnr_frames": [float(value) for value in psnr_values],
                "ssim_frames": [float(value) for value in ssim_values],
                "lpips_frames": [float(value) for value in lpips_values],
            }
        )
    return results


def paired_block(rows: list[dict], metric: str) -> dict:
    deltas = []
    for row in rows:
        base = row["base"][metric]
        guide = row["guide"][metric] if row.get("has_memory", True) else base
        deltas.append(float(guide) - float(base))
    array = np.asarray(deltas, dtype=np.float64)
    if array.size == 0:
        return {}
    lower_better = metric == "lpips"
    wins = int((array < 0).sum()) if lower_better else int((array > 0).sum())
    losses = int((array > 0).sum()) if lower_better else int((array < 0).sum())
    return {
        "delta": round(float(array.mean()), 6),
        "se": round(float(array.std(ddof=1) / np.sqrt(len(array))), 6)
        if len(array) > 1
        else 0.0,
        "wins": wins,
        "losses": losses,
        "ties": int(len(array) - wins - losses),
    }


def summarize(rows: list[dict]) -> dict:
    memory_rows = [row for row in rows if row.get("has_memory")]
    metrics = ("psnr", "ssim", "lpips")

    def means(subset: list[dict], key: str) -> dict:
        if not subset:
            return {}
        return {
            metric: round(
                float(np.mean([float(row[key][metric]) for row in subset])), 5
            )
            for metric in metrics
        }

    return {
        "n_scored": len(rows),
        "n_memory": len(memory_rows),
        "n_no_memory": len(rows) - len(memory_rows),
        "full": {
            "n": len(rows),
            "base": means(rows, "base"),
            "guide": means(rows, "guide"),
            "paired": {metric: paired_block(rows, metric) for metric in metrics},
        },
        "memory_subset": {
            "n": len(memory_rows),
            "base": means(memory_rows, "base"),
            "guide": means(memory_rows, "guide"),
            "paired": {metric: paired_block(memory_rows, metric) for metric in metrics},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--initializer", choices=("", "spectral", "posterior"), default=""
    )
    parser.add_argument("--memory", default="")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--index", default="")
    parser.add_argument("--base-rows", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--simwam-checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance-enabled", type=int, default=1)
    parser.add_argument("--sigma-stop", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--encode-height", type=int, default=384)
    parser.add_argument("--encode-width", type=int, default=672)
    parser.add_argument("--encode-workers", type=int, default=32)
    parser.add_argument("--min-retrieval-score", type=float, default=0.35)
    parser.add_argument("--top-k-prototypes", type=int, default=1)
    parser.add_argument("--max-segment-candidates", type=int, default=1)
    parser.add_argument("--trajectory-modes", type=int, default=0)
    parser.add_argument("--trajectory-mode-distance", type=float, default=1.0)
    parser.add_argument("--trajectory-mode-speed-weight", type=float, default=0.5)
    parser.add_argument("--structure-bands", type=int, default=4)
    parser.add_argument("--structure-weight", type=float, default=0.9)
    parser.add_argument("--structure-band-decay", type=float, default=1.0)
    parser.add_argument("--structure-variance-tau", type=float, default=4.0)
    parser.add_argument("--structure-consistency-tau", type=float, default=4.0)
    parser.add_argument("--paired-base", type=int, default=1)
    parser.add_argument("--adapter-beta-max", type=float, default=-1.0)
    parser.add_argument("--use-memory-reliability", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        OUTPUTS_ROOT, "memory", "trainval_3d_ssm_unified", "memory_index.json"
    )
    adapter_path = args.adapter or os.path.join(
        OUTPUTS_ROOT, "injection", "train_adapter", "adapter.pt"
    )
    index_path = args.index or clip_index_path("test")
    base_rows_path = args.base_rows or os.path.join(
        OUTPUTS_ROOT, "baseline", "navtest_video", "rows.jsonl"
    )
    out_dir = args.out or os.path.join(OUTPUTS_ROOT, "evaluation", "navtest_video")
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(1)

    memory = load_memory(memory_path)
    memory_root = os.path.dirname(os.path.abspath(memory_path))
    visual_storage = str(memory.get("config", {}).get("visual_storage", "latent"))
    config_values = dict(memory.get("config", {}))
    config_values.update(vars(args))
    if int(args.trajectory_modes) <= 0:
        config_values.pop("trajectory_modes", None)
    memory_config = MemoryConfig.from_mapping(config_values)
    log(
        f"memory={memory_path} segments={len(memory.get('segments', {}))} "
        f"storage={visual_storage} adapter={adapter_path}"
    )

    base_rows = load_base_rows(base_rows_path)
    rows = base_rows[:: max(args.stride, 1)]
    if args.limit:
        rows = rows[: args.limit]
    token_index = load_token_index(index_path)
    rows_path = os.path.join(out_dir, "rows.jsonl")
    done = set()
    if os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(json.loads(line)["token"])
                except json.JSONDecodeError:
                    continue
    pending = [row for row in rows if row["token"] not in done]
    log(f"rows={len(rows)} done={len(done)} pending={len(pending)}")

    scenes = []
    skipped = {"missing_token": 0, "short": 0, "missing_frame": 0}
    for row in pending:
        token = str(row["token"])
        found = token_index.get(token)
        if found is None:
            skipped["missing_token"] += 1
            continue
        log_name, entries, position = found
        if position + memory_config.frames > len(entries):
            skipped["short"] += 1
            continue
        window = entries[position : position + memory_config.frames]
        paths = [entry["path"] for entry in window]
        if not all(os.path.exists(path) for path in paths):
            skipped["missing_frame"] += 1
            continue
        scenes.append(
            {
                "token": token,
                "log": log_name,
                "index": int(row.get("index", len(scenes))),
                "entry": window[0],
                "window": window,
                "paths": paths,
                "base": row["base"],
            }
        )
    log(f"scenes={len(scenes)} skipped={skipped}")

    if visual_storage == "paths" and scenes:
        descriptor_fn = lambda path: image_descriptor(
            path, size=int(memory_config.appearance_pool)
        )
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(32, len(scenes))
        ) as pool:
            descriptors = list(
                pool.map(descriptor_fn, [scene["entry"]["path"] for scene in scenes])
            )
    else:
        descriptors = [None for _ in scenes]

    plans = []
    for scene, descriptor in zip(scenes, descriptors):
        query = {
            "pose": scene["entry"]["pose"][:3],
            "ego": scene["entry"]["ego"],
            "cmd": scene["entry"]["cmd"],
        }
        result = retrieve_memory(
            memory, query, memory_config, query_signature=descriptor
        )
        prototype = None
        if not result["abstain"] and result.get("prototypes"):
            chosen = result["prototypes"][0]
            segment = memory.get("segments", {}).get(result["segment_key"], {})
            for candidate in segment.get("prototypes", []):
                if candidate.get("clip_path") == chosen.get("clip_path"):
                    prototype = candidate
                    break
        plans.append({"scene": scene, "result": result, "prototype": prototype})
    active = [
        plan
        for plan in plans
        if plan["prototype"] is not None
        and plan["prototype"].get("clip_path")
    ]
    log(
        f"plans={len(plans)} active={len(active)} "
        f"abstain={len(plans) - len(active)}"
    )

    # Write fallback rows immediately (tie with base).
    with open(rows_path, "a", encoding="utf-8") as handle:
        for plan in plans:
            if plan["prototype"] is not None and plan["prototype"].get("clip_path"):
                continue
            scene = plan["scene"]
            base = scene["base"]
            handle.write(
                json.dumps(
                    {
                        "token": scene["token"],
                        "log": scene["log"],
                        "index": scene["index"],
                        "segment_key": plan["result"].get("segment_key"),
                        "visit_count": plan["result"].get("visit_count", 0),
                        "memory_tier": plan["result"].get("memory_tier"),
                        "has_memory": False,
                        "abstain": True,
                        "confidence": plan["result"].get("confidence", {}),
                        "base": base,
                        "guide": base,
                    }
                )
                + "\n"
            )
        handle.flush()

    if not active:
        with open(rows_path, encoding="utf-8") as handle:
            all_rows = [json.loads(line) for line in handle if line.strip()]
        summary = summarize(all_rows)
        save_json(os.path.join(out_dir, "summary.json"), summary, config=vars(args))
        log(json.dumps(summary["full"], indent=1))
        return

    host = SimWAMHost(
        SimWAMHostConfig(checkpoint=args.simwam_checkpoint, load_text_encoder=False)
    ).load()
    model = host._model
    device = torch.device(args.device)
    text_context, text_mask = load_cached_context(DEFAULT_PROMPT, device=str(device))
    text_context = text_context[None]
    text_mask = text_mask[None]
    lpips_metric = LpipsMetric(net=args.lpips_net, device=str(device))

    checkpoint = torch.load(adapter_path, map_location=device, weights_only=False)
    checkpoint_config = dict(checkpoint.get("config", {}))
    adapter_config = AdapterConfig.from_mapping(checkpoint_config)
    beta_max = (
        float(args.adapter_beta_max)
        if args.adapter_beta_max >= 0.0
        else adapter_config.beta_max
    )
    initializer_type = args.initializer or str(
        checkpoint_config.get("initializer", "spectral")
    )
    if initializer_type == "posterior":
        with torch.device(device):
            adapter = PosteriorVideoInitializer(
                context_dim=int(checkpoint["context_dim"]),
                latent_channels=adapter_config.latent_channels,
                latent_frames=adapter_config.latent_frames,
                bands=adapter_config.bands,
                hidden=adapter_config.hidden,
                rank=adapter_config.rank,
                grid=(adapter_config.grid_h, adapter_config.grid_w),
                beta_min=adapter_config.beta_min,
                beta_max=beta_max,
                band_prior_end=adapter_config.band_prior_end,
                spatial_gains=int(adapter_config.spatial_gains),
                token_layers=int(checkpoint_config.get("token_layers", 1)),
                token_heads=int(checkpoint_config.get("token_heads", 4)),
                token_ffn=int(checkpoint_config.get("token_ffn", 256)),
                dropout=float(checkpoint_config.get("dropout", 0.0)),
                beta_init_bias=float(checkpoint_config.get("beta_init_bias", -0.5)),
            )
    else:
        adapter = SpectralMemoryAdapter(
            context_dim=int(checkpoint["context_dim"]),
            latent_channels=adapter_config.latent_channels,
            latent_frames=adapter_config.latent_frames,
            bands=adapter_config.bands,
            hidden=adapter_config.hidden,
            rank=adapter_config.rank,
            grid=(adapter_config.grid_h, adapter_config.grid_w),
            beta_min=adapter_config.beta_min,
            beta_max=beta_max,
            band_prior_end=adapter_config.band_prior_end,
            spatial_gains=int(adapter_config.spatial_gains),
        ).to(device)
    adapter.load_state_dict(checkpoint["state_dict"], strict=False)
    adapter.eval()
    log(f"initializer={initializer_type}")

    unique_prototypes = {}
    prototype_segment_keys = {}
    for plan in active:
        prototype = plan["prototype"]
        clip_path = prototype["clip_path"]
        unique_prototypes[clip_path] = prototype
        prototype_segment_keys[clip_path] = plan["result"].get("segment_key")
    fused_cache_paths = {}
    prototype_latents = {}
    prototype_reliabilities = {}
    prototype_variances = {}
    prototype_band_precisions = {}
    for clip_path in unique_prototypes:
        fused_path = os.path.normpath(
            os.path.join(
                memory_root, "fused_clips", fusion_cache_name(clip_path, memory_config)
            )
        )
        fused_cache_paths[clip_path] = fused_path
        if os.path.exists(fused_path):
            with np.load(fused_path) as data:
                latent_np = np.asarray(data["latents"], dtype=np.float32)
                prototype_latents[clip_path] = latent_np
                reliability_np = (
                    np.asarray(data["reliability"], dtype=np.float32)
                    if "reliability" in data.files
                    else np.ones(latent_np.shape[1:], dtype=np.float32)
                )
                prototype_reliabilities[clip_path] = reliability_np
                prototype_variances[clip_path] = (
                    np.asarray(data["variance"], dtype=np.float32)
                    if "variance" in data.files
                    else derive_variance_from_reliability(reliability_np)
                )
                prototype_band_precisions[clip_path] = (
                    np.asarray(data["band_precision"], dtype=np.float32)
                    if "band_precision" in data.files
                    else spectral_precision_summary(
                        latent_np,
                        reliability_np,
                        bands=int(adapter_config.bands),
                    )[0]
                )
    cache_hits = len(prototype_latents)
    task_paths: dict[tuple[str, ...], list[str]] = {}
    for clip_path, prototype in unique_prototypes.items():
        if clip_path in prototype_latents:
            continue
        if prototype.get("frame_paths"):
            key = tuple(prototype["frame_paths"])
            task_paths[key] = list(prototype["frame_paths"])
        segment = memory.get("segments", {}).get(
            prototype_segment_keys.get(clip_path), {}
        )
        for visit in segment.get("structure_visits", []):
            paths = visit.get("frame_paths") or []
            if paths:
                task_paths[tuple(paths)] = list(paths)
    log(
        f"prototype clips encoding check: unique={len(unique_prototypes)} "
        f"cache_hits={cache_hits} clip_tasks={len(task_paths)}"
    )
    encoded_map: dict[tuple[str, ...], np.ndarray] = {}
    if task_paths:
        encoded = encode_clips_batch(
            model.vae,
            list(task_paths.values()),
            size=(args.encode_height, args.encode_width),
            device=args.device,
            workers=args.encode_workers,
            batch_size=16,
        )
        for key, (latents, _) in zip(task_paths.keys(), encoded):
            encoded_map[key] = latents.astype(np.float32)
    for clip_path, prototype in unique_prototypes.items():
        if clip_path in prototype_latents:
            continue
        prototype_key = tuple(prototype.get("frame_paths") or [])
        if prototype_key and prototype_key in encoded_map:
            prototype_latent = encoded_map[prototype_key]
        else:
            prototype_path = os.path.normpath(os.path.join(memory_root, clip_path))
            with np.load(prototype_path) as data:
                prototype_latent = np.asarray(data["latents"], dtype=np.float32)
        segment = memory.get("segments", {}).get(
            prototype_segment_keys.get(clip_path), {}
        )
        visit_latents = []
        qualities = []
        for visit in segment.get("structure_visits", []):
            key = tuple(visit.get("frame_paths") or [])
            if key in encoded_map:
                visit_latents.append(encoded_map[key])
                qualities.append(float(visit.get("quality", 1.0)))
        if visit_latents:
            fused = fuse_prototype_from_visits(
                prototype_latent,
                visit_latents,
                qualities,
                bands=adapter_config.bands,
                structure_bands=int(memory_config.structure_bands),
                structure_weight=float(memory_config.structure_weight),
                band_decay=float(memory_config.structure_band_decay),
                variance_tau=float(memory_config.structure_variance_tau),
                consistency_tau=float(memory_config.structure_consistency_tau),
            )
            latent_value = fused.astype(np.float16)
        else:
            latent_value = prototype_latent.astype(np.float16)
        prototype_latents[clip_path] = latent_value
        reliability_value = prototype_reliabilities.get(
            clip_path, np.ones(latent_value.shape[1:], dtype=np.float32)
        )
        variance_value = derive_variance_from_reliability(reliability_value)
        band_value, _ = spectral_precision_summary(
            latent_value.astype(np.float32),
            reliability_value,
            bands=int(adapter_config.bands),
        )
        prototype_reliabilities.setdefault(
            clip_path, np.asarray(reliability_value, dtype=np.float32)
        )
        prototype_variances[clip_path] = variance_value
        prototype_band_precisions[clip_path] = band_value
        fused_path = fused_cache_paths.get(clip_path)
        if fused_path:
            os.makedirs(os.path.dirname(fused_path), exist_ok=True)
            np.savez(
                fused_path,
                latents=latent_value,
                reliability=np.asarray(reliability_value, dtype=np.float16),
                variance=variance_value.astype(np.float16),
                band_precision=band_value.astype(np.float16),
            )
    log(f"prototype latents ready: {len(prototype_latents)}")

    started = time.time()
    written = len(done)
    handle = open(rows_path, "a", encoding="utf-8")
    batch_size = max(int(args.batch_size), 1)
    stage_times = {"load": 0.0, "encode": 0.0, "rollout": 0.0, "decode": 0.0, "metrics": 0.0}
    for offset in range(0, len(active), batch_size):
        batch = active[offset : offset + batch_size]
        stage_start = time.time()
        all_paths = [path for plan in batch for path in plan["scene"]["paths"]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(32, len(all_paths))) as pool:
            flat_frames = list(pool.map(read_frame, all_paths))
        frames_per_scene = int(memory_config.frames)
        real_frames_list = [
            flat_frames[index * frames_per_scene : (index + 1) * frames_per_scene]
            for index in range(len(batch))
        ]
        stage_times["load"] += time.time() - stage_start
        stage_start = time.time()

        first_images = []
        for real_frames in real_frames_list:
            first_uint8 = torch.from_numpy(real_frames[0]).permute(2, 0, 1).float()
            first_images.append((first_uint8 / 127.5 - 1.0).unsqueeze(1))
        first_video = torch.stack(first_images, dim=0).to(
            device=device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            first_batch = model.vae.single_encode(first_video, device=str(device)).to(
                dtype=torch.bfloat16
            )
        if first_batch.ndim == 4:
            first_batch = first_batch.unsqueeze(0)
        if first_batch.shape[0] != len(batch):
            raise ValueError(
                f"first-frame batch shape {tuple(first_batch.shape)} does not match {len(batch)}"
            )
        stage_times["encode"] += time.time() - stage_start
        stage_start = time.time()
        latent_channels = int(first_batch.shape[1])
        latent_height = int(first_batch.shape[3])
        latent_width = int(first_batch.shape[4])
        latent_shape = (1, latent_channels, 3, latent_height, latent_width)
        memory_tensors = []
        memory_reliabilities = []
        memory_variances = []
        memory_band_precisions = []
        noise_tensors = []
        contexts = []
        retimes = []
        frame_confidences = []
        proprio_rows = []
        for index, (plan, real_frames) in enumerate(zip(batch, real_frames_list)):
            scene = plan["scene"]
            noise = torch.randn(
                latent_shape,
                generator=torch.Generator(device=device).manual_seed(
                    int(args.seed) + int(scene["index"])
                ),
                device=device,
                dtype=torch.float32,
            ).to(dtype=torch.bfloat16)
            latent_np = np.asarray(
                prototype_latents[plan["prototype"]["clip_path"]], dtype=np.float32
            )
            memory_tensor = torch.from_numpy(latent_np).unsqueeze(0).to(
                device=device, dtype=torch.bfloat16
            )
            expected_shape = (
                1,
                latent_channels,
                adapter_config.latent_frames,
                latent_height,
                latent_width,
            )
            if tuple(memory_tensor.shape) != expected_shape:
                raise ValueError(
                    f"prototype latent shape {tuple(memory_tensor.shape)} != {expected_shape}"
                )
            memory_tensors.append(memory_tensor)
            reliability_np = prototype_reliabilities.get(
                plan["prototype"]["clip_path"]
            )
            if bool(args.use_memory_reliability) and reliability_np is not None:
                expected_reliability = (
                    adapter_config.latent_frames,
                    latent_height,
                    latent_width,
                )
                if tuple(reliability_np.shape) != expected_reliability:
                    raise ValueError(
                        f"prototype reliability shape {tuple(reliability_np.shape)} "
                        f"!= {expected_reliability}"
                    )
                memory_reliabilities.append(
                    torch.from_numpy(reliability_np)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                )
            else:
                memory_reliabilities.append(
                    torch.ones(
                        (
                            1,
                            adapter_config.latent_frames,
                            latent_height,
                            latent_width,
                        ),
                        device=device,
                        dtype=torch.float32,
                    )
                )
            variance_np = prototype_variances[
                plan["prototype"]["clip_path"]
            ]
            band_np = prototype_band_precisions[
                plan["prototype"]["clip_path"]
            ]
            memory_variances.append(
                torch.from_numpy(np.asarray(variance_np, dtype=np.float32))
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32)
            )
            memory_band_precisions.append(
                torch.from_numpy(np.asarray(band_np, dtype=np.float32))
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32)
            )
            noise_tensors.append(noise)
            contexts.append(
                torch.tensor(
                    context_vector(plan["result"]["confidence"]),
                    dtype=torch.float32,
                    device=device,
                )
            )
            geometry = plan["result"].get("geometry", {})
            frame_confidences.append(
                torch.tensor(
                    sample_confidence(
                        geometry.get("confidence", []),
                        memory_config.frames,
                        int(memory_tensor.shape[2]),
                    ),
                    dtype=torch.float32,
                    device=device,
                )
            )
            retime = plan["result"].get("retime", [])
            retimes.append(
                torch.tensor(retime, dtype=torch.float32, device=device)
                if retime
                else None
            )
            entry = scene["entry"]
            proprio_rows.append(
                [float(value) for value in entry["ego"][:4]]
                + [int(round(float(value))) for value in entry["cmd"]]
            )
        if not memory_tensors:
            continue
        batch_current = first_batch
        batch_memory = torch.cat(memory_tensors, dim=0)
        batch_noise = torch.cat(noise_tensors, dim=0)
        batch_context = torch.stack(contexts, dim=0)
        batch_conf = torch.stack(frame_confidences, dim=0)
        batch_retime = None
        if all(item is not None for item in retimes):
            batch_retime = torch.stack(retimes, dim=0)
        batch_proprio = torch.tensor(proprio_rows, dtype=torch.float32, device=device)
        batch_reliability = torch.cat(memory_reliabilities, dim=0)
        batch_variance = torch.cat(memory_variances, dim=0)
        batch_band_precision = torch.cat(memory_band_precisions, dim=0)
        context_b, mask_b = model._append_proprio_to_context(
            text_context.expand(len(memory_tensors), -1, -1),
            text_mask.expand(len(memory_tensors), -1),
            batch_proprio,
        )
        with torch.no_grad():
            out = memory_conditioned_rollout(
                model,
                adapter,
                batch_memory,
                batch_current,
                batch_context,
                batch_noise,
                context_b,
                mask_b,
                int(args.steps),
                retime=batch_retime,
                retime_frames=memory_config.frames,
                frame_confidence=batch_conf,
                memory_reliability=(
                    batch_reliability
                    if bool(args.use_memory_reliability)
                    else None
                ),
                memory_variance=batch_variance,
                memory_band_precision=batch_band_precision,
                use_guidance=bool(args.guidance_enabled),
                sigma_stop=float(args.sigma_stop),
            )
            base_latents = None
            if args.paired_base:
                base_latents = denoise_from_state(
                    model,
                    batch_noise.clone(),
                    1.0,
                    int(args.steps),
                    context_b,
                    mask_b,
                    batch_current.to(batch_noise.dtype),
                )
            stage_times["rollout"] += time.time() - stage_start
            stage_start = time.time()
            decoded = model.vae.single_decode(out["latents"], device=str(device))
            decoded_base = (
                model.vae.single_decode(base_latents, device=str(device))
                if base_latents is not None
                else None
            )
        stage_times["decode"] += time.time() - stage_start
        stage_start = time.time()
        guide_metrics = score_decoded(decoded, real_frames_list, lpips_metric)
        base_metrics = (
            score_decoded(decoded_base, real_frames_list, lpips_metric)
            if decoded_base is not None
            else [plan["scene"]["base"] for plan in batch]
        )
        for index in range(len(memory_tensors)):
            plan = batch[index]
            scene = plan["scene"]
            handle.write(
                json.dumps(
                    {
                        "token": scene["token"],
                        "log": scene["log"],
                        "index": scene["index"],
                        "segment_key": plan["result"].get("segment_key"),
                        "visit_count": plan["result"].get("visit_count", 0),
                        "memory_tier": plan["result"].get("memory_tier"),
                        "has_memory": True,
                        "abstain": False,
                        "confidence": plan["result"].get("confidence", {}),
                        "base": base_metrics[index],
                        "guide": guide_metrics[index],
                    }
                )
                + "\n"
            )
        handle.flush()
        stage_times["metrics"] += time.time() - stage_start
        written += len(memory_tensors)
        elapsed = time.time() - started
        log(
            f"scored={written} rollout={len(memory_tensors)} {elapsed:.0f}s "
            f"{len(memory_tensors) / max(time.time() - started, 1e-9) * 60:.1f} scenes/min "
            f"stages={round(stage_times['load'], 2)}/{round(stage_times['encode'], 2)}/"
            f"{round(stage_times['rollout'], 2)}/{round(stage_times['decode'], 2)}/"
            f"{round(stage_times['metrics'], 2)}"
        )
    handle.close()

    with open(rows_path, encoding="utf-8") as handle:
        all_rows = [json.loads(line) for line in handle if line.strip()]
    summary = summarize(all_rows)
    summary["config"] = vars(args)
    save_json(os.path.join(out_dir, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary["full"], indent=1))


if __name__ == "__main__":
    main()
