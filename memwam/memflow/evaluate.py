"""Two-stage full-navtest evaluation of MAC-Flow with frozen SimWAM."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.video_metrics import LpipsMetric, psnr, ssim
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.injection.action_memory import denormalize_action_poses
from memwam.injection.rollout import denoise_from_state
from memwam.memflow.data import (
    load_clip_posterior,
    load_retrieval_sidecar,
    load_route_sidecar,
    retrieval_fields,
    route_fields,
)
from memwam.memflow.dynamic_memory_prefix import DynamicMemoryPrefixEncoder
from memwam.memflow.flow_model import MemoryConditionedFlowPrior
from memwam.memflow.rollout import infer_action_from_state_batch
from memwam.paths import SIMWAM_CHECKPOINT

FRAME_SIZE = (672, 384)  # cv2 (width, height)
FUTURE_FRAMES = tuple(range(1, 9))
ACTION_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")
VIDEO_KEYS = ("psnr", "ssim", "lpips")
RETRIEVAL_KEYS = (
    "action_modes",
    "action_mode_weights",
    "candidate_features",
    "static_features",
    "behavior_features",
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve_path(path: str) -> str:
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(REPO_ROOT, path)


def read_frame(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, FRAME_SIZE, interpolation=cv2.INTER_AREA)


def load_records(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        return list(payload.get("records", []))
    return list(payload)


def load_rows_map(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[str(row["token"])] = row
    return rows


def token_noise(
    seed: int, token: str, shape: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    digest = hashlib.sha256(f"{int(seed)}:{token}".encode("utf-8")).hexdigest()
    value = int(digest[:8], 16)
    generator = torch.Generator(device=device).manual_seed(value)
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)


def build_prior(checkpoint_path: str, device: torch.device):
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = dict(payload.get("config", {}))
    if not config:
        raise ValueError(f"checkpoint {checkpoint_path} has no model config")
    model_class = str(payload.get("model_class", "flow"))
    if model_class in ("coupled", "spectral") and "variance_precision" not in config:
        config["variance_precision"] = False
    if model_class == "coupled":
        from memwam.memflow.coupled_initializer import CoupledMemoryInitializer

        if "use_retrieval_posterior" not in config:
            config["use_retrieval_posterior"] = False
        if "use_mean_head" not in config:
            config["use_mean_head"] = False
        if "use_utility_verifier" not in config:
            config["use_utility_verifier"] = False
        if "use_route_bev" not in config:
            config["use_route_bev"] = False
        if "use_feature_head" not in config:
            config["use_feature_head"] = False
        with torch.device(device):
            model = CoupledMemoryInitializer(**config)
    elif model_class == "spectral":
        from memwam.memflow.spectral_initializer import SpectralMemoryInitializer

        with torch.device(device):
            model = SpectralMemoryInitializer(**config)
    else:
        with torch.device(device):
            model = MemoryConditionedFlowPrior(**config)
    report = model.load_state_dict(payload["state_dict"], strict=False)
    if report.unexpected_keys:
        raise ValueError(
            f"unexpected checkpoint keys for {model_class}: "
            f"{report.unexpected_keys[:8]}"
        )
    return model.to(device).eval()


def pad_vector(values, size: int) -> np.ndarray:
    array = np.asarray(
        [0.0 if value is None else float(value) for value in (values or [])],
        dtype=np.float32,
    ).reshape(-1)
    if array.size == size:
        return array
    output = np.zeros(int(size), dtype=np.float32)
    count = min(int(size), array.size)
    output[:count] = array[:count]
    return output


def prepare_condition(
    records: list[dict],
    current_latents: torch.Tensor,
    prior: MemoryConditionedFlowPrior,
    device: torch.device,
    retrieval: dict | None = None,
    route: dict | None = None,
) -> dict:
    memory_list = []
    reliability_list = []
    variance_list = []
    band_list = []
    retime_list = []
    confidence_list = []
    prior_list = []
    weight_list = []
    quality_list = []
    context_list = []
    proprio_list = []
    retrieval_list = {key: [] for key in RETRIEVAL_KEYS}
    route_list = []
    for record in records:
        memory, reliability, variance, band = load_clip_posterior(
            resolve_path(record["memory_latent"]), bands=prior.bands
        )
        if memory.shape != (
            prior.latent_channels,
            prior.latent_frames,
            prior.latent_height,
            prior.latent_width,
        ):
            raise ValueError(
                f"memory shape {memory.shape} incompatible with prior config"
            )
        memory_list.append(memory.astype(np.float32))
        reliability_list.append(reliability.astype(np.float32))
        variance_list.append(variance.astype(np.float32))
        band_list.append(band.astype(np.float32))
        retime_list.append(pad_vector(record.get("retime"), 9))
        confidence_list.append(
            pad_vector(record.get("frame_confidence"), prior.latent_frames)
        )
        prior_list.append(
            np.asarray(record["action_prior_norm"], dtype=np.float32).reshape(
                prior.action_horizon, prior.action_dim
            )
        )
        weight_list.append(
            pad_vector(record.get("action_prior_weights"), prior.action_horizon)
        )
        quality_list.append(float(record.get("action_quality", 1.0)))
        context_list.append(pad_vector(record.get("context"), prior.context_dim))
        proprio_list.append(pad_vector(record.get("proprio"), prior.proprio_dim))
        if retrieval:
            fields = retrieval_fields(retrieval, str(record.get("token", "")))
            for key in RETRIEVAL_KEYS:
                retrieval_list[key].append(fields[key].numpy())
        if route:
            route_list.append(
                route_fields(route, str(record.get("token", "")))["route_bev"].numpy()
            )

    def tensor(values):
        return torch.from_numpy(np.stack(values, axis=0)).to(device=device)

    condition = {
        "memory_latent": tensor(memory_list),
        "current_latent": current_latents.to(device=device, dtype=torch.float32),
        "memory_reliability": tensor(reliability_list),
        "memory_variance": tensor(variance_list),
        "memory_band_precision": tensor(band_list),
        "retime": tensor(retime_list),
        "frame_confidence": tensor(confidence_list),
        "action_prior_norm": tensor(prior_list),
        "action_prior_weights": tensor(weight_list),
        "action_quality": torch.tensor(quality_list, device=device, dtype=torch.float32),
        "context": tensor(context_list),
        "proprio": tensor(proprio_list),
    }
    if retrieval:
        for key in RETRIEVAL_KEYS:
            condition[key] = tensor(retrieval_list[key])
    if route:
        condition["route_bev"] = tensor(route_list)
    return condition


def sample_prior_batch(
    prior: MemoryConditionedFlowPrior,
    condition: dict,
    tokens: list[str],
    args,
    device: torch.device,
    handoff_t: float,
) -> dict[str, torch.Tensor]:
    batch = len(tokens)
    video_shape = (
        prior.latent_channels,
        prior.latent_frames,
        prior.latent_height,
        prior.latent_width,
    )
    action_shape = (prior.action_horizon, prior.action_dim)
    video_noise = torch.stack(
        [token_noise(args.seed, token, video_shape, device) for token in tokens],
        dim=0,
    )
    action_noise = torch.stack(
        [token_noise(args.seed + 100003, token, action_shape, device) for token in tokens],
        dim=0,
    )
    retrieval_kwargs = {}
    if getattr(prior, "use_retrieval_posterior", False):
        for key in RETRIEVAL_KEYS:
            if key in condition:
                retrieval_kwargs[key] = condition[key]
    if getattr(prior, "use_route_bev", False) and "route_bev" in condition:
        retrieval_kwargs["route_bev"] = condition["route_bev"]
    with torch.no_grad():
        with torch.autocast(
            device_type="cuda" if str(device).startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=str(device).startswith("cuda"),
        ):
            result = prior.sample(
                memory_latent=condition["memory_latent"],
                current_latent=condition["current_latent"],
                steps=int(args.prior_steps),
                handoff_t=float(handoff_t),
                cfg_scale=float(args.cfg_scale),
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
                video_noise=video_noise,
                action_noise=action_noise,
                **retrieval_kwargs,
            )
    return {
        "video_latent": result["video_latent"].float(),
        "action_latent": result["action_latent"].float(),
    }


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
                np.transpose(sample_frames[:, frame], (1, 2, 0))
                for frame in range(sample_frames.shape[1])
            ]
        else:
            frames = [
                np.transpose(sample_frames[frame], (1, 2, 0))
                for frame in range(sample_frames.shape[0])
            ]
        all_generated.append(frames)
    ssim_jobs = []
    for index in range(len(all_generated)):
        for frame in FUTURE_FRAMES:
            ssim_jobs.append((all_generated[index][frame], real_frames_list[index][frame]))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(32, len(ssim_jobs) or 1)
    ) as pool:
        ssim_flat = list(pool.map(lambda pair: ssim(pair[0], pair[1]), ssim_jobs))
    lpips_generated = []
    lpips_real = []
    for index in range(len(all_generated)):
        for frame in FUTURE_FRAMES:
            lpips_generated.append(all_generated[index][frame])
            lpips_real.append(real_frames_list[index][frame])
    lpips_flat = lpips_metric.per_frame(lpips_generated, lpips_real)
    frames_per_scene = len(FUTURE_FRAMES)
    results = []
    for index in range(len(all_generated)):
        frames = all_generated[index]
        real_frames = real_frames_list[index]
        psnr_values = [psnr(frames[frame], real_frames[frame]) for frame in FUTURE_FRAMES]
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


def load_action_prior_override(path: str, field: str = "prior_norm"):
    data = np.load(path, allow_pickle=True)
    tokens = [str(token) for token in data["tokens"].tolist()]
    values = np.asarray(data[field], dtype=np.float32)
    prior_map = {token: values[index] for index, token in enumerate(tokens)}
    weight_map = {}
    if "prior_weights" in data:
        weights = np.asarray(data["prior_weights"], dtype=np.float32)
        weight_map = {token: weights[index] for index, token in enumerate(tokens)}
    return prior_map, weight_map


def run_action_stage(
    args,
    records: list[dict],
    out_dir: str,
    prior,
    simwam,
    text_context,
    text_mask,
    device: torch.device,
    retrieval: dict | None = None,
    route: dict | None = None,
) -> None:
    pred_dir = os.path.join(out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    pending = [
        record
        for record in records
        if not os.path.isfile(os.path.join(pred_dir, f"{record['token']}.npy"))
    ]
    log(f"action stage pending={len(pending)}/{len(records)}")
    if not pending:
        return
    init_mode = str(getattr(args, "action_init_mode", "spectral"))
    override_map = {}
    if init_mode == "pattern":
        override_map, _ = load_action_prior_override(
            resolve_path(args.action_prior_path),
            str(getattr(args, "action_prior_field", "prior_norm")),
        )
    memory_adapter = None
    memory_candidates = None
    memory_candidate_index = None
    if init_mode == "memory_prefix":
        if not args.memory_prefix_checkpoint or not args.memory_prefix_candidates:
            raise ValueError(
                "memory_prefix mode requires checkpoint and candidate paths"
            )
        memory_adapter = DynamicMemoryPrefixEncoder.load(
            resolve_path(args.memory_prefix_checkpoint), device
        )
        payload = np.load(
            resolve_path(args.memory_prefix_candidates), allow_pickle=True
        )
        memory_candidate_index = {
            str(token): index
            for index, token in enumerate(payload["tokens"].tolist())
        }
        memory_candidates = {
            key: np.asarray(payload[key])
            for key in (
                "query_context",
                "query_history",
                "query_anchor",
                "cand_context",
                "cand_history",
                "cand_residual",
                "cand_scores",
                "cand_valid",
            )
        }
    batch_size = max(int(args.batch_size), 1)
    started = time.time()
    written = 0
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset : offset + batch_size]
        paths = [record["paths"][0] for record in batch]
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(32, len(paths))
        ) as pool:
            images = list(pool.map(read_frame, paths))
        image_tensor = torch.stack(
            [
                torch.from_numpy(image).permute(2, 0, 1).float() / 127.5 - 1.0
                for image in images
            ],
            dim=0,
        ).to(device=device, dtype=torch.bfloat16)
        tokens = [str(record["token"]) for record in batch]
        handoff = float(args.action_handoff_t)
        extra_context_tokens = None
        extra_context_mask = None
        if init_mode == "spectral":
            with torch.no_grad():
                first_latent = simwam.vae.single_encode(
                    image_tensor.unsqueeze(2), device=str(device)
                ).to(device=device, dtype=torch.bfloat16)
            if first_latent.ndim == 4:
                first_latent = first_latent.unsqueeze(0)
            condition = prepare_condition(
                batch, first_latent, prior, device, retrieval=retrieval, route=route
            )
            sampled = sample_prior_batch(
                prior,
                condition,
                tokens,
                args,
                device,
                handoff_t=handoff,
            )
            action_state = sampled["action_latent"].to(
                device=device, dtype=torch.bfloat16
            )
            proprios = condition["proprio"]
        else:
            proprio_values = np.stack(
                [pad_vector(record.get("proprio"), 8) for record in batch], axis=0
            )
            proprios = torch.from_numpy(proprio_values).to(device=device)
            noise = torch.stack(
                [
                    token_noise(
                        args.seed + 100003, token, (8, 3), device
                    ).float()
                    for token in tokens
                ],
                dim=0,
            )
            if init_mode in ("noise", "memory_prefix"):
                action_state = noise
                handoff = 1.0
                if init_mode == "memory_prefix":
                    rows = np.asarray(
                        [memory_candidate_index[token] for token in tokens],
                        dtype=np.int64,
                    )
                    with torch.no_grad():
                        tokens_out, tokens_mask = memory_adapter(
                            torch.from_numpy(
                                memory_candidates["query_context"][rows]
                            ).to(device),
                            torch.from_numpy(
                                memory_candidates["query_history"][rows]
                            ).to(device),
                            torch.from_numpy(
                                memory_candidates["query_anchor"][rows]
                            ).to(device),
                            torch.from_numpy(
                                memory_candidates["cand_context"][rows]
                            ).to(device),
                            torch.from_numpy(
                                memory_candidates["cand_history"][rows]
                            ).to(device),
                            torch.from_numpy(
                                memory_candidates["cand_residual"][rows]
                            ).to(device),
                            torch.from_numpy(
                                memory_candidates["cand_scores"][rows]
                            ).to(device),
                            torch.from_numpy(
                                memory_candidates["cand_valid"][rows]
                            ).to(device),
                        )
                    extra_context_tokens = tokens_out.to(
                        dtype=torch.bfloat16
                    )
                    extra_context_mask = tokens_mask
            else:
                if init_mode == "pattern":
                    prior_norm = np.stack(
                        [
                            override_map[token].reshape(8, 3)
                            for token in tokens
                        ],
                        axis=0,
                    )
                else:
                    prior_norm = np.stack(
                        [
                            np.asarray(
                                record["action_prior_norm"], dtype=np.float32
                            ).reshape(8, 3)
                            for record in batch
                        ],
                        axis=0,
                    )
                prior_tensor = torch.from_numpy(prior_norm).to(device=device)
                action_state = (1.0 - handoff) * prior_tensor + handoff * noise
            action_state = action_state.to(dtype=torch.bfloat16)
        with torch.no_grad():
            outputs = infer_action_from_state_batch(
                simwam,
                input_images=image_tensor,
                contexts=text_context.expand(len(batch), -1, -1),
                context_masks=text_mask.expand(len(batch), -1),
                proprios=proprios,
                action_state=action_state,
                start_sigma=handoff,
                num_inference_steps=int(args.action_steps),
                tiled=False,
                extra_context_tokens=extra_context_tokens,
                extra_context_mask=extra_context_mask,
            )
        for token, action in zip(tokens, outputs.numpy()):
            physical = denormalize_action_poses(action).astype(np.float32)
            target = os.path.join(pred_dir, f"{token}.npy")
            temp = target + f".tmp{os.getpid()}.npy"
            np.save(temp, physical)
            os.replace(temp, target)
            written += 1
        if (offset // batch_size + 1) % int(args.log_every) == 0 or (
            offset + len(batch) >= len(pending)
        ):
            elapsed = time.time() - started
            rate = written / max(elapsed, 1e-9) * 60.0
            log(
                f"action written={written}/{len(pending)} elapsed={elapsed:.0f}s "
                f"rate={rate:.1f} scenes/min"
            )
    log(f"action stage done written={written} elapsed={time.time() - started:.0f}s")


def run_video_stage(
    args,
    records: list[dict],
    out_dir: str,
    prior,
    simwam,
    text_context,
    text_mask,
    base_video_rows: dict[str, dict],
    device: torch.device,
    retrieval: dict | None = None,
    route: dict | None = None,
) -> None:
    rows_path = os.path.join(out_dir, "video_rows.jsonl")
    done = set()
    if os.path.isfile(rows_path):
        with open(rows_path, "r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(str(json.loads(line)["token"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    pending = [record for record in records if str(record["token"]) not in done]
    log(f"video stage pending={len(pending)}/{len(records)}")
    if not pending:
        return
    lpips_metric = LpipsMetric(net=args.lpips_net, device=str(device))
    batch_size = max(int(args.batch_size), 1)
    frames_per_scene = 9
    started = time.time()
    written = 0
    handle = open(rows_path, "a", encoding="utf-8")
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset : offset + batch_size]
        all_paths = [path for record in batch for path in record["paths"]]
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(32, len(all_paths))
        ) as pool:
            flat_frames = list(pool.map(read_frame, all_paths))
        real_frames_list = [
            flat_frames[index * frames_per_scene : (index + 1) * frames_per_scene]
            for index in range(len(batch))
        ]
        first_images = []
        for real_frames in real_frames_list:
            first_uint8 = torch.from_numpy(real_frames[0]).permute(2, 0, 1).float()
            first_images.append((first_uint8 / 127.5 - 1.0).unsqueeze(1))
        first_video = torch.stack(first_images, dim=0).to(
            device=device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            first_latent = simwam.vae.single_encode(
                first_video, device=str(device)
            ).to(device=device, dtype=torch.bfloat16)
        if first_latent.ndim == 4:
            first_latent = first_latent.unsqueeze(0)
        if first_latent.shape[0] != len(batch):
            raise ValueError(
                f"first-frame batch {tuple(first_latent.shape)} != {len(batch)}"
            )
        condition = prepare_condition(
            batch, first_latent, prior, device, retrieval=retrieval, route=route
        )
        tokens = [str(record["token"]) for record in batch]
        sampled = sample_prior_batch(
            prior,
            condition,
            tokens,
            args,
            device,
            handoff_t=float(args.video_handoff_t),
        )
        context_b, mask_b = simwam._append_proprio_to_context(
            text_context.expand(len(batch), -1, -1),
            text_mask.expand(len(batch), -1),
            condition["proprio"],
        )
        with torch.no_grad():
            video_state = sampled["video_latent"].to(
                device=device, dtype=first_latent.dtype
            )
            latents = denoise_from_state(
                simwam,
                video_state,
                float(args.video_handoff_t),
                int(args.video_steps),
                context_b,
                mask_b,
                first_latent,
            )
            decoded = simwam.vae.single_decode(latents, device=str(device))
        guide_metrics = score_decoded(decoded, real_frames_list, lpips_metric)
        for index, record in enumerate(batch):
            token = str(record["token"])
            base_entry = base_video_rows.get(token)
            if base_entry is None or "base" not in base_entry:
                raise KeyError(f"baseline video row missing for token {token}")
            handle.write(
                json.dumps(
                    {
                        "token": token,
                        "log": record["log"],
                        "has_memory": True,
                        "base": base_entry["base"],
                        "guide": guide_metrics[index],
                    }
                )
                + "\n"
            )
            written += 1
        handle.flush()
        if (offset // batch_size + 1) % int(args.log_every) == 0 or (
            offset + len(batch) >= len(pending)
        ):
            elapsed = time.time() - started
            rate = written / max(elapsed, 1e-9) * 60.0
            log(
                f"video written={written}/{len(pending)} elapsed={elapsed:.0f}s "
                f"rate={rate:.1f} scenes/min"
            )
    handle.close()
    log(f"video stage done written={written} elapsed={time.time() - started:.0f}s")


def paired_block(rows: list[dict], metric: str) -> dict:
    deltas = []
    for row in rows:
        base = float(row["base"][metric])
        guide = float(row["guide"][metric])
        deltas.append(guide - base)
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


def summarize_video(
    active_rows: list[dict], base_video_rows: dict[str, dict]
) -> dict:
    active_map = {str(row["token"]): row for row in active_rows}
    full_rows = []
    for token, base_entry in base_video_rows.items():
        base = base_entry.get("base", base_entry)
        guide_row = active_map.get(token)
        guide = guide_row["guide"] if guide_row is not None else base
        full_rows.append(
            {
                "token": token,
                "has_memory": guide_row is not None,
                "base": base,
                "guide": guide,
            }
        )
    memory_rows = [row for row in full_rows if row["has_memory"]]

    def means(subset: list[dict], key: str) -> dict:
        if not subset:
            return {}
        return {
            metric: round(
                float(np.mean([float(row[key][metric]) for row in subset])), 5
            )
            for metric in VIDEO_KEYS
        }

    def per_frame(subset: list[dict]) -> dict:
        if not subset:
            return {}
        output = {}
        for metric in VIDEO_KEYS:
            base_values = np.asarray(
                [row["base"][f"{metric}_frames"] for row in subset], dtype=np.float64
            )
            guide_values = np.asarray(
                [row["guide"][f"{metric}_frames"] for row in subset], dtype=np.float64
            )
            output[metric] = {
                "base": base_values.mean(axis=0).round(5).tolist(),
                "guide": guide_values.mean(axis=0).round(5).tolist(),
                "delta": (guide_values.mean(axis=0) - base_values.mean(axis=0))
                .round(5)
                .tolist(),
            }
        return output

    return {
        "n_scored": len(full_rows),
        "n_memory": len(memory_rows),
        "n_no_memory": len(full_rows) - len(memory_rows),
        "full": {
            "n": len(full_rows),
            "base": means(full_rows, "base"),
            "guide": means(full_rows, "guide"),
            "paired": {metric: paired_block(full_rows, metric) for metric in VIDEO_KEYS},
        },
        "memory_subset": {
            "n": len(memory_rows),
            "base": means(memory_rows, "base"),
            "guide": means(memory_rows, "guide"),
            "paired": {
                metric: paired_block(memory_rows, metric) for metric in VIDEO_KEYS
            },
            "per_frame": per_frame(memory_rows),
        },
    }


def link_baseline_actions(
    base_dir: str, pred_dir: str, active_tokens: set[str]
) -> int:
    os.makedirs(pred_dir, exist_ok=True)
    linked = 0
    for name in sorted(os.listdir(base_dir)):
        if not name.endswith(".npy"):
            continue
        token = name[:-4]
        if token in active_tokens:
            continue
        target = os.path.join(pred_dir, name)
        if os.path.exists(target):
            continue
        source = os.path.join(base_dir, name)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        linked += 1
    return linked


def paired_metrics(
    new_rows: list[dict], base_rows: list[dict], keys: tuple[str, ...]
) -> dict:
    output = {}
    for key in keys:
        deltas = np.asarray(
            [float(row[key]) - float(base[key]) for row, base in zip(new_rows, base_rows)],
            dtype=np.float64,
        )
        output[key] = {
            "new": round(float(np.mean([float(row[key]) for row in new_rows])), 5),
            "base": round(float(np.mean([float(row[key]) for row in base_rows])), 5),
            "delta": round(float(deltas.mean()), 6),
            "se": round(float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6)
            if len(deltas) > 1
            else 0.0,
            "wins": int((deltas > 1e-9).sum()),
            "losses": int((deltas < -1e-9).sum()),
        }
    return output


def finalize_action(
    args,
    records: list[dict],
    out_dir: str,
    baseline_actions: str,
    base_action_rows: dict[str, dict],
) -> dict:
    pred_dir = os.path.join(out_dir, "pred_actions")
    active_tokens = {str(record["token"]) for record in records}
    missing = [
        token
        for token in active_tokens
        if not os.path.isfile(os.path.join(pred_dir, f"{token}.npy"))
    ]
    linked = 0
    if bool(args.link_baseline):
        linked = link_baseline_actions(baseline_actions, pred_dir, active_tokens)
    log(
        f"action finalize active={len(active_tokens)} "
        f"linked_baseline={linked} missing={len(missing)}"
    )
    if missing:
        return {"status": "incomplete", "missing": len(missing)}
    scored_path = os.path.join(out_dir, "rows.jsonl")
    summary_path = os.path.join(out_dir, "summary_pdm.json")
    need_score = True
    if os.path.isfile(summary_path) and os.path.isfile(scored_path):
        with open(scored_path, "r", encoding="utf-8") as handle:
            scored_count = sum(1 for line in handle if line.strip())
        if scored_count >= len(base_action_rows):
            need_score = False
    if bool(args.score_action) and need_score:
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        command = [
            sys.executable,
            os.path.join(REPO_ROOT, "scripts", "score_official_pdm.py"),
            "--eval-dir",
            out_dir,
            "--out",
            out_dir,
            "--workers",
            str(int(args.score_workers)),
            "--batch",
            str(int(args.score_batch)),
        ]
        log("running official PDMS scorer")
        subprocess.run(command, check=True, cwd=REPO_ROOT, env=env)
    if not os.path.isfile(scored_path):
        return {"status": "unscored", "active": len(active_tokens)}
    scored_rows = load_rows_map(scored_path)
    common = [
        token
        for token in active_tokens
        if token in scored_rows and token in base_action_rows
    ]
    new_active = [scored_rows[token] for token in common]
    base_active = [base_action_rows[token] for token in common]
    full_new = list(scored_rows.values())
    full_base = [
        base_action_rows[token]
        for token in scored_rows
        if token in base_action_rows
    ]
    with open(summary_path, "r", encoding="utf-8") as handle:
        pdm = json.load(handle)
    return {
        "status": "complete",
        "official_tokens": int(pdm.get("official_tokens", len(full_new))),
        "predictions": int(pdm.get("predictions", len(full_new))),
        "scored": int(pdm.get("scored", len(full_new))),
        "failed": int(pdm.get("failed", 0)),
        "full": {
            "n": len(full_new),
            "metrics": {
                key: round(float(pdm.get(key, 0.0)), 5) for key in ACTION_KEYS
            },
            "paired": paired_metrics(full_new, full_base, ACTION_KEYS),
        },
        "active_subset": {
            "n": len(common),
            "paired": paired_metrics(new_active, base_active, ACTION_KEYS),
        },
    }


def finalize(
    args,
    records: list[dict],
    out_dir: str,
    base_video_rows: dict[str, dict],
    base_action_rows: dict[str, dict],
) -> dict:
    summary = {"config": vars(args)}
    video_path = os.path.join(out_dir, "video_rows.jsonl")
    if os.path.isfile(video_path):
        with open(video_path, "r", encoding="utf-8") as handle:
            active_rows = [
                json.loads(line) for line in handle if line.strip()
            ]
        video_summary = summarize_video(active_rows, base_video_rows)
        save_json(
            os.path.join(out_dir, "video_summary.json"),
            video_summary,
            config=vars(args),
        )
        summary["video"] = video_summary
    active_tokens = {str(record["token"]) for record in records}
    pred_dir = os.path.join(out_dir, "pred_actions")
    if any(
        os.path.isfile(os.path.join(pred_dir, f"{token}.npy"))
        for token in active_tokens
    ):
        action_summary = finalize_action(
            args,
            records,
            out_dir,
            resolve_path(args.baseline_actions),
            base_action_rows,
        )
        save_json(
            os.path.join(out_dir, "action_summary.json"),
            action_summary,
            config=vars(args),
        )
        summary["action"] = action_summary
    save_json(os.path.join(out_dir, "summary.json"), summary, config=vars(args))
    log(
        "finalize complete "
        f"video={'video' in summary} action={summary.get('action', {}).get('status', 'none')}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--checkpoint", default="outputs/memflow/train_joint/checkpoint_best.pt"
    )
    parser.add_argument("--records", default="outputs/memflow/navtest_records.json")
    parser.add_argument(
        "--baseline-video-rows", default="outputs/baseline/navtest_video/rows.jsonl"
    )
    parser.add_argument(
        "--baseline-action-rows", default="outputs/baseline/navtest_action/rows.jsonl"
    )
    parser.add_argument(
        "--baseline-actions", default="outputs/official_eval/navtest/pred_actions"
    )
    parser.add_argument("--simwam-checkpoint", default="")
    parser.add_argument("--out", default="outputs/evaluation/navtest_memflow")
    parser.add_argument(
        "--stage", choices=("both", "action", "video", "finalize"), default="both"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prior-steps", type=int, default=4)
    parser.add_argument("--handoff-t", type=float, default=0.5)
    parser.add_argument("--video-handoff-t", type=float, default=-1.0)
    parser.add_argument("--action-handoff-t", type=float, default=-1.0)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--video-steps", type=int, default=4)
    parser.add_argument("--action-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retrieval-sidecar", default="")
    parser.add_argument("--route-sidecar", default="")
    parser.add_argument(
        "--action-init-mode",
        choices=("spectral", "heuristic", "pattern", "noise", "memory_prefix"),
        default="spectral",
    )
    parser.add_argument("--action-prior-path", default="")
    parser.add_argument("--action-prior-field", default="prior_norm")
    parser.add_argument("--memory-prefix-checkpoint", default="")
    parser.add_argument("--memory-prefix-candidates", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--link-baseline", type=int, default=1)
    parser.add_argument("--score-action", type=int, default=1)
    parser.add_argument("--score-workers", type=int, default=10)
    parser.add_argument("--score-batch", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "checkpoint",
        "records",
        "baseline_video_rows",
        "baseline_action_rows",
        "baseline_actions",
        "simwam_checkpoint",
        "out",
        "retrieval_sidecar",
        "route_sidecar",
        "action_prior_path",
        "memory_prefix_checkpoint",
        "memory_prefix_candidates",
    ):
        value = getattr(args, name)
        if value:
            setattr(args, name, resolve_path(value))
    if not args.simwam_checkpoint:
        args.simwam_checkpoint = SIMWAM_CHECKPOINT
    if float(args.video_handoff_t) < 0.0:
        args.video_handoff_t = float(args.handoff_t)
    if float(args.action_handoff_t) < 0.0:
        args.action_handoff_t = float(args.handoff_t)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)
    records = load_records(args.records)
    if int(args.stride) > 1:
        records = records[:: int(args.stride)]
    if int(args.limit) > 0:
        records = records[: int(args.limit)]
    base_video_rows = load_rows_map(args.baseline_video_rows)
    base_action_rows = load_rows_map(args.baseline_action_rows)
    retrieval = load_retrieval_sidecar(args.retrieval_sidecar)
    route = load_route_sidecar(args.route_sidecar)
    log(
        f"stage={args.stage} records={len(records)} "
        f"baseline_video={len(base_video_rows)} baseline_action={len(base_action_rows)} "
        f"retrieval_tokens={len(retrieval.get('index', {}))} "
        f"route_tokens={len(route.get('index', {}))}"
    )

    if args.stage in ("both", "action", "video"):
        need_prior = args.stage in ("both", "video") or args.action_init_mode == "spectral"
        if args.action_init_mode == "pattern" and not args.action_prior_path:
            raise ValueError("--action-prior-path is required for pattern mode")
        if args.action_init_mode == "memory_prefix" and (
            not args.memory_prefix_checkpoint
            or not args.memory_prefix_candidates
        ):
            raise ValueError(
                "memory_prefix mode requires checkpoint and candidate paths"
            )
        prior = build_prior(args.checkpoint, device) if need_prior else None
        host = SimWAMHost(
            SimWAMHostConfig(
                checkpoint=args.simwam_checkpoint, load_text_encoder=False
            )
        ).load()
        simwam = host._model
        text_context, text_mask = load_cached_context(
            DEFAULT_PROMPT, device=str(device)
        )
        text_context = text_context[None]
        text_mask = text_mask[None]
        if args.stage in ("both", "action"):
            run_action_stage(
                args,
                records,
                out_dir,
                prior,
                simwam,
                text_context,
                text_mask,
                device,
                retrieval=retrieval,
                route=route,
            )
        if args.stage in ("both", "video"):
            run_video_stage(
                args,
                records,
                out_dir,
                prior,
                simwam,
                text_context,
                text_mask,
                base_video_rows,
                device,
                retrieval=retrieval,
                route=route,
            )
        del prior, host, simwam
        torch.cuda.empty_cache()

    finalize(
        args,
        records,
        out_dir,
        base_video_rows,
        base_action_rows,
    )


if __name__ == "__main__":
    main()
