"""Full-split navtest video comparison: base rollout vs memory-gated rollout.

Every official navtest scene (12,146) is rolled out with the frozen model from a
shared noise sample twice: once as the base model (``base@4``) and, when the
scene has a remembered visit, once with the memory prior delivered by the shared
operator (``guide@4``, ``lowpass4`` clip + the trained ``PolicyGate`` strength
and correction).
Scenes without a memory fall back to the base output by construction; they are
still rolled out so the 12,146 aggregate is a genuine full-split number.

Pairs come from ``schema_pairs_test_mem-trainval_full.json``: the schema-pair
retrieval rule used to train and evaluate the gate (one memory visit per place)
extended to every navtest scene with a memory.  Each generated clip is decoded
to 9 frames and compared with the real 9-frame future clip (resized to 384x672)
on the 8 future frames (t = 1..8, frame 0 is the shared conditioning frame)
using PSNR, SSIM (skimage, as in ``dcrm.eval.video_metrics``) and LPIPS (AlexNet,
reference implementation).  Rows are appended to ``rows.jsonl`` so an
interrupted run resumes.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import queue
import threading
import time

import cv2
import numpy as np
import torch

from dcrm.data.navtest import navtest_log_names, token_to_log
from dcrm.eval.video_metrics import LpipsMetric, psnr, ssim
from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.host import DEFAULT_PROMPT, SimWAMHost, SimWAMHostConfig, load_cached_context
from dcrm.paths import (
    NAVSIM_DATA_ROOT,
    RFWM_DATA,
    RFWM_RESULTS,
    SIMWAM_CHECKPOINT,
    SIMWAM_ROOT,
    clip_index_path,
)
from dcrm.rfwm.injection.appearance import prepare_memory
from dcrm.rfwm.injection.delivery import denoise_with_memory
from dcrm.rfwm.injection.features import FEATURE_NAMES
from dcrm.rfwm.injection.policy import policy_gate_from_checkpoint
from dcrm.rollout.video import denoise_video

METRICS = ("psnr", "ssim", "lpips")
HIGHER_IS_BETTER = {"psnr": True, "ssim": True, "lpips": False}
FRAME_SIZE = (672, 384)  # cv2 (width, height)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_frame(path: str) -> np.ndarray:
    """Decode one RGB frame and resize it to the model resolution (uint8)."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, FRAME_SIZE, interpolation=cv2.INTER_AREA)


def ssim_pair(pair: tuple[np.ndarray, np.ndarray]) -> float:
    return ssim(pair[0], pair[1])


def metric_block(
    psnr_values: list[float],
    ssim_values: list[float],
    lpips_values: list[float],
) -> dict:
    return {
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "lpips": float(np.mean(lpips_values)),
        "psnr_frames": [float(value) for value in psnr_values],
        "ssim_frames": [float(value) for value in ssim_values],
        "lpips_frames": [float(value) for value in lpips_values],
    }


def official_tokens() -> list[str]:
    cfg = os.path.join(SIMWAM_ROOT, "navsim", "navsim", "planning", "script", "config")
    scene_filter = os.path.join(
        cfg, "common", "train_test_split", "scene_filter", "navtest.yaml"
    )
    split_config = os.path.join(cfg, "training", "default_train_val_test_log_split.yaml")
    logs = navtest_log_names(split_config, "test_logs", scene_filter)
    mapping = token_to_log(
        os.path.join(NAVSIM_DATA_ROOT, "navsim_logs", "test"),
        logs,
        scene_filter,
    )
    return list(mapping)


def load_memory_clips(paths: list[str]) -> dict[str, np.ndarray]:
    def load_one(path: str):
        with np.load(path) as data:
            return path, np.asarray(data["latents"], dtype=np.float16)

    clips = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        for path, latent in pool.map(load_one, paths):
            clips[path] = latent
    return clips


def bootstrap_ci(deltas: np.ndarray, seed: int = 0, draws: int = 1000) -> list[float]:
    rng = np.random.default_rng(seed)
    count = len(deltas)
    means = [
        float(deltas[rng.integers(0, count, count)].mean()) for _ in range(draws)
    ]
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def paired_stats(rows: list[dict], metric: str) -> dict:
    deltas = []
    for row in rows:
        base = row["base"][metric]
        guided = row["guide"][metric] if row["has_memory"] else base
        deltas.append(guided - base)
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.size == 0:
        return {}
    higher = HIGHER_IS_BETTER[metric]
    wins = int((deltas > 0).sum()) if higher else int((deltas < 0).sum())
    losses = int((deltas < 0).sum()) if higher else int((deltas > 0).sum())
    return {
        "delta": round(float(deltas.mean()), 6),
        "se": round(float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 6)
        if len(deltas) > 1
        else 0.0,
        "ci95": bootstrap_ci(deltas),
        "wins": wins,
        "losses": losses,
        "ties": int(len(deltas) - wins - losses),
    }


def summarize(rows: list[dict]) -> dict:
    memory_rows = [row for row in rows if row["has_memory"]]
    clean_rows = [row for row in rows if not row["has_memory"]]

    def block(rows_: list[dict], condition: str) -> dict:
        result = {}
        for metric in METRICS:
            values = []
            for row in rows_:
                if condition == "guide" and row["has_memory"]:
                    values.append(row["guide"][metric])
                else:
                    values.append(row["base"][metric])
            result[metric] = round(float(np.mean(values)), 5) if values else None
        return result

    def per_frame_means(rows_: list[dict]) -> dict:
        result = {}
        for metric in METRICS:
            base_frames = np.asarray(
                [row["base"][f"{metric}_frames"] for row in rows_], dtype=np.float64
            )
            guide_frames = np.asarray(
                [
                    (row["guide"] if row["has_memory"] else row["base"])[
                        f"{metric}_frames"
                    ]
                    for row in rows_
                ],
                dtype=np.float64,
            )
            if base_frames.size:
                result[metric] = {
                    "base": [round(float(v), 5) for v in base_frames.mean(axis=0)],
                    "guide": [round(float(v), 5) for v in guide_frames.mean(axis=0)],
                    "delta": [
                        round(float(v), 6)
                        for v in (guide_frames - base_frames).mean(axis=0)
                    ],
                }
        return result

    def subset(rows_: list[dict]) -> dict:
        return {
            "n": len(rows_),
            "base": block(rows_, "base"),
            "guide": block(rows_, "guide"),
            "paired": {metric: paired_stats(rows_, metric) for metric in METRICS},
            "per_frame": per_frame_means(rows_),
        }

    strengths = [row["strength"] for row in memory_rows if row["strength"] is not None]
    return {
        "n_scored": len(rows),
        "n_memory": len(memory_rows),
        "n_no_memory": len(clean_rows),
        "full": subset(rows),
        "memory_subset": subset(memory_rows),
        "gate": {
            "strength_mean": round(float(np.mean(strengths)), 5) if strengths else None,
            "strength_std": round(float(np.std(strengths)), 5) if strengths else None,
            "strength_min": round(float(np.min(strengths)), 5) if strengths else None,
            "strength_max": round(float(np.max(strengths)), 5) if strengths else None,
        },
    }


def write_summary(args, rows_path: str) -> dict:
    with open(rows_path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    summary = {
        "eval_dir": args.out,
        "protocol": {
            "conditions": [f"base@{args.steps}", f"guide@{args.steps}"],
            "steps": args.steps,
            "seed": args.seed,
            "memory_appearance": args.memory_appearance,
            "memory_selection": (
                "schema-pair rule (trainval visit whose clip signature is closest "
                "to the place mean among up to six visits) from "
                "schema_pairs_test_mem-trainval_full.json"
            ),
            "gate_checkpoint": args.checkpoint,
            "guide_schedule": args.guide_schedule,
            "sigma_stop": args.sigma_stop,
            "delta": "gate correction applied in the shared delivery operator",
            "metrics": (
                "PSNR / SSIM (skimage) / LPIPS (AlexNet v0.1) on decoded frames "
                "t=1..8 of the 9-frame future clip"
            ),
        },
        **summarize(rows),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pairs",
        default=os.path.join(RFWM_DATA, "schema_pairs_test_mem-trainval_full.json"),
    )
    parser.add_argument("--index", default=clip_index_path("test"))
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(RFWM_RESULTS, "schema_gate", "train_policy", "gate.pt"),
    )
    parser.add_argument(
        "--out", default=os.path.join(RFWM_RESULTS, "schema_gate", "eval_policy_navtest")
    )
    parser.add_argument("--simwam-checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-appearance", default="lowpass4")
    parser.add_argument(
        "--guide-schedule", choices=("budget", "constant"), default="budget"
    )
    parser.add_argument("--sigma-stop", type=float, default=-1.0)
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--ssim-workers", type=int, default=8)
    parser.add_argument("--prefetch-workers", type=int, default=64)
    parser.add_argument("--prefetch-scenes", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(1)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(NAVSIM_DATA_ROOT, "maps"))

    with open(args.pairs, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    record_by_token = {record["token"]: record for record in payload["records"]}
    log(f"pairs={len(record_by_token)}")

    all_tokens = official_tokens()
    official_index = {token: number for number, token in enumerate(all_tokens)}
    tokens = all_tokens[:: args.stride]
    if args.limit:
        tokens = tokens[: args.limit]
    log(
        f"official navtest scenes={len(all_tokens)} evaluating={len(tokens)} "
        f"with_memory={sum(1 for token in tokens if token in record_by_token)}"
    )

    with open(args.index, "r", encoding="utf-8") as handle:
        raw_index = json.load(handle)
    positions = {}
    for log_name, frames in raw_index.items():
        for k, frame in enumerate(frames):
            positions[str(frame["token"])] = (log_name, frames, k)
    missing = [token for token in tokens if token not in positions]
    if missing:
        raise KeyError(f"{len(missing)} tokens missing from clip index, e.g. {missing[:3]}")

    rows_path = os.path.join(args.out, "rows.jsonl")
    done = set()
    if os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(json.loads(line)["token"])
                except json.JSONDecodeError:
                    continue
        log(f"resume: {len(done)} scenes already scored")
    if not done and os.path.exists(rows_path):
        os.remove(rows_path)

    scenes = []
    for token in tokens:
        if token in done:
            continue
        log_name, frames, k = positions[token]
        if k + 9 > len(frames):
            raise IndexError(f"token {token} has no 9-frame future clip")
        scenes.append(
            {
                "token": token,
                "index": official_index[token],
                "log": log_name,
                "paths": [frames[k + j]["path"] for j in range(9)],
                "record": record_by_token.get(token),
            }
        )
    log(f"todo={len(scenes)} memory={sum(1 for s in scenes if s['record'])}")
    if not scenes and done:
        summary = write_summary(args, rows_path)
        log(json.dumps(summary["memory_subset"], indent=1))
        return

    memory_paths = sorted(
        {record["memory"]["path"] for record in record_by_token.values()}
    )
    missing_paths = [path for path in memory_paths if not os.path.exists(path)]
    if missing_paths:
        raise FileNotFoundError(
            f"{len(missing_paths)} memory clips missing, e.g. {missing_paths[:3]}"
        )
    memory_clips = load_memory_clips(memory_paths)
    log(f"memory clips loaded={len(memory_clips)}")

    gate_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if list(gate_payload["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError("gate feature names do not match the scenario descriptor")
    gate = policy_gate_from_checkpoint(gate_payload).to("cuda").eval()
    log(f"gate loaded: {args.checkpoint}")

    cfg = SimWAMHostConfig(checkpoint=args.simwam_checkpoint)
    host = SimWAMHost(cfg).load()
    model = host._model
    device = torch.device(cfg.device)
    context_2d, mask_1d = load_cached_context(DEFAULT_PROMPT, device=str(device))
    context = context_2d[None]
    context_mask = mask_1d[None]
    lpips_metric = LpipsMetric(net=args.lpips_net, device=str(device))
    log("model and LPIPS ready")

    prefetch: "queue.Queue" = queue.Queue(maxsize=args.prefetch_scenes)

    def producer() -> None:
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=args.prefetch_workers
        )
        pending = collections.deque()
        next_submit = 0
        try:
            while next_submit < len(scenes) or pending:
                while next_submit < len(scenes) and len(pending) < args.prefetch_scenes:
                    scene = scenes[next_submit]
                    futures = [
                        executor.submit(read_frame, path) for path in scene["paths"]
                    ]
                    pending.append((scene, futures))
                    next_submit += 1
                scene, futures = pending.popleft()
                frames = [future.result() for future in futures]
                prefetch.put((scene, frames))
        finally:
            prefetch.put(None)
            executor.shutdown(wait=False)

    threading.Thread(target=producer, daemon=True).start()
    ssim_pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.ssim_workers)

    started = time.time()
    written = 0
    handle = open(rows_path, "a", encoding="utf-8")
    while True:
        item = prefetch.get()
        if item is None:
            break
        scene, gt_frames = item
        token = scene["token"]
        record = scene["record"]
        has_memory = record is not None
        first_uint8 = torch.from_numpy(gt_frames[0]).permute(2, 0, 1).float()
        first_image = (first_uint8 / 127.5 - 1.0).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            first_frame = model.vae.encode(
                [first_image.unsqueeze(1)], device=str(device)
            ).to(dtype=torch.bfloat16)
        latent_shape = (
            1,
            first_frame.shape[1],
            3,
            first_frame.shape[3],
            first_frame.shape[4],
        )
        noise = torch.randn(
            latent_shape,
            generator=torch.Generator(device=device).manual_seed(
                args.seed + scene["index"]
            ),
            device=device,
            dtype=torch.float32,
        ).to(dtype=torch.bfloat16)

        row = {
            "token": token,
            "log": scene["log"],
            "index": scene["index"],
            "has_memory": has_memory,
        }
        ctx, ctx_mask = context, context_mask
        guide_frames = None
        with torch.no_grad():
            if has_memory:
                memory = torch.from_numpy(memory_clips[record["memory"]["path"]]).unsqueeze(0)
                memory = memory.to(device=device, dtype=torch.bfloat16)
                memory_inj = prepare_memory(
                    memory,
                    first_frame,
                    anchor=True,
                    appearance=args.memory_appearance,
                )
                features = torch.tensor(
                    [record["features"]], dtype=torch.float32, device=device
                )
                gate_out = gate(features, latent_shape=memory.shape[1:])
                strength = float(gate_out["strength"])
                proprio = torch.tensor(
                    [record["proprio"]], dtype=torch.float32, device=device
                )
                ctx, ctx_mask = model._append_proprio_to_context(
                    ctx, ctx_mask, proprio
                )
                row.update(
                    {
                        "place": record["place"],
                        "memory": {
                            "log": record["memory"]["log"],
                            "token": record["memory"]["token"],
                        },
                        "strength": strength,
                    }
                )
            base_latent = denoise_video(
                model, noise.clone(), 1.0, args.steps, ctx, ctx_mask, first_frame
            )
            if has_memory:
                guided_latent = denoise_with_memory(
                    model,
                    memory_inj,
                    noise,
                    first_frame,
                    strength,
                    args.steps,
                    ctx,
                    ctx_mask,
                    schedule=args.guide_schedule,
                    sigma_stop=args.sigma_stop,
                    delta=gate_out["delta"],
                )
            del noise

        base_frames = [np.array(frame) for frame in model._decode_latents(base_latent)]
        del base_latent
        if has_memory:
            guide_frames = [
                np.array(frame) for frame in model._decode_latents(guided_latent)
            ]
            del guided_latent
        if len(base_frames) != 9 or len(gt_frames) != 9:
            raise RuntimeError(
                f"expected 9 frames, got generated={len(base_frames)} gt={len(gt_frames)}"
            )

        future = list(range(1, 9))
        base_psnr = [psnr(base_frames[t], gt_frames[t]) for t in future]
        base_lpips = lpips_metric.per_frame(
            [base_frames[t] for t in future], [gt_frames[t] for t in future]
        )
        ssim_inputs = [(base_frames[t], gt_frames[t]) for t in future]
        if has_memory:
            guide_psnr = [psnr(guide_frames[t], gt_frames[t]) for t in future]
            guide_lpips = lpips_metric.per_frame(
                [guide_frames[t] for t in future], [gt_frames[t] for t in future]
            )
            ssim_inputs += [(guide_frames[t], gt_frames[t]) for t in future]
        ssim_values = list(ssim_pool.map(ssim_pair, ssim_inputs))
        base_ssim = ssim_values[: len(future)]
        row["base"] = metric_block(base_psnr, base_ssim, base_lpips)
        if has_memory:
            row["guide"] = metric_block(
                guide_psnr, ssim_values[len(future) :], guide_lpips
            )
        handle.write(json.dumps(row) + "\n")
        written += 1
        if written % 5 == 0 or written == len(scenes):
            handle.flush()
            elapsed = time.time() - started
            log(
                f"{written}/{len(scenes)} {elapsed:.0f}s "
                f"{written / max(elapsed, 1e-9):.2f} scenes/s"
            )
    handle.close()
    ssim_pool.shutdown(wait=True)

    summary = write_summary(args, rows_path)
    log(json.dumps({k: summary[k] for k in ("full", "memory_subset", "gate")}, indent=1))


if __name__ == "__main__":
    main()
