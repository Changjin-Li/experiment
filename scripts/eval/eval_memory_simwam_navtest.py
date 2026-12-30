"""Evaluate memory-initialized SimWAM action rollout on official navtest."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.data.action_utils import denormalize_action_poses
from memwam.data.packed import load_meta
from memwam.eval.mode_scoring import score_mode_predictions
from memwam.eval.navtest_report import (
    load_rows,
    paired_metrics,
    read_frame,
    summarize_metrics,
)
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.model.simwam.memory_init import (
    build_action_condition,
    memory_action_state,
    rollout_action_latents,
)
from memwam.model.simwam.rollout import deterministic_noise
from memwam.paths import SIMWAM_CHECKPOINT
from scripts.train.train_action_memory_injection import build_action_model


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


def reset_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    for name in os.listdir(path):
        target = os.path.join(path, name)
        if os.path.isfile(target):
            os.remove(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/integrate_simwam.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--score_only", action="store_true")
    parser.add_argument("--score_modes", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["action_integration"])
    nav_cfg = dict(cfg["navtest"])
    log_file = resolve(nav_cfg["log_file"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    out_root = resolve(args.out or nav_cfg["out_root"])
    modes = list(nav_cfg.get("modes", ["on", "off", "shuffled"]))
    if args.score_modes:
        modes = [
            value.strip()
            for value in args.score_modes.split(",")
            if value.strip()
        ]
    handoff_sigma = float(nav_cfg.get("handoff_sigma", 0.5))
    action_steps = int(nav_cfg.get("action_steps", 2))
    noise_steps = int(nav_cfg.get("noise_steps", action_steps))
    shuffle_seed = int(nav_cfg.get("shuffle_seed", 1234))

    with open(resolve(nav_cfg["records"]), "r", encoding="utf-8") as handle:
        source_records = list(json.load(handle)["records"])
    image_by_token = {
        str(record["token"]): str(record["paths"][0])
        for record in source_records
    }
    cache_dir = resolve(nav_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    stride = max(int(nav_cfg.get("stride", 1)), 1)
    records = records[::stride]
    subset_tokens = [str(record["token"]) for record in records]

    if not args.score_only:
        model = build_action_model(config, cfg, device)
        checkpoint = torch.load(
            resolve(cfg["output"]["checkpoint_file"]),
            map_location="cpu",
            weights_only=False,
        )
        report = model.load_state_dict(
            checkpoint["state_dict"], strict=False
        )
        model.eval()
        log(
            f"checkpoint={cfg['output']['checkpoint_file']} "
            f"missing={len(report.missing_keys)} "
            f"unexpected={len(report.unexpected_keys)}",
            log_file,
        )
        dataset = InjectionDataset(
            records,
            cache_dir,
            route_bev_path=resolve(nav_cfg["route_bev"]),
            agent_tokens_path=resolve(nav_cfg["agent_tokens"]),
            visual_features_path=resolve(nav_cfg["visual_features"]),
            mode="action",
            require_targets=False,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=max(int(nav_cfg.get("batch_size", 8)), 1),
            shuffle=False,
            num_workers=0,
        )
        simwam_checkpoint = resolve(cfg.get("simwam_checkpoint", ""))
        if not simwam_checkpoint:
            simwam_checkpoint = SIMWAM_CHECKPOINT
        host = SimWAMHost(
            SimWAMHostConfig(
                checkpoint=simwam_checkpoint,
                device=str(device),
                load_text_encoder=False,
            )
        ).load()
        simwam = host._model
        simwam.eval()
        text_context, text_mask = load_cached_context(
            DEFAULT_PROMPT, device=str(device)
        )
        text_context = text_context[None]
        text_mask = text_mask[None]
        action_horizon = int(config["model"]["action_horizon"])
        pred_dirs = {}
        for mode in modes:
            pred_dir = os.path.join(out_root, mode, "pred_actions")
            reset_dir(pred_dir)
            pred_dirs[mode] = pred_dir
        log(
            f"integrated action navtest tokens={len(subset_tokens)} "
            f"modes={modes} handoff={handoff_sigma} steps={action_steps} "
            f"noise_steps={noise_steps}",
            log_file,
        )
        log_every = max(int(nav_cfg.get("log_every", 100)), 1)
        image_pool = ThreadPoolExecutor(
            max_workers=max(int(nav_cfg.get("image_workers", 8)), 1)
        )
        started = time.time()
        written = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                tokens = [str(token) for token in batch["token"]]
                moved = {
                    key: value.to(device)
                    if torch.is_tensor(value)
                    else value
                    for key, value in batch.items()
                }
                batch_size = len(tokens)
                images = torch.stack(
                    list(
                        image_pool.map(
                            read_frame,
                            [image_by_token[token] for token in tokens],
                        )
                    ),
                    dim=0,
                )
                condition = build_action_condition(
                    simwam,
                    input_images=images,
                    contexts=text_context.expand(batch_size, -1, -1),
                    context_masks=text_mask.expand(batch_size, -1),
                    proprios=moved["proprio"],
                    action_horizon=action_horizon,
                )
                noises = torch.stack(
                    [
                        deterministic_noise(
                            0, token, (action_horizon, 3), device
                        )
                        for token in tokens
                    ],
                    dim=0,
                )
                for mode in modes:
                    if mode == "noise":
                        state = noises
                        start_sigma = 1.0
                        steps = noise_steps
                    else:
                        out = model(
                            route_bev=moved["route_bev"],
                            agent_features=moved["agent_features"],
                            agent_mask=moved["agent_mask"],
                            proprio=moved["proprio"],
                            context=moved["context"],
                            visual_features=moved["visual_features"],
                            logs=[str(value) for value in batch["log"]],
                            memory_mode=mode,
                            shuffle_seed=shuffle_seed,
                        )
                        chosen = out["scores"].argmax(dim=1)
                        index = torch.arange(batch_size, device=device)
                        candidate = out["candidates"][index, chosen].float()
                        state = memory_action_state(
                            candidate.to(simwam.torch_dtype),
                            handoff_sigma,
                            noises,
                        )
                        start_sigma = handoff_sigma
                        steps = action_steps
                    actions = rollout_action_latents(
                        simwam,
                        state,
                        start_sigma,
                        steps,
                        condition,
                    )
                    for token, action in zip(
                        tokens, actions.detach().cpu().numpy()
                    ):
                        physical = denormalize_action_poses(action).astype(
                            np.float32
                        )
                        np.save(
                            os.path.join(
                                pred_dirs[mode], f"{token}.npy"
                            ),
                            physical,
                        )
                written += batch_size
                if (
                    (batch_index + 1) % log_every == 0
                    or written == len(subset_tokens)
                ):
                    elapsed = time.time() - started
                    log(
                        f"wrote={written}/{len(subset_tokens)} "
                        f"elapsed={elapsed:.0f}s "
                        f"rate={written / max(elapsed, 1e-9) * 60.0:.1f} "
                        "scenes/min",
                        log_file,
                    )
        del host, simwam, model
        image_pool.shutdown(wait=True)
        torch.cuda.empty_cache()

    os.makedirs(out_root, exist_ok=True)
    active_tokens_path = os.path.join(out_root, "active_tokens.yaml")
    with open(active_tokens_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"tokens": subset_tokens}, handle)
    baseline_rows_path = resolve(nav_cfg["baseline_rows"])
    baseline_rows = load_rows(baseline_rows_path)
    score_mode_predictions(
        out_root=out_root,
        modes=modes,
        active_tokens=subset_tokens,
        baseline_rows_path=baseline_rows_path,
        workers=int(nav_cfg.get("workers", 24)),
        batch=int(nav_cfg.get("score_batch", 32)),
        log=lambda message: log(message, log_file),
    )
    mode_rows = {}
    mode_metrics = {}
    for mode in modes:
        mode_dir = os.path.join(out_root, mode)
        rows = load_rows(os.path.join(mode_dir, "rows.jsonl"))
        mode_rows[mode] = rows
        active_rows = [
            rows[token] for token in subset_tokens if token in rows
        ]
        active_base = [
            baseline_rows[token]
            for token in subset_tokens
            if token in rows and token in baseline_rows
        ]
        paired_rows = [
            rows[token]
            for token in subset_tokens
            if token in rows and token in baseline_rows
        ]
        official = {}
        pdm_path = os.path.join(mode_dir, "summary_pdm.json")
        if os.path.isfile(pdm_path):
            with open(pdm_path, "r", encoding="utf-8") as handle:
                official = json.load(handle)
        mode_metrics[mode] = {
            "official": official,
            "active_metrics": summarize_metrics(active_rows),
            "active_baseline": summarize_metrics(active_base),
            "paired_vs_baseline": paired_metrics(
                paired_rows, active_base
            ),
        }
        log(
            f"mode={mode} active={json.dumps(mode_metrics[mode]['active_metrics'])} "
            f"full={json.dumps(official)}",
            log_file,
        )
    pairs = {}
    if "on" in mode_rows:
        for other in modes:
            if other == "on":
                continue
            common = [
                token
                for token in subset_tokens
                if token in mode_rows["on"]
                and token in mode_rows[other]
            ]
            if not common:
                continue
            pairs[f"on_minus_{other}"] = paired_metrics(
                [mode_rows["on"][token] for token in common],
                [mode_rows[other][token] for token in common],
            )
    summary = {
        "config_path": resolve(args.config),
        "tokens": len(subset_tokens),
        "handoff_sigma": handoff_sigma,
        "action_steps": action_steps,
        "noise_steps": noise_steps,
        "modes": mode_metrics,
        "paired_modes": pairs,
    }
    summary_file = resolve(nav_cfg["summary_file"])
    os.makedirs(
        os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
    )
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log(f"saved {summary_file}", log_file)


if __name__ == "__main__":
    main()
