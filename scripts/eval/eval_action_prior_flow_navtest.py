"""Evaluate memory-conditioned action flow planner on official navtest."""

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
from memwam.data.packed import load_meta, move_batch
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
from memwam.model.memory.action_prior_injection import (
    build_action_prior_reader,
)
from memwam.model.simwam.memory_flow import (
    MemoryContextProjector,
    apply_flow_lora,
    rollout_action_latents_with_memory,
)
from memwam.model.simwam.memory_init import (
    build_action_condition,
    memory_action_state,
)
from memwam.model.simwam.rollout import deterministic_noise
from memwam.paths import SIMWAM_CHECKPOINT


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
        "--config", default="configs/memwam/action_prior_flow.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--score_only", action="store_true")
    parser.add_argument("--score_modes", default="")
    parser.add_argument("--stride", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["action_prior_flow"])
    nav_cfg = dict(cfg["navtest"])
    log_file = resolve(nav_cfg["log_file"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    out_root = args.out or nav_cfg["out_root"]
    if not os.path.isabs(out_root):
        out_root = os.path.join(REPO_ROOT, out_root)
    modes = list(nav_cfg.get("modes", ["on", "off", "shuffled"]))
    if args.score_modes:
        modes = [
            value.strip()
            for value in args.score_modes.split(",")
            if value.strip()
        ]
    start_sigma = float(nav_cfg.get("start_sigma", 1.0))
    action_steps = (
        args.steps
        if args.steps > 0
        else int(nav_cfg.get("action_steps", 20))
    )
    shuffle_seed = int(nav_cfg.get("shuffle_seed", 1234))

    with open(resolve(nav_cfg["records"]), "r", encoding="utf-8") as handle:
        source_records = list(json.load(handle)["records"])
    image_by_token = {
        str(record["token"]): str(record["paths"][0])
        for record in source_records
    }
    cache_dir = resolve(nav_cfg["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    stride = max(args.stride or int(nav_cfg.get("stride", 1)), 1)
    records = records[::stride]
    subset_tokens = [str(record["token"]) for record in records]

    if not args.score_only:
        checkpoint_path = resolve(
            args.checkpoint or cfg["output"]["checkpoint_file"]
        )
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        memory_reader, _ = build_action_prior_reader(
            resolve(cfg["memory_checkpoint"]),
            resolve(cfg["memory_bank"]),
            retrieval_top_m=int(cfg.get("retrieval_top_m", 8)),
            refinement_blocks=int(cfg.get("refinement_blocks", 2)),
            heads=int(cfg.get("heads", 4)),
            dropout=float(cfg.get("dropout", 0.05)),
            ap_config=dict(config.get("action_prior", {})),
            device=device,
        )
        memory_reader.load_state_dict(
            payload["memory_state_dict"], strict=True
        )
        projector = MemoryContextProjector(
            d_model=int(cfg.get("d_model", 128)),
            action_text_dim=int(cfg.get("action_text_dim", 4096)),
            hidden_dim=int(cfg.get("projector_hidden_dim", 512)),
            dropout=float(cfg.get("dropout", 0.0)),
        ).to(device)
        projector.load_state_dict(
            payload["projector_state_dict"], strict=True
        )
        memory_reader.eval()
        projector.eval()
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
        for parameter in simwam.parameters():
            parameter.requires_grad_(False)
        simwam.mot.detach_video_kv_for_action = True
        apply_flow_lora(
            simwam.action_expert,
            rank=int(cfg.get("lora_rank", 8)),
            alpha=float(cfg.get("lora_alpha", 16.0)),
        )
        lora_report = simwam.action_expert.load_state_dict(
            payload["lora_state_dict"], strict=False
        )
        log(
            f"checkpoint={checkpoint_path} "
            f"lora_missing={len(lora_report.missing_keys)} "
            f"lora_unexpected={len(lora_report.unexpected_keys)}",
            log_file,
        )
        text_context, text_mask = load_cached_context(
            DEFAULT_PROMPT, device=str(device)
        )
        text_context = text_context[None]
        text_mask = text_mask[None]
        action_horizon = int(config["model"]["action_horizon"])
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
        pred_dirs = {}
        for mode in modes:
            pred_dir = os.path.join(out_root, mode, "pred_actions")
            reset_dir(pred_dir)
            pred_dirs[mode] = pred_dir
        log(
            f"action-prior flow navtest tokens={len(subset_tokens)} "
            f"modes={modes} steps={action_steps} sigma={start_sigma}",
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
                moved = move_batch(batch, device)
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
                ).to(dtype=simwam.torch_dtype)
                for mode in modes:
                    if mode == "off":
                        embeddings, mask, memory_out = None, None, None
                    else:
                        retrieval_mode = (
                            "shuffled"
                            if mode == "shuffled"
                            else "on"
                        )
                        memory_out = memory_reader(
                            route_bev=moved["route_bev"],
                            agent_features=moved["agent_features"],
                            agent_mask=moved["agent_mask"],
                            proprio=moved["proprio"],
                            context=moved["context"],
                            visual_features=moved["visual_features"],
                            logs=[str(value) for value in batch["log"]],
                            memory_mode=retrieval_mode,
                            shuffle_seed=shuffle_seed,
                        )
                        embeddings = projector(
                            memory_out["memory_tokens"]
                        )
                        mask = memory_out["memory_token_mask"]
                    if mode == "prior":
                        actions = memory_out["prior_trajectory"].float()
                    elif mode == "prior_init":
                        prior_sigma = float(
                            nav_cfg.get("prior_eval_sigma", 0.5)
                        )
                        prior_steps = int(
                            nav_cfg.get("prior_eval_steps", 4)
                        )
                        prior_state = memory_action_state(
                            memory_out["prior_trajectory"].float(),
                            prior_sigma,
                            noises.float(),
                        ).to(dtype=simwam.torch_dtype)
                        actions = rollout_action_latents_with_memory(
                            simwam,
                            prior_state,
                            prior_sigma,
                            prior_steps,
                            condition,
                            embeddings,
                            mask,
                        )
                    else:
                        actions = rollout_action_latents_with_memory(
                            simwam,
                            noises,
                            start_sigma,
                            action_steps,
                            condition,
                            embeddings,
                            mask,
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
        del host, simwam, memory_reader, projector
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
    for index, first in enumerate(modes):
        for second in modes[index + 1 :]:
            common = [
                token
                for token in subset_tokens
                if token in mode_rows[first]
                and token in mode_rows[second]
            ]
            if not common:
                continue
            pairs[f"{first}_minus_{second}"] = paired_metrics(
                [mode_rows[first][token] for token in common],
                [mode_rows[second][token] for token in common],
            )
    summary = {
        "config_path": resolve(args.config),
        "tokens": len(subset_tokens),
        "action_steps": action_steps,
        "start_sigma": start_sigma,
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
