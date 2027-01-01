"""Evaluate route-familiarity memory KV planner on official navtest."""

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
from memwam.data.packed import (
    MemWAMPackedDataset,
    load_meta,
    move_batch,
)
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
from memwam.model.memory.route_familiarity import RouteFamiliarityReader
from memwam.model.simwam.memory_flow import (
    attach_memory_kv,
    rollout_memory_action_latents,
)
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.rollout import deterministic_noise
from memwam.paths import SIMWAM_CHECKPOINT
from scripts.train.train_route_familiarity_flow import (
    build_kv_projector,
    build_reader_config,
    load_reader_bank,
    resolve,
)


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
        "--config", default="configs/memwam/route_familiarity_flow.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--score_only", action="store_true")
    parser.add_argument("--score_modes", default="")
    parser.add_argument("--stride", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["flow"])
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
    if args.limit > 0:
        records = records[: args.limit]
    subset_tokens = [str(record["token"]) for record in records]
    diagnostics_dir = os.path.join(out_root, "diagnostics")

    if not args.score_only:
        checkpoint_path = resolve(
            args.checkpoint or cfg["output"]["checkpoint_file"]
        )
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        bank, log_to_id = load_reader_bank(
            resolve(config["route_memory"]["bank_file"])
        )
        reader_kwargs = dict(
            payload.get("reader_config")
            or build_reader_config(config)
        )
        reader = RouteFamiliarityReader(bank=bank, **reader_kwargs).to(
            device
        )
        reader.load_state_dict(
            payload["reader_state_dict"], strict=True
        )
        reader.eval()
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
        simwam.mot.detach_video_kv_for_action = False
        kv_projector = build_kv_projector(config, simwam).to(device)
        kv_projector.load_state_dict(
            payload["kv_projector_state_dict"], strict=True
        )
        kv_projector.eval()
        log(f"checkpoint={checkpoint_path}", log_file)

        text_context, text_mask = load_cached_context(
            DEFAULT_PROMPT, device=str(device)
        )
        text_context = text_context[None]
        text_mask = text_mask[None]
        action_horizon = int(config["model"]["action_horizon"])
        action_dim = int(config["model"]["action_dim"])
        dataset = MemWAMPackedDataset(
            records,
            cache_dir,
            route_bev_path=resolve(nav_cfg["route_bev"]),
            agent_tokens_path=resolve(nav_cfg["agent_tokens"]),
            visual_features_path=resolve(nav_cfg["visual_features"]),
            route_centerline_path=resolve(nav_cfg["route_centerline"]),
            route_keys_path=resolve(nav_cfg["route_keys"]),
            use_route_bev=True,
            use_agents=True,
            use_visual=True,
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
        os.makedirs(diagnostics_dir, exist_ok=True)
        diagnostics = {
            "tokens": [],
            "familiarity": [],
            "gate_on": [],
            "gate_shuffled": [],
            "cosine_on": [],
            "cosine_shuffled": [],
        }
        log(
            f"route-familiarity navtest tokens={len(subset_tokens)} "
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
                            0, token, (action_horizon, action_dim), device
                        )
                        for token in tokens
                    ],
                    dim=0,
                ).to(dtype=simwam.torch_dtype)
                log_ids = torch.tensor(
                    [
                        log_to_id.get(str(log_name), -1)
                        for log_name in batch["log"]
                    ],
                    device=device,
                    dtype=torch.long,
                )
                diagnostics["tokens"].extend(tokens)
                if "familiarity" in moved:
                    fam = moved["familiarity"].float().cpu().numpy()
                else:
                    fam = np.zeros(batch_size, dtype=np.float32)
                diagnostics["familiarity"].extend(fam.tolist())
                for mode in modes:
                    if mode == "off":
                        mode_condition = condition
                    elif mode in ("on", "shuffled"):
                        memory_out = reader(
                            route_points=moved["route_points"],
                            route_speeds=moved["route_speeds"],
                            route_bev=moved["route_bev"],
                            agent_features=moved["agent_features"],
                            agent_mask=moved["agent_mask"],
                            proprio=moved["proprio"],
                            context=moved["context"],
                            visual_features=moved.get(
                                "visual_features"
                            ),
                            route_key=moved["route_key"],
                            log_ids=log_ids,
                            memory_mode=mode,
                            shuffle_seed=shuffle_seed,
                        )
                        memory_tokens = memory_out[
                            "familiarity_memory_tokens"
                        ]
                        memory_mask = memory_out[
                            "familiarity_token_mask"
                        ]
                        kv_cache = kv_projector(
                            memory_tokens,
                            memory_mask,
                            dtype=simwam.torch_dtype,
                            token_gate=memory_out["familiarity_gate"],
                        )
                        mode_condition = attach_memory_kv(
                            condition, kv_cache
                        )
                        key = f"gate_{mode}"
                        if key in diagnostics:
                            diagnostics[key].extend(
                                memory_out["familiarity_gate_mean"]
                                .float()
                                .cpu()
                                .numpy()
                                .tolist()
                            )
                            diagnostics[f"cosine_{mode}"].extend(
                                memory_out["familiarity"]
                                .float()
                                .cpu()
                                .numpy()
                                .tolist()
                            )
                    else:
                        raise ValueError(f"unsupported mode: {mode}")
                    actions = rollout_memory_action_latents(
                        simwam,
                        noises,
                        start_sigma,
                        action_steps,
                        mode_condition,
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
        np.savez(
            os.path.join(diagnostics_dir, "per_token.npz"),
            **{
                key: np.asarray(value)
                for key, value in diagnostics.items()
                if key == "tokens"
            },
            familiarity=np.asarray(
                diagnostics["familiarity"], dtype=np.float32
            ),
            gate_on=np.asarray(diagnostics["gate_on"], dtype=np.float32)
            if diagnostics["gate_on"]
            else np.zeros(len(subset_tokens), dtype=np.float32),
            gate_shuffled=np.asarray(
                diagnostics["gate_shuffled"], dtype=np.float32
            )
            if diagnostics["gate_shuffled"]
            else np.zeros(len(subset_tokens), dtype=np.float32),
            cosine_on=np.asarray(
                diagnostics["cosine_on"], dtype=np.float32
            )
            if diagnostics["cosine_on"]
            else np.zeros(len(subset_tokens), dtype=np.float32),
            cosine_shuffled=np.asarray(
                diagnostics["cosine_shuffled"], dtype=np.float32
            )
            if diagnostics["cosine_shuffled"]
            else np.zeros(len(subset_tokens), dtype=np.float32),
        )
        del (
            host,
            simwam,
            reader,
            kv_projector,
        )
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
        workers=int(args.workers or nav_cfg.get("workers", 24)),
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
            f"mode={mode} "
            f"active={json.dumps(mode_metrics[mode]['active_metrics'])} "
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
    strata = {}
    diagnostics_path = os.path.join(diagnostics_dir, "per_token.npz")
    if os.path.isfile(diagnostics_path):
        with np.load(diagnostics_path, allow_pickle=True) as diag:
            diag_tokens = [
                str(token) for token in diag["tokens"].tolist()
            ]
            familiarity = {
                token: float(value)
                for token, value in zip(
                    diag_tokens, diag["familiarity"].tolist()
                )
            }
            gate_on = {
                token: float(value)
                for token, value in zip(
                    diag_tokens, diag["gate_on"].tolist()
                )
            }
        active_tokens = [
            token
            for token in subset_tokens
            if token in familiarity and token in mode_rows[modes[0]]
        ]
        values = np.asarray(
            [familiarity[token] for token in active_tokens]
        )
        if len(values) > 0:
            median = float(np.median(values))
            quantiles = np.quantile(values, [0.25, 0.75])
            groups = {
                "familiar": [
                    token
                    for token in active_tokens
                    if familiarity[token] > median
                ],
                "novel": [
                    token
                    for token in active_tokens
                    if familiarity[token] <= median
                ],
                "most_familiar": [
                    token
                    for token in active_tokens
                    if familiarity[token] >= float(quantiles[1])
                ],
                "least_familiar": [
                    token
                    for token in active_tokens
                    if familiarity[token] <= float(quantiles[0])
                ],
            }
            for name, tokens in groups.items():
                if not tokens:
                    continue
                entry = {"tokens": len(tokens)}
                for mode in modes:
                    rows = [
                        mode_rows[mode][token]
                        for token in tokens
                        if token in mode_rows[mode]
                    ]
                    base = [
                        baseline_rows[token]
                        for token in tokens
                        if token in mode_rows[mode]
                        and token in baseline_rows
                    ]
                    entry[mode] = {
                        "metrics": summarize_metrics(rows),
                        "paired_vs_baseline": paired_metrics(rows, base),
                    }
                    if name in ("familiar", "novel"):
                        gates = [
                            gate_on[token]
                            for token in tokens
                            if token in gate_on
                        ]
                        if gates:
                            entry[mode]["gate_mean"] = float(
                                np.mean(gates)
                            )
                            entry[mode]["familiarity_mean"] = float(
                                np.mean(
                                    [familiarity[token] for token in tokens]
                                )
                            )
                if "on" in entry and "off" in entry:
                    entry["on_minus_off"] = paired_metrics(
                        [
                            mode_rows["on"][token]
                            for token in tokens
                            if token in mode_rows["on"]
                            and token in mode_rows["off"]
                        ],
                        [
                            mode_rows["off"][token]
                            for token in tokens
                            if token in mode_rows["on"]
                            and token in mode_rows["off"]
                        ],
                    )
                strata[name] = entry
            log(f"familiarity_strata={json.dumps(strata)}", log_file)
    summary = {
        "config_path": resolve(args.config),
        "tokens": len(subset_tokens),
        "action_steps": action_steps,
        "start_sigma": start_sigma,
        "modes": mode_metrics,
        "paired_modes": pairs,
        "familiarity_strata": strata,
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
