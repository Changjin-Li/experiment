"""Evaluate MemWAM episodic memory and mixture-flow prior on navtest."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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

from memwam.adapt.action_adapter import load_action_lora
from memwam.adapt.action_memory import (
    build_action_memory_payload,
    load_action_memory,
)
from memwam.data.action_utils import denormalize_action_poses
from memwam.data.episodic_memory import EpisodicMemoryBank
from memwam.data.packed import MemWAMPackedDataset, load_meta, move_batch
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
from memwam.model.simwam.action_condition import build_action_condition
from memwam.model.simwam.action_flow import rollout_action_latents
from memwam.model.simwam.world_context import attach_context_tokens
from memwam.paths import SIMWAM_CHECKPOINT
from scripts.train.train_world_action_memory import (
    encode_scene,
    exemplar_actions,
    load_encoders,
    load_world_bundle,
    log,
    prior_condition_tokens,
    resolve,
    retrieve_memory,
    stack_deterministic_noise,
    world_forward,
)

PLANNER_MODES = {"off", "on", "shuffled", "fallback"}
PRIOR_MODES = {"prior_on", "prior_shuffled", "prior_fallback"}


def reset_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    for name in os.listdir(path):
        target = os.path.join(path, name)
        if os.path.isfile(target):
            os.remove(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/world_action_memory.yaml"
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--score_only", action="store_true")
    parser.add_argument("--score_modes", default="")
    parser.add_argument("--modes", default="")
    parser.add_argument("--stride", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["train"])
    output_cfg = dict(cfg["output"])
    nav_cfg = dict(cfg["navtest"])
    log_file = resolve(nav_cfg["log_file"])
    if os.path.isfile(log_file):
        os.remove(log_file)
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    out_root = args.out or nav_cfg["out_root"]
    if not os.path.isabs(out_root):
        out_root = os.path.join(REPO_ROOT, out_root)
    modes = list(
        nav_cfg.get("modes", ["off", "on", "shuffled", "fallback"])
    )
    if args.modes:
        modes = [
            value.strip()
            for value in args.modes.split(",")
            if value.strip()
        ]
    score_modes = list(modes)
    if args.score_modes:
        score_modes = [
            value.strip()
            for value in args.score_modes.split(",")
            if value.strip()
        ]
    pareto_modes: dict[str, dict] = {}
    start_sigma = float(nav_cfg.get("start_sigma", 1.0))
    action_steps = (
        args.steps
        if args.steps > 0
        else int(nav_cfg.get("action_steps", 20))
    )
    prior_steps = int(nav_cfg.get("prior_steps", 8))
    shuffle_seed = int(nav_cfg.get("shuffle_seed", 1234))
    pareto_coverages = [
        float(value)
        for value in nav_cfg.get("pareto_coverages", [])
    ]
    prior_noise_seed = int(cfg.get("prior_noise_seed", 7))
    selection_seed = int(cfg.get("prior_selection_seed", 31))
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

    if not args.score_only:
        checkpoint_path = resolve(
            args.checkpoint or output_cfg["checkpoint_file"]
        )
        payload = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        if payload.get("encoders"):
            config["encoders"] = dict(payload["encoders"])
        if payload.get("bank"):
            config["bank"] = dict(payload["bank"])
        scene_encoder, _ = load_encoders(config, device)
        bank = EpisodicMemoryBank(
            resolve(config["bank"]["path"]),
            device,
            scene_key_dim=int(scene_encoder.key_dim),
        )
        has_action_memory = bool(
            payload.get("action_memory_state_dict")
        )
        world_model = bridge = prior = scene_prior = None
        if not has_action_memory:
            world_model, bridge, prior, scene_prior, _ = (
                load_world_bundle(payload, config, device)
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
        if has_action_memory:
            load_action_memory(
                simwam, payload, config.get("action_memory", {})
            )
        else:
            load_action_lora(
                simwam, payload, config.get("action_adapter", {})
            )
        for parameter in simwam.parameters():
            parameter.requires_grad_(False)
        simwam.mot.detach_video_kv_for_action = False
        text_context, text_mask = load_cached_context(
            DEFAULT_PROMPT, device=str(device)
        )
        text_context = text_context[None]
        text_mask = text_mask[None]
        action_horizon = int(config["model"]["action_horizon"])
        action_dim = int(config["model"]["action_dim"])
        top_m = int(config["world_model"].get("memory_top_m", 4))
        dataset = MemWAMPackedDataset(
            records,
            cache_dir,
            route_bev_path=resolve(nav_cfg["route_bev"]),
            agent_tokens_path=resolve(nav_cfg["agent_tokens"]),
            visual_features_path=resolve(nav_cfg["visual_features"]),
            use_route_bev=True,
            use_agents=True,
            use_visual=True,
            require_targets=False,
            include_memory_latent=False,
            include_video_target=False,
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
        needs_planner = any(mode in PLANNER_MODES for mode in modes)
        log(
            f"memwam navtest tokens={len(subset_tokens)} modes={modes} "
            f"steps={action_steps} sigma={start_sigma}",
            log_file,
        )
        log_every = max(int(nav_cfg.get("log_every", 100)), 1)
        image_pool = ThreadPoolExecutor(
            max_workers=max(int(nav_cfg.get("image_workers", 8)), 1)
        )
        gate_scores: dict[str, float] = {}
        started = time.time()
        written = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                tokens = [str(token) for token in batch["token"]]
                moved = move_batch(batch, device)
                rows = len(tokens)
                condition = None
                action_noise = None
                if needs_planner:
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
                        contexts=text_context.expand(rows, -1, -1),
                        context_masks=text_mask.expand(rows, -1),
                        proprios=moved["proprio"],
                        action_horizon=action_horizon,
                    )
                    action_noise = stack_deterministic_noise(
                        tokens,
                        (action_horizon, action_dim),
                        device,
                        seed=0,
                    ).to(dtype=simwam.torch_dtype)
                scene_out = encode_scene(scene_encoder, moved)
                action_payload_cache: dict[str, dict | None] = {}
                if has_action_memory:
                    world_cache: dict[str, dict] = {}
                    selection = None
                else:
                    scene_prior_out = scene_prior(
                        scene_tokens=scene_out["tokens"],
                        scene_mask=scene_out["token_mask"],
                        current_agents=moved["agent_features"],
                        current_agent_mask=moved["agent_mask"],
                    )
                    scene_registers = scene_prior_out[
                        "predicted_registers"
                    ].detach()
                    prior_noise = stack_deterministic_noise(
                        tokens,
                        (action_horizon, action_dim),
                        device,
                        seed=prior_noise_seed,
                    )
                    world_cache = {}

                    def world_for(mode: str) -> dict:
                        retrieval = mode.split("_")[-1]
                        if retrieval not in ("on", "shuffled", "fallback"):
                            retrieval = "on"
                        if retrieval in world_cache:
                            return world_cache[retrieval]
                        generator = torch.Generator(device=device)
                        generator.manual_seed(shuffle_seed)
                        _, memory = retrieve_memory(
                            bank,
                            scene_out["keys"],
                            mode=retrieval,
                            top_m=top_m,
                            generator=generator,
                        )
                        out, bridge_out = world_forward(
                            world_model,
                            bridge,
                            scene_out,
                            moved,
                            memory,
                            scene_registers=scene_registers,
                        )
                        cond_tokens, cond_mask = prior_condition_tokens(
                            scene_out, out
                        )
                        exemplar = exemplar_actions(
                            memory,
                            rows,
                            action_horizon,
                            action_dim,
                            device,
                        )
                        components = (
                            1 if retrieval == "fallback" else top_m + 1
                        )
                        world_cache[retrieval] = {
                            "memory": memory,
                            "out": out,
                            "bridge_out": bridge_out,
                            "cond_tokens": cond_tokens,
                            "cond_mask": cond_mask,
                            "exemplar": exemplar,
                            "components": components,
                        }
                        return world_cache[retrieval]

                    selection = stack_deterministic_noise(
                        tokens,
                        (top_m + 1,),
                        device,
                        seed=selection_seed,
                    )
                    selection = 0.5 * (
                        1.0 + torch.erf(selection / math.sqrt(2.0))
                    )
                for mode in modes:
                    if mode in PRIOR_MODES:
                        if has_action_memory:
                            raise ValueError(
                                "prior modes are not supported with an "
                                "action-memory checkpoint"
                            )
                        world = world_for(mode)
                        local_selection = selection
                        if world["components"] == 1:
                            local_selection = selection[:, :1]
                        prior_action, _ = prior.sample(
                            world["cond_tokens"],
                            world["cond_mask"],
                            world["exemplar"],
                            noise=prior_noise,
                            steps=prior_steps,
                            selection_noise=local_selection,
                        )
                        actions = prior_action.float().cpu()
                    else:
                        memory_payload = None
                        if mode == "off":
                            mode_condition = condition
                        elif mode in PLANNER_MODES:
                            if has_action_memory:
                                retrieval = mode.split("_")[-1]
                                if retrieval not in (
                                    "on",
                                    "shuffled",
                                    "fallback",
                                ):
                                    retrieval = "on"
                                if retrieval not in action_payload_cache:
                                    generator = torch.Generator(
                                        device=device
                                    )
                                    generator.manual_seed(shuffle_seed)
                                    _, memory = retrieve_memory(
                                        bank,
                                        scene_out["keys"],
                                        mode=retrieval,
                                        top_m=top_m,
                                        generator=generator,
                                    )
                                    if (
                                        retrieval == "fallback"
                                        or memory is None
                                    ):
                                        action_payload_cache[retrieval] = (
                                            None
                                        )
                                    else:
                                        action_payload_cache[retrieval] = (
                                            build_action_memory_payload(
                                                simwam,
                                                scene_out["pooled"],
                                                memory,
                                            )
                                        )
                                memory_payload = action_payload_cache[
                                    retrieval
                                ]
                                mode_condition = condition
                            else:
                                world = world_for(mode)
                                mode_condition = attach_context_tokens(
                                    condition,
                                    world["bridge_out"][
                                        "ungated_context_tokens"
                                    ],
                                    world["bridge_out"]["context_mask"],
                                    context_gate=world["bridge_out"]["gate"],
                                )
                        else:
                            raise ValueError(f"unsupported mode: {mode}")
                        latents = rollout_action_latents(
                            simwam,
                            action_noise,
                            start_sigma,
                            action_steps,
                            mode_condition,
                            memory_payload=memory_payload,
                        )
                        actions = latents.float().cpu()
                    for token, action in zip(tokens, actions.numpy()):
                        physical = denormalize_action_poses(
                            action
                        ).astype(np.float32)
                        np.save(
                            os.path.join(
                                pred_dirs[mode], f"{token}.npy"
                            ),
                            physical,
                        )
                if "on" in modes:
                    if has_action_memory:
                        payload_on = action_payload_cache.get("on")
                        if payload_on is not None:
                            gate_values = (
                                payload_on["gate"]
                                .detach()
                                .float()
                                .mean(dim=1)
                                .cpu()
                                .tolist()
                            )
                            for token, value in zip(tokens, gate_values):
                                gate_scores[token] = float(value)
                    else:
                        world = world_for("on")
                        gate_values = (
                            world["bridge_out"]["gate"]
                            .detach()
                            .float()
                            .reshape(-1)
                            .cpu()
                            .tolist()
                        )
                        for token, value in zip(tokens, gate_values):
                            gate_scores[token] = float(value)
                written += rows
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
        del host, simwam, world_model, bridge, prior, scene_prior, scene_encoder
        image_pool.shutdown(wait=True)
        torch.cuda.empty_cache()
        with open(
            os.path.join(out_root, "voi_gate_scores.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(gate_scores, handle)
        if (
            pareto_coverages
            and gate_scores
            and "off" in modes
            and "on" in modes
        ):
            ranked = sorted(
                gate_scores,
                key=lambda token: (-gate_scores[token], token),
            )
            for coverage in pareto_coverages:
                fraction = min(max(float(coverage), 0.0), 1.0)
                selected_count = int(round(fraction * len(ranked)))
                selected = set(ranked[:selected_count])
                mode_name = f"voi_cov{int(round(fraction * 100))}"
                target_dir = os.path.join(
                    out_root, mode_name, "pred_actions"
                )
                reset_dir(target_dir)
                for token in ranked:
                    source = "on" if token in selected else "off"
                    source_path = os.path.join(
                        out_root,
                        source,
                        "pred_actions",
                        f"{token}.npy",
                    )
                    if not os.path.isfile(source_path):
                        continue
                    shutil.copyfile(
                        source_path,
                        os.path.join(target_dir, f"{token}.npy"),
                    )
                if mode_name not in score_modes:
                    score_modes.append(mode_name)
                pareto_modes[mode_name] = {
                    "coverage": fraction,
                    "selected_count": selected_count,
                }
                log(
                    f"pareto mode={mode_name} coverage={fraction} "
                    f"selected={selected_count}/{len(ranked)}",
                    log_file,
                )
        elif pareto_coverages and not gate_scores:
            log(
                "pareto skipped: no gate scores collected",
                log_file,
            )

    os.makedirs(out_root, exist_ok=True)
    with open(
        os.path.join(out_root, "active_tokens.yaml"),
        "w",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump({"tokens": subset_tokens}, handle)
    baseline_rows_path = resolve(nav_cfg["baseline_rows"])
    baseline_rows = load_rows(baseline_rows_path)
    score_mode_predictions(
        out_root=out_root,
        modes=score_modes,
        active_tokens=subset_tokens,
        baseline_rows_path=baseline_rows_path,
        workers=int(args.workers or nav_cfg.get("workers", 18)),
        batch=int(nav_cfg.get("score_batch", 32)),
        log=lambda message: log(message, log_file),
    )
    mode_rows = {}
    mode_metrics = {}
    for mode in score_modes:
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
    for index, first in enumerate(score_modes):
        for second in score_modes[index + 1 :]:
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
        "pareto_modes": pareto_modes,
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
