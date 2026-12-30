"""Run MemWAM memory-initialized SimWAM action inference on navtest."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.data.action_utils import denormalize_action_poses
from memwam.data.packed import MemWAMPackedDataset, load_meta, move_batch
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.memory.episodic.storage import (
    build_bank_mask,
    load_memory_bank_tensors,
)
from memwam.model import MemWAM
from memwam.model.checkpoint import load_state_dict_compatible
from memwam.model.simwam import SimWAMMemWAM
from memwam.model.simwam.rollout import infer_action_from_state_batch
from memwam.paths import SIMWAM_CHECKPOINT

FRAME_SIZE = (672, 384)
METRIC_KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def log(message: str, log_file: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def read_frame(path: str) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize(
        FRAME_SIZE, Image.BILINEAR
    )
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def link_baseline_actions(
    baseline_dir: str, pred_dir: str, active_tokens: set[str]
) -> int:
    names = [
        name
        for name in sorted(os.listdir(baseline_dir))
        if name.endswith(".npy") and name[:-4] not in active_tokens
    ]

    def link_one(name: str) -> int:
        target = os.path.join(pred_dir, name)
        if os.path.exists(target):
            return 0
        source = os.path.join(baseline_dir, name)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        return 1

    if not names:
        return 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        return int(sum(pool.map(link_one, names)))


def load_rows(path: str) -> dict[str, dict]:
    rows = {}
    if not path or not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["token"])] = row
    return rows


def summarize_metrics(rows: list[dict]) -> dict[str, float]:
    summary = {}
    for key in METRIC_KEYS:
        values = [
            float(row[f"eval_{key}"]) if f"eval_{key}" in row else float(row[key])
            for row in rows
            if np.isfinite(
                float(
                    row.get(
                        f"eval_{key}", row.get(key, float("nan"))
                    )
                )
            )
        ]
        summary[key] = round(float(np.mean(values)), 5) if values else 0.0
    return summary


def paired_metrics(new_rows: list[dict], base_rows: list[dict]) -> dict:
    output = {}
    for key in METRIC_KEYS:
        deltas = []
        for row, base in zip(new_rows, base_rows):
            new_value = row.get(f"eval_{key}", row.get(key))
            base_value = base.get(f"eval_{key}", base.get(key))
            if new_value is None or base_value is None:
                continue
            deltas.append(float(new_value) - float(base_value))
        if not deltas:
            output[key] = {}
            continue
        array = np.asarray(deltas, dtype=np.float64)
        output[key] = {
            "delta": round(float(array.mean()), 6),
            "se": round(
                float(array.std(ddof=1) / np.sqrt(len(array))), 6
            )
            if len(array) > 1
            else 0.0,
            "wins": int((array > 1e-9).sum()),
            "losses": int((array < -1e-9).sum()),
            "ties": int((np.abs(array) <= 1e-9).sum()),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/eval_navtest.yaml"
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--memory_bank", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--summary_file", default="")
    parser.add_argument("--log_file", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--stride", type=int, default=-1)
    parser.add_argument("--score", type=int, default=-1)
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    eval_cfg = dict(config.get("eval", {}))
    data_cfg = dict(config.get("data", {}))
    bank_cfg = dict(config.get("memory_bank", {}))
    log_file = resolve(
        args.log_file or eval_cfg.get("log_file", "")
    )
    summary_file = resolve(
        args.summary_file or eval_cfg.get("summary_file", "")
    )
    out_dir = resolve(args.out or eval_cfg.get("out_dir", ""))
    os.makedirs(out_dir, exist_ok=True)
    pred_dir = os.path.join(out_dir, "pred_actions")
    os.makedirs(pred_dir, exist_ok=True)
    device_name = args.device or eval_cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )

    records_path = resolve(eval_cfg.get("records", "outputs/memflow/navtest_records.json"))
    with open(records_path, "r", encoding="utf-8") as handle:
        source_records = list(json.load(handle)["records"])
    image_by_token = {
        str(record["token"]): str(record["paths"][0])
        for record in source_records
    }
    cache_dir = resolve(data_cfg.get("packed_cache", ""))
    meta = load_meta(cache_dir)
    records = list(meta["records"])
    stride = int(
        args.stride
        if args.stride >= 0
        else eval_cfg.get("stride", 1)
    )
    if stride > 1:
        records = records[::stride]
    limit = int(
        args.limit
        if args.limit >= 0
        else eval_cfg.get("limit", 0)
    )
    if limit > 0:
        records = records[:limit]
    active_tokens = [str(record["token"]) for record in records]
    pending = [
        record
        for record in records
        if not os.path.isfile(
            os.path.join(pred_dir, f"{record['token']}.npy")
        )
    ]
    log(
        f"navtest active={len(records)} pending={len(pending)} out={out_dir}",
        log_file,
    )

    if pending:
        checkpoint = resolve(
            args.checkpoint
            or eval_cfg.get(
                "checkpoint", "outputs/memwam_model/checkpoints/world_best.pt"
            )
        )
        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        model = MemWAM(**payload["model_config"])
        report = load_state_dict_compatible(
            model, payload["state_dict"]
        )
        log(
            f"checkpoint={checkpoint} missing={len(report['missing_keys'])} "
            f"skipped={len(report['unexpected_keys'])}",
            log_file,
        )
        model.to(device).eval()
        bank_path = resolve(
            args.memory_bank or bank_cfg.get("path", "")
        )
        bank_keys, bank_values, bank_records = load_memory_bank_tensors(
            bank_path, device
        )
        model.set_memory_bank(bank_keys, bank_values)

        dataset = MemWAMPackedDataset(
            pending,
            cache_dir,
            route_bev_path=resolve(data_cfg.get("route_bev", "")),
            agent_tokens_path=resolve(data_cfg.get("agent_tokens", "")),
            visual_features_path=resolve(
                data_cfg.get("visual_features", "")
            ),
            use_route_bev=bool(data_cfg.get("use_route_bev", True)),
            use_agents=bool(data_cfg.get("use_agents", True)),
            use_visual=bool(data_cfg.get("use_visual", True)),
            require_targets=bool(data_cfg.get("require_targets", False)),
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=max(int(eval_cfg.get("batch_size", 8)), 1),
            shuffle=False,
            num_workers=0,
        )
        simwam_checkpoint = resolve(eval_cfg.get("simwam_checkpoint", ""))
        if not simwam_checkpoint:
            simwam_checkpoint = SIMWAM_CHECKPOINT
        host = SimWAMHost(
            SimWAMHostConfig(
                checkpoint=simwam_checkpoint,
                device=str(device),
                load_text_encoder=False,
            )
        ).load()
        wrapper = SimWAMMemWAM(model, host)
        bridge = model.memory_bridge
        log(
            f"simwam bridge patched={bridge._patched_mot is not None} "
            f"blocks={len(bridge._modality_by_id)}",
            log_file,
        )
        simwam = host._model
        text_context, text_mask = load_cached_context(
            DEFAULT_PROMPT, device=str(device)
        )
        text_context = text_context[None]
        text_mask = text_mask[None]
        handoff_time = float(eval_cfg.get("handoff_time", 0.5))
        action_steps = int(eval_cfg.get("action_steps", 16))
        log_every = max(int(eval_cfg.get("log_every", 20)), 1)
        started = time.time()
        written = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                moved = move_batch(batch, device)
                tokens = [str(token) for token in batch["token"]]
                bank_mask = build_bank_mask(
                    bank_records,
                    tokens,
                    [str(value) for value in batch["log"]],
                    device,
                )
                scene = model.encode_scene(moved)
                memory = model.encode_memory(
                    scene,
                    moved["memory_latent"],
                    bank_keys=bank_keys,
                    bank_values=bank_values,
                    bank_mask=bank_mask,
                    memory_reliability=moved.get("memory_reliability"),
                    memory_variance=moved.get("memory_variance"),
                    memory_band_precision=moved.get(
                        "memory_band_precision"
                    ),
                )
                prior = model.predict_prior(memory)
                initial = wrapper.initial_latents(
                    memory,
                    prior,
                    handoff_time=handoff_time,
                    deterministic=True,
                )
                images = torch.stack(
                    [read_frame(image_by_token[token]) for token in tokens],
                    dim=0,
                )
                with wrapper.memory_context(memory):
                    actions = infer_action_from_state_batch(
                        simwam,
                        input_images=images,
                        contexts=text_context.expand(
                            len(tokens), -1, -1
                        ),
                        context_masks=text_mask.expand(len(tokens), -1),
                        action_state=initial["action_t0"],
                        start_sigma=handoff_time,
                        proprios=moved["proprio"],
                        num_inference_steps=action_steps,
                        tiled=False,
                    )
                for token, action in zip(
                    tokens, actions.detach().cpu().numpy()
                ):
                    physical = denormalize_action_poses(action).astype(
                        np.float32
                    )
                    target = os.path.join(pred_dir, f"{token}.npy")
                    temp = target + f".tmp{os.getpid()}.npy"
                    np.save(temp, physical)
                    os.replace(temp, target)
                    written += 1
                if (
                    (batch_index + 1) % log_every == 0
                    or written == len(pending)
                ):
                    elapsed = time.time() - started
                    rate = written / max(elapsed, 1e-9) * 60.0
                    log(
                        f"wrote={written}/{len(pending)} "
                        f"elapsed={elapsed:.0f}s rate={rate:.1f} scenes/min",
                        log_file,
                    )
        log(
            f"inference done written={written} "
            f"elapsed={time.time() - started:.0f}s",
            log_file,
        )
        del host, wrapper, simwam, model
        torch.cuda.empty_cache()

    baseline_actions = resolve(
        eval_cfg.get(
            "baseline_actions", "outputs/official_eval/navtest/pred_actions"
        )
    )
    if bool(eval_cfg.get("link_baseline", True)):
        linked = link_baseline_actions(
            baseline_actions, pred_dir, set(active_tokens)
        )
        log(f"linked baseline actions={linked}", log_file)

    active_tokens_path = os.path.join(out_dir, "active_tokens.yaml")
    with open(active_tokens_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"tokens": active_tokens}, handle)
    do_score = (
        bool(args.score)
        if args.score >= 0
        else bool(eval_cfg.get("score", True))
    )
    rows_path = os.path.join(out_dir, "rows.jsonl")
    baseline_rows_path = resolve(
        eval_cfg.get(
            "baseline_action_rows",
            "outputs/baseline/navtest_action/rows.jsonl",
        )
    )
    if do_score:
        env = dict(os.environ)
        env["PYTHONPATH"] = (
            REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        )
        command = [
            sys.executable,
            os.path.join(REPO_ROOT, "scripts", "eval", "score_official_pdm.py"),
            "--eval-dir",
            out_dir,
            "--out",
            out_dir,
            "--workers",
            str(int(eval_cfg.get("score_workers", 10))),
            "--batch",
            str(int(eval_cfg.get("score_batch", 32))),
            "--active-tokens",
            active_tokens_path,
        ]
        if baseline_rows_path and os.path.isfile(baseline_rows_path):
            command.extend(["--fallback-rows", baseline_rows_path])
        log("running official PDMS scorer", log_file)
        subprocess.run(command, check=True, cwd=REPO_ROOT, env=env)

    rows = load_rows(rows_path)
    baseline_rows = load_rows(baseline_rows_path)
    active_rows = [
        rows[token] for token in active_tokens if token in rows
    ]
    active_base = [
        baseline_rows[token]
        for token in active_tokens
        if token in rows and token in baseline_rows
    ]
    active_paired_rows = [
        rows[token]
        for token in active_tokens
        if token in rows and token in baseline_rows
    ]
    pdm_path = os.path.join(out_dir, "summary_pdm.json")
    official = {}
    if os.path.isfile(pdm_path):
        with open(pdm_path, "r", encoding="utf-8") as handle:
            official = json.load(handle)
    summary = {
        "config_path": config_path,
        "out_dir": out_dir,
        "active_tokens": len(active_tokens),
        "inferred": len(active_rows),
        "official": official,
        "full": summarize_metrics(list(rows.values())),
        "active_subset": {
            "n": len(active_rows),
            "metrics": summarize_metrics(active_rows),
            "baseline": summarize_metrics(active_base),
            "paired": paired_metrics(active_paired_rows, active_base),
        },
    }
    for path in (
        os.path.join(out_dir, "action_summary.json"),
        summary_file,
    ):
        if not path:
            continue
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log(f"summary={json.dumps(summary['active_subset'], indent=1)}", log_file)


if __name__ == "__main__":
    main()
