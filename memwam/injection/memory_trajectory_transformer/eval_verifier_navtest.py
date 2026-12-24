"""Evaluate the Stage-A generator with the structured verifier on navtest."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.eval.pdm_pool import PdmPool
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.memory_trajectory_transformer.data import (
    DEFAULT_A2_ACTIONS,
    DEFAULT_NAVTEST_FEATURES,
    denormalize_poses_torch,
    load_navtest_tokens,
)
from memwam.injection.memory_trajectory_transformer.eval_navtest import (
    DEFAULT_A2_ROWS,
    DEFAULT_BASELINE_ROWS,
    load_rows,
    paired_summary,
)
from memwam.injection.memory_trajectory_transformer.model import (
    MemoryTrajectoryTransformer,
)
from memwam.injection.memory_trajectory_transformer.verifier import (
    StructuredListwiseVerifier,
)

DEFAULT_STAGE_A = (
    "outputs/memwam/memory_trajectory_transformer/stage_a_refined/checkpoint_best.pt"
)
DEFAULT_VERIFIER = (
    "outputs/memwam/memory_trajectory_transformer/"
    "verifier_structured_refined/verifier_best.pt"
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--stage-a", default=DEFAULT_STAGE_A)
    parser.add_argument("--verifier", default=DEFAULT_VERIFIER)
    parser.add_argument("--features", default=DEFAULT_NAVTEST_FEATURES)
    parser.add_argument("--actions", default=DEFAULT_A2_ACTIONS)
    parser.add_argument("--rows", default=DEFAULT_A2_ROWS)
    parser.add_argument("--baseline-rows", default=DEFAULT_BASELINE_ROWS)
    parser.add_argument(
        "--out",
        default="outputs/memwam/memory_trajectory_transformer/navtest_eval_verifier",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument("--skip-score", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "stage_a",
        "verifier",
        "features",
        "actions",
        "rows",
        "baseline_rows",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    os.makedirs(os.path.join(args.out, "pred_actions"), exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    stage_a_payload = torch.load(args.stage_a, map_location=device)
    generator = MemoryTrajectoryTransformer(**stage_a_payload["config"]).to(device)
    generator.load_state_dict(stage_a_payload["model_state"])
    generator.eval()
    verifier_payload = torch.load(args.verifier, map_location=device)
    verifier = StructuredListwiseVerifier(**verifier_payload["config"]).to(device)
    verifier.load_state_dict(verifier_payload["model_state"])
    verifier.eval()
    margin = (
        float(args.margin)
        if args.margin is not None
        else float(verifier_payload.get("margin", 0.0))
    )
    log(
        f"loaded generator={sum(p.numel() for p in generator.parameters()) / 1e6:.2f}M "
        f"verifier={sum(p.numel() for p in verifier.parameters()) / 1e6:.2f}M "
        f"margin={margin}"
    )
    tensors = load_navtest_tokens(features_path=args.features, actions_dir=args.actions)
    tokens = tensors["tokens"]
    if int(args.limit) > 0:
        limit = int(args.limit)
        tokens = tokens[:limit]
        tensors = {
            key: value[:limit] if torch.is_tensor(value) else value[:limit]
            for key, value in tensors.items()
        }
    count = len(tokens)
    batch_size = max(int(args.batch_size), 1)
    all_base = []
    all_candidates = []
    all_option_pred = []
    all_logits = []
    all_gate = []
    started = time.time()
    with torch.no_grad():
        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            video = tensors["video_tokens"][start:end].to(device)
            meta = tensors["meta_features"][start:end].to(device)
            prior = tensors["prior_tokens"][start:end].to(device)
            reliability = tensors["reliability_stats"][start:end].to(device)
            base_norm = tensors["base_norm"][start:end].to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                outputs = generator(video, meta, prior, reliability, base_norm)
            base_phys = denormalize_poses_torch(base_norm).float()
            candidates = base_phys.unsqueeze(1) + outputs["delta_phys"].float()
            option_pred = verifier(
                base_phys,
                candidates,
                outputs["mode_logits"].float(),
                outputs["reliability_gate"].float(),
                outputs["logvar"].float(),
                video,
                meta,
                prior,
                reliability,
                outputs["memory_tokens"].float(),
            )["pdms"]
            all_base.append(base_phys.cpu().numpy())
            all_candidates.append(candidates.cpu().numpy())
            all_option_pred.append(option_pred.cpu().numpy())
            all_logits.append(outputs["mode_logits"].float().cpu().numpy())
            all_gate.append(outputs["reliability_gate"].float().cpu().numpy())
            if (start // batch_size) % 10 == 0:
                log(f"inference {end}/{count} elapsed={time.time() - started:.0f}s")
    base_phys = np.concatenate(all_base, axis=0)
    candidates = np.concatenate(all_candidates, axis=0)
    option_pred = np.concatenate(all_option_pred, axis=0)  # [N, 1+K]
    best_option = option_pred.argmax(axis=1)
    best_pred = option_pred[np.arange(count), best_option]
    base_pred = option_pred[:, 0]
    accept = (best_option > 0) & ((best_pred - base_pred) > margin)
    selected = np.where(
        accept[:, None, None],
        candidates[np.arange(count), np.clip(best_option - 1, 0, None)],
        base_phys,
    )
    np.savez_compressed(
        os.path.join(args.out, "verifier_predictions.npz"),
        tokens=np.asarray(tokens),
        base_phys=base_phys.astype(np.float32),
        candidates=candidates.astype(np.float32),
        option_pred=option_pred.astype(np.float32),
        selected=selected.astype(np.float32),
        accept=accept,
        margin=np.asarray([margin], dtype=np.float32),
    )
    pred_dir = os.path.join(args.out, "pred_actions")

    def save_prediction(item):
        index, token = item
        np.save(
            os.path.join(pred_dir, f"{token}.npy"),
            selected[index].astype(np.float32),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(save_prediction, enumerate(tokens)))
    log(
        f"wrote predictions tokens={count} accepted={int(accept.sum())} "
        f"elapsed={time.time() - started:.0f}s"
    )
    if bool(args.skip_score):
        return
    a2_rows = load_rows(args.rows)
    baseline_rows = load_rows(args.baseline_rows)
    token_log = {
        token: str(a2_rows[token]["log"]) for token in tokens if token in a2_rows
    }
    pending = [
        (token_log[token], token, None, selected[index].astype(np.float32))
        for index, token in enumerate(tokens)
        if token in token_log
    ]
    log(f"scoring predictions={len(pending)}")
    scored = {}
    with PdmPool("test", workers=int(args.workers)) as pool:
        for offset in range(0, len(pending), 32):
            batch = pending[offset : offset + 32]
            for (_, token, _, _), result in zip(batch, pool.score(batch)):
                scored[token] = result
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as handle:
        for token in tokens:
            if token in scored:
                row = {"token": token, "log": token_log[token], **scored[token]}
                handle.write(json.dumps(row) + "\n")
    selected_tokens = [token for token in tokens if token in scored]
    selected_rows = {token: scored[token] for token in selected_tokens}
    summary = {
        "active_tokens": count,
        "scored": len(selected_tokens),
        "accepted": int(accept.sum()),
        "margin": margin,
        "stage_a": args.stage_a,
        "verifier": args.verifier,
        "vs_a2": paired_summary(selected_tokens, selected_rows, a2_rows),
        "vs_baseline": paired_summary(selected_tokens, selected_rows, baseline_rows),
    }
    full_tokens = sorted(a2_rows)
    full_rows = dict(selected_rows)
    for token in full_tokens:
        if token not in full_rows and token in a2_rows:
            full_rows[token] = a2_rows[token]
    summary["full_navtest"] = paired_summary(full_tokens, full_rows, a2_rows)
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
