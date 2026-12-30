"""Generate official PDM labels for retrieved memory candidate trajectories."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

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
    load_meta,
    move_batch,
    split_records_by_log,
)
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.model.memory.action_prior_injection import (
    build_action_prior_reader,
)
from memwam.model.memory.action_residual_refiner import (
    ActionResidualRefiner,
)

KEYS = ("pdms", "nc", "dac", "ep", "ttc", "comfort")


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/candidate_pdm_labels.yaml"
    )
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["candidate_pdm_labels"])
    refiner_config_path = resolve(cfg["refiner_config"])
    with open(refiner_config_path, "r", encoding="utf-8") as handle:
        refiner_config = yaml.safe_load(handle)
    refiner_cfg = dict(refiner_config["action_residual_refiner"])
    nav_cfg = dict(refiner_cfg["navtest"])
    log_file = resolve(cfg["log_file"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    num_candidates = int(cfg.get("num_prototypes", 4)) * 8 + 3

    payload = torch.load(
        resolve(cfg["refiner_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    reader, _ = build_action_prior_reader(
        resolve(refiner_cfg["memory_checkpoint"]),
        resolve(refiner_cfg["memory_bank"]),
        retrieval_top_m=int(refiner_cfg.get("retrieval_top_m", 8)),
        refinement_blocks=int(refiner_cfg.get("refinement_blocks", 2)),
        heads=int(refiner_cfg.get("heads", 4)),
        dropout=float(refiner_cfg.get("dropout", 0.05)),
        ap_config=dict(refiner_config.get("action_prior", {})),
        device=device,
    )
    reader.load_state_dict(payload["memory_state_dict"], strict=True)
    refiner = ActionResidualRefiner(
        d_model=int(refiner_cfg.get("d_model", 128)),
        heads=int(refiner_cfg.get("heads", 4)),
        dropout=float(refiner_cfg.get("dropout", 0.05)),
        action_horizon=int(refiner_config["model"]["action_horizon"]),
        action_dim=int(refiner_config["model"]["action_dim"]),
        blocks=int(refiner_cfg.get("refiner_blocks", 2)),
    ).to(device)
    refiner.load_state_dict(payload["refiner_state_dict"], strict=True)
    reader.eval()
    refiner.eval()

    cache_dir = resolve(config["data"]["packed_cache"])
    records = list(load_meta(cache_dir)["records"])
    train_all, val_all = split_records_by_log(
        records,
        float(config["data"].get("val_log_fraction", 0.05)),
        int(config["data"].get("seed", 0)),
    )
    base_payload = np.load(
        resolve(cfg["base_actions"]), allow_pickle=True
    )
    base_tokens = [str(t) for t in base_payload["tokens"].tolist()]
    base_index = {token: row for row, token in enumerate(base_tokens)}
    base_norm = np.asarray(
        base_payload[cfg.get("base_action_key", "baseline_norm")],
        dtype=np.float32,
    )
    cached_tokens = None
    if cfg.get("cached_tokens_file"):
        with open(resolve(cfg["cached_tokens_file"]), "r", encoding="utf-8") as handle:
            cached_tokens = set(json.load(handle))
    excluded_tokens = set()
    for path in cfg.get("exclude_label_files", []) or []:
        payload = np.load(resolve(path), allow_pickle=True)
        excluded_tokens.update(
            str(t) for t in payload["tokens"].tolist()
        )
    train_pool = [
        r
        for r in train_all
        if str(r["token"]) in base_index
        and (cached_tokens is None or str(r["token"]) in cached_tokens)
        and str(r["token"]) not in excluded_tokens
    ]
    val_pool = [
        r
        for r in val_all
        if str(r["token"]) in base_index
        and (cached_tokens is None or str(r["token"]) in cached_tokens)
        and str(r["token"]) not in excluded_tokens
    ]
    num_train = min(int(cfg.get("num_train", 1536)), len(train_pool))
    num_val = min(int(cfg.get("num_val", 256)), len(val_pool))
    train_records = [
        train_pool[int(i)]
        for i in rng.choice(len(train_pool), size=num_train, replace=False)
    ]
    val_records = [
        val_pool[int(i)]
        for i in rng.choice(len(val_pool), size=num_val, replace=False)
    ]
    log(
        f"candidate labels train_tokens={len(train_records)} "
        f"val_tokens={len(val_records)} candidates={num_candidates}",
        log_file,
    )

    from memwam.eval.pdm_pool import PdmPool

    def generate(records_subset: list[dict], name: str):
        dataset = InjectionDataset(
            records_subset,
            cache_dir,
            route_bev_path=resolve(config["data"]["route_bev"]),
            agent_tokens_path=resolve(config["data"]["agent_tokens"]),
            visual_features_path=resolve(config["data"]["visual_features"]),
            mode="action",
            require_targets=False,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=max(int(cfg.get("batch_size", 64)), 1),
            shuffle=False,
            num_workers=0,
        )
        tokens = []
        logs = []
        actions = []
        with torch.no_grad():
            for batch in loader:
                batch_tokens = [str(token) for token in batch["token"]]
                moved = move_batch(batch, device)
                base_np = np.stack(
                    [
                        base_norm[
                            base_index[str(token)]
                        ]
                        for token in batch_tokens
                    ],
                    axis=0,
                )
                base = torch.from_numpy(base_np).to(device=device)
                memory_out = reader(
                    route_bev=moved["route_bev"],
                    agent_features=moved["agent_features"],
                    agent_mask=moved["agent_mask"],
                    proprio=moved["proprio"],
                    context=moved["context"],
                    visual_features=moved["visual_features"],
                    logs=[str(value) for value in batch["log"]],
                    memory_mode="on",
                    shuffle_seed=int(cfg.get("shuffle_seed", 1234)),
                )
                refined = base + refiner(
                    base,
                    memory_out["memory_tokens"],
                    memory_out["memory_token_mask"],
                )
                keep = (num_candidates - 3)
                candidates = torch.cat(
                    [
                        base[:, None],
                        refined[:, None],
                        memory_out["prior_trajectory"].float()[:, None],
                        memory_out["candidates"].float()[:, :keep],
                    ],
                    dim=1,
                )
                actions.append(candidates.detach().cpu().numpy())
                tokens.extend(batch_tokens)
                logs.extend([str(value) for value in batch["log"]])
        actions_np = np.concatenate(actions, axis=0)
        log(f"{name} generated actions={actions_np.shape}", log_file)
        items = []
        for index, token in enumerate(tokens):
            poses_list = [
                denormalize_action_poses(actions_np[index, c]).astype(
                    np.float32
                )
                for c in range(actions_np.shape[1])
            ]
            items.append((logs[index], token, poses_list))
        labels = np.zeros(
            (len(tokens), actions_np.shape[1], len(KEYS)),
            dtype=np.float32,
        )
        started = time.time()
        with PdmPool(
            str(cfg.get("split", "trainval")),
            workers=int(cfg.get("workers", 24)),
        ) as pool:
            chunk = max(int(cfg.get("score_chunk", 32)), 1)
            for start in range(0, len(items), chunk):
                part = items[start : start + chunk]
                scored = pool.score_many(part)
                for offset, row in enumerate(scored):
                    for c, score in enumerate(row):
                        for key_index, key in enumerate(KEYS):
                            labels[start + offset, c, key_index] = float(
                                score[key]
                            )
                done = min(start + chunk, len(items))
                log(
                    f"{name} scored {done}/{len(items)} "
                    f"elapsed={time.time() - started:.0f}s",
                    log_file,
                )
        out_path = resolve(cfg[f"out_{name}"])
        os.makedirs(
            os.path.dirname(os.path.abspath(out_path)), exist_ok=True
        )
        np.savez(
            out_path,
            tokens=np.asarray(tokens, dtype=object),
            logs=np.asarray(logs, dtype=object),
            actions=actions_np.astype(np.float32),
            labels=labels.astype(np.float32),
        )
        log(
            f"{name} saved {out_path} actions={actions_np.shape} "
            f"labels={labels.shape}",
            log_file,
        )

    generate(train_records, "train")
    if val_records:
        generate(val_records, "val")
    summary = {
        "out_train": resolve(cfg["out_train"]),
        "out_val": resolve(cfg["out_val"]),
        "train_tokens": len(train_records),
        "val_tokens": len(val_records),
        "candidates": num_candidates,
        "keys": list(KEYS),
    }
    with open(resolve(cfg["summary_file"]), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
