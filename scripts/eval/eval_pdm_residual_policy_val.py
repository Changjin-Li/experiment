"""Evaluate PDM residual policy on held-out cached trainval validation tokens."""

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
from memwam.data.packed import load_meta, move_batch
from memwam.memory.prototype.dataset import InjectionDataset
from memwam.model.memory.action_prior_injection import (
    build_action_prior_reader,
)
from memwam.model.memory.action_residual_refiner import (
    ActionResidualRefiner,
)
from memwam.eval.pdm_pool import PdmPool


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/pdm_residual_policy.yaml"
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--checkpoints", default="")
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--alphas", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mc_samples", type=int, default=1)
    parser.add_argument("--ensemble_mode", default="mean")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config["pdm_residual_policy"])
    data_cfg = dict(config["data"])
    with open(resolve(cfg["refiner_config"]), "r", encoding="utf-8") as handle:
        refiner_config = yaml.safe_load(handle)
    refiner_cfg = dict(refiner_config["action_residual_refiner"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    reader_payload = torch.load(
        resolve(refiner_cfg["output"]["checkpoint_file"]),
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
    reader.load_state_dict(
        reader_payload["memory_state_dict"], strict=True
    )
    policy_paths = (
        [
            value.strip()
            for value in args.checkpoints.split(",")
            if value.strip()
        ]
        if args.checkpoints
        else [args.checkpoint or cfg["output"]["checkpoint_file"]]
    )
    policies = []
    dims = None
    for path in policy_paths:
        policy_payload = torch.load(
            resolve(path), map_location="cpu", weights_only=False
        )
        dims = policy_payload["model_config"]
        policy = ActionResidualRefiner(
            d_model=int(cfg.get("d_model", 128)),
            heads=int(cfg.get("heads", 4)),
            dropout=float(cfg.get("dropout", 0.1)),
            action_horizon=int(dims["action_horizon"]),
            action_dim=int(dims["action_dim"]),
            blocks=int(cfg.get("policy_blocks", 2)),
            memory_dim=int(cfg.get("memory_dim", 0)),
        ).to(device)
        policy.load_state_dict(policy_payload["state_dict"], strict=True)
        policy.eval()
        policies.append(policy)
    reader.eval()

    cache_dir = resolve(data_cfg["packed_cache"])
    records_all = list(load_meta(cache_dir)["records"])
    record_by_token = {str(r["token"]): r for r in records_all}
    val_payload = np.load(
        resolve(
            cfg.get(
                "val_pool",
                "outputs/memwam_model/critic_data/policy_val_base.npz",
            )
        ),
        allow_pickle=True,
    )
    tokens = [str(t) for t in val_payload["tokens"].tolist()]
    logs = [str(v) for v in val_payload["logs"].tolist()]
    base_norm = np.asarray(val_payload["base"], dtype=np.float32)
    if args.stride > 1:
        tokens = tokens[:: args.stride]
        logs = logs[:: args.stride]
        base_norm = base_norm[:: args.stride]
    if args.limit > 0:
        tokens = tokens[: args.limit]
        logs = logs[: args.limit]
        base_norm = base_norm[: args.limit]
    records = [record_by_token[t] for t in tokens]
    dataset = InjectionDataset(
        records,
        cache_dir,
        route_bev_path=resolve(data_cfg["route_bev"]),
        agent_tokens_path=resolve(data_cfg["agent_tokens"]),
        visual_features_path=resolve(data_cfg["visual_features"]),
        mode="action",
        require_targets=False,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=64, shuffle=False, num_workers=0
    )
    residuals = {"on": [], "shuffled": []}
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            moved = move_batch(batch, device)
            start = batch_index * 64
            end = min(start + 64, len(tokens))
            base = torch.from_numpy(base_norm[start:end]).to(device)
            for mode in ("on", "shuffled"):
                memory_out = reader(
                    route_bev=moved["route_bev"],
                    agent_features=moved["agent_features"],
                    agent_mask=moved["agent_mask"],
                    proprio=moved["proprio"],
                    context=moved["context"],
                    visual_features=moved["visual_features"],
                    logs=[str(v) for v in batch["log"]],
                    memory_mode=mode,
                    shuffle_seed=int(cfg.get("shuffle_seed", 1234)),
                )
                policy_outputs = []
                for policy in policies:
                    if args.mc_samples > 1:
                        policy.train()
                        samples = torch.stack(
                            [
                                policy(
                                    base,
                                    memory_out["memory_tokens"],
                                    memory_out["memory_token_mask"],
                                )
                                for _ in range(args.mc_samples)
                            ],
                            dim=0,
                        ).mean(dim=0)
                        policy.eval()
                        policy_outputs.append(samples)
                    else:
                        policy_outputs.append(
                            policy(
                                base,
                                memory_out["memory_tokens"],
                                memory_out["memory_token_mask"],
                            )
                        )
                stacked = torch.stack(policy_outputs, dim=0)
                if args.ensemble_mode == "median":
                    policy_sum = stacked.median(dim=0).values
                else:
                    policy_sum = stacked.mean(dim=0)
                residuals[mode].append(policy_sum.cpu().numpy())
    residuals = {
        mode: np.concatenate(value, axis=0)
        for mode, value in residuals.items()
    }
    alphas = (
        [float(value) for value in args.alphas.split(",") if value.strip()]
        if args.alphas
        else [args.alpha]
    )
    items = []
    for i in range(len(tokens)):
        poses = [
            denormalize_action_poses(base_norm[i]).astype(np.float32)
        ]
        for alpha in alphas:
            poses.append(
                denormalize_action_poses(
                    base_norm[i] + alpha * residuals["on"][i]
                ).astype(np.float32)
            )
        poses.append(
            denormalize_action_poses(
                base_norm[i] + alphas[0] * residuals["shuffled"][i]
            ).astype(np.float32)
        )
        items.append((logs[i], tokens[i], poses))
    started = time.time()
    with PdmPool(
        str(cfg.get("pdm_split", "trainval")),
        workers=int(args.workers),
    ) as pool:
        scored = pool.score_many(items)
    print("scoring elapsed", time.time() - started)
    labels = ["base"] + [
        f"on:{alpha}" for alpha in alphas
    ] + [f"shuffled:{alphas[0]}"]
    keys = ["pdms", "nc", "dac", "ep", "ttc", "comfort"]
    results = {}
    for mi, name in enumerate(labels):
        results[name] = {
            key: float(np.mean([row[mi][key] for row in scored]))
            for key in keys
        }
    base_pdms = np.asarray([row[0]["pdms"] for row in scored])
    results["paired"] = {}
    for mi, name in enumerate(labels[1:], start=1):
        pdms = np.asarray([row[mi]["pdms"] for row in scored])
        diff = pdms - base_pdms
        results["paired"][name] = {
            "delta": float(diff.mean()),
            "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        }
    results["tokens"] = len(tokens)
    results["alphas"] = alphas
    print(json.dumps(results, indent=2))
    if args.out:
        out_path = resolve(args.out)
        os.makedirs(
            os.path.dirname(os.path.abspath(out_path)), exist_ok=True
        )
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
