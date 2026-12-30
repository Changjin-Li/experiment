"""Evaluate action-prior prototype memory on held-out validation."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.memory.prototype.action_prior_builder import _evaluate
from memwam.memory.prototype.builders import _split_records
from memwam.memory.prototype.dataset import PrototypeDataset
from memwam.model.memory.action_prior import ActionPriorPrototypeMemory


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/action_prior_memory.yaml"
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--top_m", type=int, default=4)
    parser.add_argument("--shuffle_seed", type=int, default=1234)
    parser.add_argument("--device", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with open(resolve(args.config), "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = dict(config.get("action_prior", {}))
    checkpoint = args.checkpoint or cfg.get("output", {}).get(
        "checkpoint_file", ""
    )
    payload = torch.load(
        resolve(checkpoint), map_location="cpu", weights_only=False
    )
    saved = dict(payload["config"])
    dims = dict(saved["model"])
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(
        device_name
        if device_name.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    model = ActionPriorPrototypeMemory(
        d_model=int(saved["d_model"]),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.05)),
        key_dim=int(saved["key_dim"]),
        num_blocks=int(cfg.get("num_blocks", 2)),
        num_prototypes=int(saved["num_prototypes"]),
        num_modes=int(saved["num_modes"]),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        visual_dim=int(dims.get("visual_dim", 7055)),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
        sinkhorn_iterations=int(cfg.get("sinkhorn_iterations", 3)),
        temperature=float(saved.get("temperature", 0.1)),
        bandwidth=float(
            saved.get("bandwidth", cfg.get("bandwidth", 0.12))
        ),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    _, val_records, cache_dir, data_cfg = _split_records(config, REPO_ROOT)
    val_dataset = PrototypeDataset(
        val_records,
        cache_dir,
        route_bev_path=resolve(data_cfg.get("route_bev", "")),
        agent_tokens_path=resolve(data_cfg.get("agent_tokens", "")),
        visual_features_path=resolve(
            data_cfg.get("visual_features", "")
        ),
        mode="strategy",
    )
    loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=max(int(cfg.get("batch_size", 128)), 1),
        shuffle=False,
        num_workers=0,
    )
    metrics = _evaluate(
        model,
        loader,
        device,
        top_m=args.top_m,
        shuffle_seed=args.shuffle_seed,
    )
    summary = {
        "checkpoint": resolve(checkpoint),
        "val_records": len(val_records),
        "top_m": args.top_m,
        "metrics": metrics,
    }
    out = args.out or cfg.get("output", {}).get(
        "eval_summary_file",
        "outputs/memwam_model/summaries/eval_action_prior_memory.json",
    )
    out = resolve(out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
