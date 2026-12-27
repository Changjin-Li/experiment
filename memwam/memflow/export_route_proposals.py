"""Export planner proposals and context features for verifier training/eval."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.memflow.data import load_packed_records
from memwam.memflow.route_planner import RouteGroundedPlanner
from memwam.memflow.route_planner_data import (
    RoutePlannerDataset,
    load_planner_records,
)
from memwam.memflow.train_route_planner import model_inputs, move_batch


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("trainval", "navtest"), required=True)
    parser.add_argument("--visual_tokens", required=True)
    parser.add_argument("--route_candidates", required=True)
    parser.add_argument("--route_bev_sidecar", required=True)
    parser.add_argument("--retrieval_sidecar", required=True)
    parser.add_argument("--packed_cache", default="/tmp/memflow_packed")
    parser.add_argument("--records", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name in (
        "checkpoint",
        "visual_tokens",
        "route_candidates",
        "route_bev_sidecar",
        "retrieval_sidecar",
        "out",
        "records",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    device = torch.device(args.device)
    if args.split == "trainval":
        records = load_packed_records(args.packed_cache)
    else:
        records = load_planner_records(
            args.records or os.path.join(REPO_ROOT, "outputs/memflow/navtest_records.json")
        )
        for index, record in enumerate(records):
            record.setdefault("visual_index", index)
    dataset = RoutePlannerDataset(
        records,
        split=args.split,
        visual_tokens=args.visual_tokens,
        route_candidates=args.route_candidates,
        route_bev_sidecar=args.route_bev_sidecar,
        retrieval_sidecar=args.retrieval_sidecar,
        packed_cache=args.packed_cache,
    )
    loader = DataLoader(
        dataset,
        batch_size=max(int(args.batch_size), 1),
        shuffle=False,
        num_workers=max(int(args.num_workers), 0),
        pin_memory=True,
    )
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = RouteGroundedPlanner(**payload["config"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    count = len(records)
    tokens = []
    waypoints = []
    yaw = []
    utility = []
    valid = []
    memory_pool = []
    targets = []
    candidate_meta = []
    proprio_list = []
    context_list = []
    quality_list = []
    static_list = []
    behavior_list = []
    mode_weight_list = []
    indices = {"mean_index": None, "soft_mean_index": None, "route_count": None}
    started = time.time()
    for step, batch in enumerate(loader):
        tokens.extend(list(batch["token"]))
        targets.append(batch["target_physical"][:, :, :2].float().numpy())
        candidate_meta.append(batch["cand_features"].float().numpy())
        proprio_list.append(batch["proprio"].float().numpy())
        context_list.append(batch["context"].float().numpy())
        quality_list.append(batch["quality"].float().numpy())
        static_list.append(batch["static_features"].float().numpy())
        behavior_list.append(batch["behavior_features"].float().numpy())
        mode_weight_list.append(batch["action_mode_weights"].float().numpy())
        batch_dev = move_batch(batch, device)
        with torch.no_grad():
            with torch.autocast(
                device_type="cuda" if str(device).startswith("cuda") else "cpu",
                dtype=torch.bfloat16,
                enabled=str(device).startswith("cuda"),
            ):
                out = model(**model_inputs(batch_dev))
        waypoints.append(out["all_waypoints"].float().cpu().numpy().astype(np.float16))
        yaw.append(out["all_yaw"].float().cpu().numpy().astype(np.float16))
        utility.append(out["all_utility"].float().cpu().numpy().astype(np.float32))
        valid.append(out["proposal_valid"].cpu().numpy())
        memory_pool.append(
            out["memory_pool"].float().cpu().numpy().astype(np.float16)
        )
        indices["mean_index"] = int(out["mean_index"])
        indices["soft_mean_index"] = int(out["soft_mean_index"])
        indices["route_count"] = int(out["route_proposal_count"])
        if (step + 1) % 50 == 0 or (step + 1) * int(args.batch_size) >= count:
            log(
                f"exported {min((step + 1) * int(args.batch_size), count)}/{count} "
                f"elapsed={time.time() - started:.0f}s"
            )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(tokens),
        waypoints=np.concatenate(waypoints, axis=0),
        yaw=np.concatenate(yaw, axis=0),
        utility=np.concatenate(utility, axis=0),
        valid=np.concatenate(valid, axis=0),
        memory_pool=np.concatenate(memory_pool, axis=0),
        targets=np.concatenate(targets, axis=0),
        candidate_meta=np.concatenate(candidate_meta, axis=0),
        proprio=np.concatenate(proprio_list, axis=0),
        context=np.concatenate(context_list, axis=0),
        quality=np.concatenate(quality_list, axis=0),
        static_features=np.concatenate(static_list, axis=0),
        behavior_features=np.concatenate(behavior_list, axis=0),
        action_mode_weights=np.concatenate(mode_weight_list, axis=0),
        mean_index=np.asarray(indices["mean_index"]),
        soft_mean_index=np.asarray(indices["soft_mean_index"]),
        route_count=np.asarray(indices["route_count"]),
    )
    log(f"wrote {args.out} elapsed={time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
