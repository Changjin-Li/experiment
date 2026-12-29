"""Run causal route-memory retrieval on clip-index frames."""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import argparse
import json
import time

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memory import MemoryConfig, load_memory, retrieve_memory
from memwam.paths import OUTPUTS_ROOT, clip_index_path

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--memory", default="")
    parser.add_argument("--index", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--visual-enabled", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encode-height", type=int, default=384)
    parser.add_argument("--encode-width", type=int, default=672)
    parser.add_argument("--sigma-pos", type=float, default=2.0)
    parser.add_argument("--sigma-yaw", type=float, default=0.15)
    parser.add_argument("--sigma-speed", type=float, default=0.5)
    parser.add_argument("--min-retrieval-score", type=float, default=0.35)
    parser.add_argument("--top-k-prototypes", type=int, default=2)
    parser.add_argument("--max-segment-candidates", type=int, default=1)
    parser.add_argument("--trajectory-modes", type=int, default=4)
    parser.add_argument("--trajectory-mode-distance", type=float, default=1.0)
    parser.add_argument("--trajectory-mode-speed-weight", type=float, default=0.5)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory_path = args.memory or os.path.join(
        OUTPUTS_ROOT, "memory", "trainval_3d_ssm_unified", "memory_index.json"
    )
    index_path = args.index or clip_index_path("test")
    out_dir = args.out or os.path.join(OUTPUTS_ROOT, "memory", "retrieval_test")
    os.makedirs(out_dir, exist_ok=True)
    memory = load_memory(memory_path)
    with open(index_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    config_values = dict(memory.get("config", {}))
    config_values.update(vars(args))
    config = MemoryConfig.from_mapping(config_values)
    log(
        f"memory={memory_path} segments={len(memory.get('segments', {}))} "
        f"index={index_path} limit={args.limit} visual={bool(args.visual_enabled)}"
    )

    encoder = None
    if args.visual_enabled:
        import torch

        from memwam.memory.encoding import build_vae, encode_clip

        torch.set_num_threads(1)
        vae = build_vae(args.device)
        size = (args.encode_height, args.encode_width)

        def encoder(path: str):
            _, signature = encode_clip(
                vae,
                [path],
                size=size,
                device=args.device,
                workers=1,
            )
            return signature

    rows = []
    queried = 0
    visited = 0
    for log_name in sorted(raw):
        for entry in raw[log_name]:
            visited += 1
            if (visited - 1) % max(args.stride, 1) != 0:
                continue
            if args.limit and queried >= args.limit:
                break
            query = {
                "pose": entry["pose"][:3],
                "ego": entry["ego"],
                "cmd": entry["cmd"],
            }
            signature = None
            if encoder is not None and entry.get("path"):
                signature = encoder(entry["path"])
            result = retrieve_memory(memory, query, config, query_signature=signature)
            rows.append(
                {
                    "token": entry["token"],
                    "log": log_name,
                    "segment_key": result["segment_key"],
                    "abstain": result["abstain"],
                    "confidence": result["confidence"],
                    "current_progress": result.get("current_progress"),
                    "retime": result.get("retime"),
                    "prototypes": result.get("prototypes", []),
                    "trajectory_modes": result.get("trajectory_modes", []),
                    "segment_candidates": result.get("segment_candidates", []),
                }
            )
            queried += 1
            if queried % 50 == 0:
                log(f"queried={queried}")
        if args.limit and queried >= args.limit:
            break

    rows_path = os.path.join(out_dir, "rows.jsonl")
    with open(rows_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    abstained = sum(1 for row in rows if row["abstain"])
    scores = [row["confidence"]["retrieval_score"] for row in rows]
    summary = {
        "n_queries": len(rows),
        "n_abstain": abstained,
        "abstain_rate": round(abstained / max(len(rows), 1), 4),
        "mean_retrieval_score": round(sum(scores) / max(len(scores), 1), 6),
        "mean_matched_segments": round(
            sum(1 for row in rows if row["segment_key"] is not None) / max(len(rows), 1), 4
        ),
        "memory": memory_path,
        "index": index_path,
    }
    save_json(os.path.join(out_dir, "summary.json"), summary, config=vars(args))
    log(json.dumps(summary))

if __name__ == "__main__":
    main()
