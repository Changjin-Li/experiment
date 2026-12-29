"""Build the layered route-memory index from a training-split clip index."""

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
from memwam.memory import MemoryConfig, build_memory, save_memory
from memwam.paths import OUTPUTS_ROOT, clip_index_path

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--index", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--max-logs", type=int, default=0)
    parser.add_argument("--visual-enabled", type=int, default=1)
    parser.add_argument("--visual-storage", choices=("latent", "paths"), default="latent")
    parser.add_argument("--max-visual-candidates", type=int, default=6)
    parser.add_argument("--max-structure-visits", type=int, default=3)
    parser.add_argument("--structure-bands", type=int, default=4)
    parser.add_argument("--structure-weight", type=float, default=0.9)
    parser.add_argument("--structure-band-decay", type=float, default=1.0)
    parser.add_argument("--structure-variance-tau", type=float, default=4.0)
    parser.add_argument("--structure-consistency-tau", type=float, default=4.0)
    parser.add_argument("--appearance-pool", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encode-height", type=int, default=384)
    parser.add_argument("--encode-width", type=int, default=672)
    parser.add_argument("--encode-workers", type=int, default=32)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--frame-dt", type=float, default=0.5)
    parser.add_argument("--segment-length-m", type=float, default=24.0)
    parser.add_argument("--cell-size", type=float, default=20.0)
    parser.add_argument("--heading-bins", type=int, default=16)
    parser.add_argument("--min-entry-speed", type=float, default=1.0)
    parser.add_argument("--min-progress-coverage", type=float, default=0.8)
    parser.add_argument("--min-visits-per-segment", type=int, default=1)
    parser.add_argument("--max-visits-per-segment", type=int, default=12)
    parser.add_argument("--max-prototypes", type=int, default=4)
    parser.add_argument("--appearance-threshold", type=float, default=0.85)
    parser.add_argument("--huber-scale", type=float, default=1.0)
    parser.add_argument("--consistency-sigma-x", type=float, default=1.0)
    parser.add_argument("--consistency-sigma-yaw", type=float, default=0.15)
    parser.add_argument("--consistency-sigma-speed", type=float, default=0.5)
    parser.add_argument("--min-visits-for-confidence", type=float, default=2.0)
    parser.add_argument("--single-visit-std-x", type=float, default=0.75)
    parser.add_argument("--single-visit-std-z", type=float, default=0.75)
    parser.add_argument("--single-visit-std-yaw", type=float, default=0.10)
    parser.add_argument("--single-visit-std-curvature", type=float, default=0.03)
    parser.add_argument("--single-visit-speed-sigma", type=float, default=1.0)
    parser.add_argument("--trajectory-modes", type=int, default=4)
    parser.add_argument("--trajectory-mode-distance", type=float, default=1.0)
    parser.add_argument("--trajectory-mode-speed-weight", type=float, default=0.5)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    index_path = args.index or clip_index_path("trainval")
    out_dir = args.out or os.path.join(OUTPUTS_ROOT, "memory", "trainval_layered")
    os.makedirs(out_dir, exist_ok=True)
    with open(index_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if args.max_logs > 0:
        names = sorted(raw)[: args.max_logs]
        raw = {name: raw[name] for name in names}
    log(
        f"index={index_path} logs={len(raw)} entries={sum(len(v) for v in raw.values())} "
        f"visual={bool(args.visual_enabled)}"
    )

    encode_fn = None
    if args.visual_enabled and args.visual_storage == "latent":
        import torch

        from memwam.memory.encoding import build_vae, encode_clip

        torch.set_num_threads(1)
        vae = build_vae(args.device)
        size = (args.encode_height, args.encode_width)

        def encode_fn(paths: list[str]):
            return encode_clip(
                vae,
                paths,
                size=size,
                device=args.device,
                workers=args.encode_workers,
            )

    config = MemoryConfig.from_mapping(vars(args))
    clips_dir = (
        os.path.join(out_dir, "clips")
        if args.visual_enabled and args.visual_storage == "latent"
        else None
    )
    started = time.time()
    memory = build_memory(raw, config, encode_fn=encode_fn, clips_dir=clips_dir)
    index_out = save_memory(memory, out_dir)
    summary = {
        "index": index_path,
        "out": out_dir,
        "stats": memory["stats"],
        "seconds": round(time.time() - started, 1),
    }
    save_json(os.path.join(out_dir, "summary.json"), summary, config=vars(args))
    log(
        f"segments={memory['stats']['n_segments']} visits={memory['stats']['n_visits']} "
        f"prototypes={memory['stats']['n_prototypes']} -> {index_out}"
    )

if __name__ == "__main__":
    main()
