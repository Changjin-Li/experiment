"""Build candidate-conditioned memory BEV risk features for the action policy."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.memflow.action_utils import denormalize_action_poses
from memwam.memflow.action.safe_action_policy import (
    BEV_RISK_FEATURE_NAMES,
    build_bev_risk_features,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--route_bev", default="")
    parser.add_argument("--base_npz", default="")
    parser.add_argument("--base_key", default="baseline_norm")
    parser.add_argument("--candidate_betas", default="0.0,0.15,0.30,0.50")
    parser.add_argument("--out", default="")
    parser.add_argument("--chunk_size", type=int, default=2048)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for required_name in ("route_bev", "base_npz", "out"):
        if not getattr(args, required_name):
            raise ValueError(f"--{required_name} or config value is required")
    for name in ("route_bev", "base_npz", "out"):
        setattr(args, name, resolve(getattr(args, name)))
    betas = np.asarray(
        [float(item) for item in str(args.candidate_betas).split(",") if item.strip()],
        dtype=np.float32,
    )
    base_payload = np.load(args.base_npz, allow_pickle=True)
    base_tokens = [str(token) for token in base_payload["tokens"].tolist()]
    base_values = np.asarray(base_payload[args.base_key], dtype=np.float32)
    if args.base_key == "baseline_norm":
        base_phys = denormalize_action_poses(base_values).astype(np.float32)
    else:
        base_phys = base_values.astype(np.float32)
    bev_payload = np.load(args.route_bev, allow_pickle=True)
    bev_tokens = [str(token) for token in bev_payload["tokens"].tolist()]
    bev_index = {token: index for index, token in enumerate(bev_tokens)}
    route_bev = np.asarray(bev_payload["route_bev"], dtype=np.float16)
    features = np.zeros(
        (len(base_tokens), len(betas), len(BEV_RISK_FEATURE_NAMES)),
        dtype=np.float32,
    )
    present = 0
    missing = []
    started = time.time()
    for offset in range(0, len(base_tokens), int(args.chunk_size)):
        end = min(offset + int(args.chunk_size), len(base_tokens))
        rows = []
        out_rows = []
        for token_index in range(offset, end):
            bev_row = bev_index.get(base_tokens[token_index])
            if bev_row is None:
                missing.append(base_tokens[token_index])
                continue
            rows.append(bev_row)
            out_rows.append(token_index)
        if not rows:
            continue
        chunk_bev = route_bev[np.asarray(rows, dtype=np.int64)].astype(np.float32)
        chunk_base = base_phys[np.asarray(out_rows, dtype=np.int64)]
        chunk_features = build_bev_risk_features(chunk_bev, chunk_base, betas)
        features[np.asarray(out_rows, dtype=np.int64)] = chunk_features
        present += len(rows)
        log(
            f"built {end}/{len(base_tokens)} present={present} "
            f"elapsed={time.time() - started:.0f}s"
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        tokens=np.asarray(base_tokens),
        features=features.astype(np.float32),
        candidate_betas=betas,
        feature_names=np.asarray(BEV_RISK_FEATURE_NAMES),
    )
    log(
        f"wrote {args.out} tokens={len(base_tokens)} present={present} "
        f"missing={len(missing)}"
    )


if __name__ == "__main__":
    main()
