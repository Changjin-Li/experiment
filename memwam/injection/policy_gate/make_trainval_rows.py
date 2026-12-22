"""Write row metadata for running RL action inference on trainval memory tokens."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        default="outputs/injection/action_refiner/trainval_features_high.npz",
    )
    parser.add_argument(
        "--out",
        default="outputs/memwam/memory_policy_gate/trainval_rows.jsonl",
    )
    parser.add_argument("--per-log", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = np.load(args.features, allow_pickle=True)
    tokens = data["tokens"].astype(str)
    logs = data["logs"].astype(str)
    pairs = list(zip(tokens.tolist(), logs.tolist()))
    if int(args.per_log) > 0:
        rng = np.random.default_rng(int(args.seed))
        by_log: dict[str, list[str]] = {}
        for token, log_name in pairs:
            by_log.setdefault(log_name, []).append(token)
        selected = []
        for log_name in sorted(by_log):
            log_tokens = sorted(by_log[log_name])
            if len(log_tokens) > int(args.per_log):
                picks = rng.choice(
                    len(log_tokens), size=int(args.per_log), replace=False
                )
                log_tokens = [log_tokens[i] for i in sorted(picks.tolist())]
            selected.extend((token, log_name) for token in log_tokens)
        pairs = sorted(selected)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for token, log_name in pairs:
            row = {
                "token": token,
                "log": log_name,
                "pdms": 0.0,
                "nc": 0.0,
                "dac": 0.0,
                "ep": 0.0,
                "ttc": 0.0,
                "comfort": 0.0,
            }
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {len(pairs)} rows to {args.out}")


if __name__ == "__main__":
    main()
