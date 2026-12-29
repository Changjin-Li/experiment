"""Build a train-only episodic memory bank for MemWAM."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.memory.episodic.builder import build_memory_bank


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/train_world.yaml"
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--bank_file", default="")
    parser.add_argument("--max_entries", type=int, default=-1)
    parser.add_argument("--limit_batches", type=int, default=-1)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    config_path = resolve(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    build_cfg = dict(config.get("build", {}))
    log_file = resolve(build_cfg.get("log_file", ""))
    summary_file = resolve(build_cfg.get("summary_file", ""))
    log(f"device_config={build_cfg.get('device', 'cuda')}", log_file)
    summary = build_memory_bank(
        config,
        repo_root=REPO_ROOT,
        checkpoint=args.checkpoint,
        bank_file=args.bank_file,
        max_entries=args.max_entries,
        limit_batches=args.limit_batches,
        device=args.device,
        log_fn=lambda message: log(message, log_file),
    )
    summary["config_path"] = config_path
    if summary_file:
        os.makedirs(
            os.path.dirname(os.path.abspath(summary_file)), exist_ok=True
        )
        with open(summary_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    log(
        f"bank entries={summary['stats']['entries']} "
        f"saved={summary['bank_file']}",
        log_file,
    )


if __name__ == "__main__":
    main()
