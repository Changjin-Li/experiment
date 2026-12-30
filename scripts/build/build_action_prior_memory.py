"""Build action-prior prototype memory."""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.memory.prototype.action_prior_builder import (
    build_action_prior_memory,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/action_prior_memory.yaml"
    )
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    config_path = (
        args.config
        if os.path.isabs(args.config)
        else os.path.join(REPO_ROOT, args.config)
    )
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.device:
        config.setdefault("action_prior", {})["device"] = args.device
    summary = build_action_prior_memory(config, repo_root=REPO_ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
