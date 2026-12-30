"""Build route-level static structure memory prototypes."""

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

from memwam.memory.prototype.builders import build_static_structure_memory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/memwam/build_prototype_memory.yaml"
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
        config.setdefault("static_structure", {})["device"] = args.device
    summary = build_static_structure_memory(config, repo_root=REPO_ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
