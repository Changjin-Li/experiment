"""Combine full-navtest video and action memory-injection metrics into one report."""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json


def resolve_path(value: str) -> str:
    if not value:
        return ""
    return value if os.path.isabs(value) else os.path.join(REPO_ROOT, value)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--video-summary",
        default=(
            "outputs/evaluation/navtest_video_posterior/summary.json;"
            "outputs/evaluation/navtest_video/summary.json"
        ),
    )
    parser.add_argument(
        "--action-summary",
        default="outputs/evaluation/navtest_action_posterior/summary_pdm.json",
    )
    parser.add_argument(
        "--out", default="outputs/evaluation/navtest_dual_memory/summary.json"
    )
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    video_path = ""
    video_source = ""
    for candidate in str(args.video_summary).split(";"):
        path = resolve_path(candidate.strip())
        if path and os.path.isfile(path):
            video_path = path
            video_source = candidate.strip()
            break
    action_path = resolve_path(args.action_summary)
    report = {
        "split": "navtest",
        "official_tokens": 12146,
        "video": None,
        "action": None,
        "visualization": {},
    }
    if video_path:
        video = load_json(video_path)
        full = video.get("full", {})
        subset = video.get("memory_subset", {})
        report["video"] = {
            "source": video_source,
            "n_scored": video.get("n_scored"),
            "n_memory": video.get("n_memory"),
            "full": {
                "psnr": full.get("guide", {}).get("psnr"),
                "ssim": full.get("guide", {}).get("ssim"),
                "lpips": full.get("guide", {}).get("lpips"),
                "paired": full.get("paired", {}),
            },
            "memory_subset": {
                "psnr": subset.get("guide", {}).get("psnr"),
                "ssim": subset.get("guide", {}).get("ssim"),
                "lpips": subset.get("guide", {}).get("lpips"),
                "paired": subset.get("paired", {}),
            },
        }
    if os.path.isfile(action_path):
        action = load_json(action_path)
        report["action"] = {
            "source": args.action_summary,
            "official_tokens": action.get("official_tokens"),
            "predictions": action.get("predictions"),
            "scored": action.get("scored"),
            "failed": action.get("failed"),
            "metrics": {
                key: action.get(key)
                for key in ("pdms", "nc", "dac", "ep", "ttc", "comfort", "ddc")
            },
        }
    out_path = resolve_path(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_json(out_path, report, config=vars(args))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
