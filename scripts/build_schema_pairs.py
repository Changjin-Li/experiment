"""Build (place, memory visit, target visit) pairs with static schema features.

For every place that was visited more than once, each target visit is paired with
the train-split visit whose clip signature is closest to the place mean.  The
static descriptor of :mod:`dcrm.rfwm.injection.features` is computed here from
the place index, the revisit metadata and the memory bank only -- never from the
target visit's future -- so the gate cannot see the answer it is trained on.

The bank is the output of ``scripts/encode_place_visits.py``: one
``{log}_{token}_s1.npz`` per visit holding the VAE latent clip and the pooled
scene signature.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.experiments.config import apply_defaults
from dcrm.paths import PLACE_LATENTS_DIR, RFWM_DATA, clip_index_path, place_index_path
from dcrm.rfwm.injection.features import (
    FEATURE_NAMES,
    cosine,
    feature_vector,
    place_consistency,
    pose_residual,
    speed_ratio,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def bank_index(bank_dir: str) -> dict[tuple[str, str], str]:
    """Map ``(log, token) -> npz path`` for every encoded visit clip."""
    index = {}
    for path in glob.glob(os.path.join(bank_dir, "*_s1.npz")):
        stem = os.path.basename(path)[: -len("_s1.npz")]
        try:
            log_name, token = stem.rsplit("_", 1)
        except ValueError:
            continue
        index[(log_name, token)] = path
    return index


def visit_meta(index: dict, visits: list[dict]) -> dict[tuple[str, str], dict]:
    """Keep only ``cmd`` / speed / timestamp for the tokens the place index uses."""
    wanted = {(visit["log"], str(visit["token"])) for visit in visits}
    meta = {}
    for log_name, frames in index.items():
        for frame in frames:
            key = (log_name, str(frame["token"]))
            if key in wanted:
                ego = np.asarray(frame["ego"], dtype=np.float64)
                command = [float(value) for value in frame["cmd"]]
                meta[key] = {
                    "cmd": tuple(int(value) for value in frame["cmd"]),
                    "speed": float(np.linalg.norm(ego[:2])),
                    "ts": float(frame["ts"]) / 1e6 if "ts" in frame else 0.0,
                    # [vx, vy, ax, ay, command(4)] -- the layout the frozen model's
                    # proprio encoder was trained on.
                    "proprio": [float(value) for value in ego[:4]] + command,
                }
    return meta


def signature(path: str) -> np.ndarray:
    with np.load(path) as data:
        scene_token = np.asarray(data["scene_token"], dtype=np.float32)
    return scene_token.reshape(-1)


def gather_visits(info: dict, bank: dict) -> list[dict]:
    """Visits that have an encoded clip, in place-index order (same as the encoder)."""
    visits = []
    for visit in info["visits"]:
        key = (str(visit["log"]), str(visit["token"]))
        if key in bank:
            visits.append({**visit, "key": key})
    return visits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-split", default="trainval")
    parser.add_argument("--memory-split", default="trainval")
    parser.add_argument("--target-places", default="")
    parser.add_argument("--memory-places", default="")
    parser.add_argument("--target-index", default="")
    parser.add_argument("--memory-index", default="")
    parser.add_argument("--bank", default=PLACE_LATENTS_DIR)
    parser.add_argument("--out", default="")
    parser.add_argument("--min-exposures", type=int, default=2)
    parser.add_argument("--max-visits-per-place", type=int, default=6)
    parser.add_argument("--max-pairs-per-place", type=int, default=3)
    parser.add_argument("--max-places", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    target_places = args.target_places or place_index_path(args.target_split)
    memory_places = args.memory_places or place_index_path(args.memory_split)
    target_index = args.target_index or clip_index_path(args.target_split)
    memory_index = args.memory_index or clip_index_path(args.memory_split)
    out = args.out or os.path.join(
        RFWM_DATA, f"schema_pairs_{args.target_split}_mem-{args.memory_split}.json"
    )

    bank = bank_index(args.bank)
    log(f"bank clips={len(bank)} dir={args.bank}")
    with open(target_places, "r", encoding="utf-8") as handle:
        target_data = json.load(handle)["places"]
    same_split = args.target_split == args.memory_split
    if same_split:
        memory_data = target_data
    else:
        with open(memory_places, "r", encoding="utf-8") as handle:
            memory_data = json.load(handle)["places"]

    keys = []
    for key, info in sorted(target_data.items()):
        if key not in memory_data:
            continue
        if memory_data[key]["exposures"] < args.min_exposures:
            continue
        if not gather_visits(info, bank) or not gather_visits(memory_data[key], bank):
            continue
        keys.append(key)
    if args.max_places and len(keys) > args.max_places:
        stride = max(len(keys) // args.max_places, 1)
        keys = keys[::stride][: args.max_places]
    log(
        f"places={len(keys)} (target={args.target_split} memory={args.memory_split})"
    )

    needed = [visit for key in keys for visit in target_data[key]["visits"]]
    needed += [visit for key in keys for visit in memory_data[key]["visits"]]
    log("reading visit metadata")
    meta = visit_meta(json.load(open(target_index, "r", encoding="utf-8")), needed)
    if not same_split:
        meta.update(visit_meta(json.load(open(memory_index, "r", encoding="utf-8")), needed))

    rng = np.random.default_rng(args.seed)
    records = []
    skipped = {"no_bank": 0, "no_meta": 0}
    signature_cache: dict[tuple[str, str], np.ndarray] = {}

    def cached_signature(key: tuple[str, str]) -> np.ndarray:
        if key not in signature_cache:
            signature_cache[key] = signature(bank[key])
        return signature_cache[key]

    for key in keys:
        target_visits = gather_visits(target_data[key], bank)[: args.max_visits_per_place]
        memory_visits = gather_visits(memory_data[key], bank)[: args.max_visits_per_place]
        if not target_visits or not memory_visits:
            skipped["no_bank"] += 1
            continue
        signatures = {visit["key"]: cached_signature(visit["key"]) for visit in memory_visits}
        mean_signature = np.mean(list(signatures.values()), axis=0)
        kappa = place_consistency(list(signatures.values()))
        ordered = list(target_visits)
        rng.shuffle(ordered)
        made = 0
        for target in ordered:
            if made >= args.max_pairs_per_place:
                break
            target_meta = meta.get(target["key"])
            if target_meta is None:
                skipped["no_meta"] += 1
                continue
            candidates = [
                visit
                for visit in memory_visits
                if not (same_split and visit["key"] == target["key"])
            ]
            if not candidates:
                continue
            memory = max(
                candidates,
                key=lambda visit: cosine(signatures[visit["key"]], mean_signature),
            )
            memory_meta = meta.get(memory["key"])
            if memory_meta is None:
                skipped["no_meta"] += 1
                continue
            gap = abs(memory_meta["ts"] - target_meta["ts"]) if target_meta["ts"] else 0.0
            dpos, dyaw = pose_residual(memory["pose"], target["pose"])
            memory_signature = signatures[memory["key"]]
            target_signature = cached_signature(target["key"])
            features = feature_vector(
                cos_mem_cur=cosine(memory_signature, target_signature),
                dpos=dpos,
                dyaw=dyaw,
                log_ratio=speed_ratio(memory_meta["speed"], target_meta["speed"]),
                gap_seconds=gap,
                exposures=int(memory_data[key]["exposures"]),
                kappa=kappa,
                target_speed=target_meta["speed"],
                command_match=memory_meta["cmd"] == target_meta["cmd"],
            )
            records.append(
                {
                    "place": key,
                    "exposure": int(memory_data[key]["exposures"]),
                    "kappa": round(float(kappa), 4),
                    "dpos": round(float(dpos), 4),
                    "dyaw": round(float(dyaw), 4),
                    "memory": {
                        "log": memory["log"],
                        "token": memory["token"],
                        "path": bank[memory["key"]],
                    },
                    "target": {
                        "log": target["log"],
                        "token": target["token"],
                        "path": bank[target["key"]],
                    },
                    "features": [float(value) for value in features],
                    "gap_days": round(gap / 86400.0, 4),
                    "same_log": bool(memory["log"] == target["log"]),
                    "proprio": [float(value) for value in target_meta["proprio"]],
                }
            )
            made += 1

    payload = {
        "target_split": args.target_split,
        "memory_split": args.memory_split,
        "feature_names": FEATURE_NAMES,
        "config": {key: value for key, value in vars(args).items() if key != "config"},
        "stats": {
            "n_pairs": len(records),
            "n_places": len({record["place"] for record in records}),
            "skipped": skipped,
        },
        "records": records,
    }
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    log(f"pairs={len(records)} places={payload['stats']['n_places']} -> {out}")


if __name__ == "__main__":
    main()
