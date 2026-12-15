"""Build schema-style memory pairs for the full navtest video evaluation.

The video-side memory gate is trained and evaluated (56-place test pairs) with
the retrieval rule of ``scripts/build_schema_pairs.py``: for each place, the
remembered visit is the one whose clip signature is closest to the place mean
among the encoded trainval visits (up to six).  This script extends that pairing
to every navtest scene that has a remembered visit (the 11,273 scenes of
``action_pairs_eval_navtest.json``) without hand-authoring a new policy:

* candidate memory visits are the first six valid (9-frame) trainval visits of
  the target's grid place, in place-index order;
* their signatures are computed by encoding the first frame only, which is
  bit-identical to the first latent frame of the 9-frame clip (verified by the
  Wan causal VAE); the selected visit's full clip is then encoded for injection;
* target signatures use the same first-frame encoding; the 9-dimensional
  descriptor and kappa follow ``dcrm.rfwm.injection.features.feature_vector``
  exactly as in ``build_schema_pairs.py``.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import time

import numpy as np
import torch

from dcrm.experiments.video_memory import build_vae, encode_clips, preprocess_many, save_npz
from dcrm.experiments.video_memory import _split_scene_token
from dcrm.paths import (
    RFWM_CACHE_ROOT,
    RFWM_DATA,
    clip_index_path,
    place_index_path,
)
from dcrm.rfwm.injection.features import (
    FEATURE_NAMES,
    cosine,
    feature_vector,
    place_consistency,
    pose_residual,
    speed_ratio,
)
from dcrm.rfwm.route.matcher import grid_place_id

FRAME_SIZE = (384, 672)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def encode_signatures(
    entries: list[tuple[str, str, str]], vae, device: str, batch: int = 64, workers: int = 64
) -> dict:
    """Map ``(kind, id) -> pooled first-frame signature`` for ``(kind, id, path)`` entries."""
    signatures = {}
    started = time.time()
    for offset in range(0, len(entries), batch):
        chunk = entries[offset : offset + batch]
        tensors = preprocess_many(
            [{"path": path} for _, _, path in chunk], FRAME_SIZE, workers=workers
        )
        for (kind, key, _), tensor in zip(chunk, tensors):
            with torch.no_grad():
                first = tensor.unsqueeze(1).to(device=device, dtype=torch.bfloat16)
                latent = vae.encode([first], device=device)
            signatures[(kind, key)] = _split_scene_token(latent[0])
        done = offset + len(chunk)
        if done % (batch * 8) == 0 or done == len(entries):
            elapsed = time.time() - started
            log(
                f"signatures {done}/{len(entries)} {elapsed:.0f}s "
                f"{done / max(elapsed, 1e-9):.1f} frames/s"
            )
    return signatures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action-pairs", default=os.path.join(RFWM_DATA, "action_pairs_eval_navtest.json")
    )
    parser.add_argument("--target-index", default=clip_index_path("test"))
    parser.add_argument("--memory-index", default=clip_index_path("trainval"))
    parser.add_argument("--memory-places", default=place_index_path("trainval"))
    parser.add_argument(
        "--old-bank", default=os.path.join(RFWM_CACHE_ROOT, "schema_bank_navtest_mem")
    )
    parser.add_argument(
        "--bank-out", default=os.path.join(RFWM_CACHE_ROOT, "schema_bank_navtest_video")
    )
    parser.add_argument(
        "--out", default=os.path.join(RFWM_DATA, "schema_pairs_test_mem-trainval_full.json")
    )
    parser.add_argument("--max-visits-per-place", type=int, default=6)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--batch-clips", type=int, default=16)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.bank_out, exist_ok=True)

    with open(args.action_pairs, "r", encoding="utf-8") as handle:
        action = json.load(handle)
    records = action["records"]
    if args.limit:
        records = records[: args.limit]
    log(f"target scenes={len(records)}")

    with open(args.target_index, "r", encoding="utf-8") as handle:
        target_raw = json.load(handle)
    target_frames = {}
    wanted_tokens = {record["token"] for record in records}
    for log_name, frames in target_raw.items():
        for k, frame in enumerate(frames):
            token = str(frame["token"])
            if token in wanted_tokens:
                target_frames[token] = (log_name, k, frame, len(frames))
    if len(target_frames) != len(wanted_tokens):
        raise KeyError("some target tokens are missing from the target clip index")
    log(f"target frames resolved={len(target_frames)}")

    with open(args.memory_places, "r", encoding="utf-8") as handle:
        places_data = json.load(handle)
    places = places_data["places"]
    cell = float(places_data.get("cell_size", 20.0))
    bins = int(places_data.get("heading_bins", 8))

    target_place = {}
    for record in records:
        token = record["token"]
        _, _, frame, _ = target_frames[token]
        pose = np.asarray(frame["pose"][:3], dtype=np.float64)
        key = grid_place_id(pose[0], pose[1], pose[2], cell, bins)
        if key != record["place"]:
            raise ValueError(f"place mismatch for {token}: {key} != {record['place']}")
        target_place[token] = key
    used_places = sorted(set(target_place.values()))
    log(f"used places={len(used_places)}")
    missing_places = [place for place in used_places if place not in places]
    if missing_places:
        raise KeyError(f"missing memory places: {missing_places[:3]}")

    with open(args.memory_index, "r", encoding="utf-8") as handle:
        memory_raw = json.load(handle)
    wanted_visits = collections.defaultdict(set)
    for place in used_places:
        for visit in places[place]["visits"]:
            wanted_visits[visit["log"]].add(str(visit["token"]))
    memory_positions = {}
    for log_name, frames in memory_raw.items():
        tokens = wanted_visits.get(log_name)
        if not tokens:
            continue
        for k, frame in enumerate(frames):
            token = str(frame["token"])
            if token in tokens:
                memory_positions[(log_name, token)] = (k, frame, len(frames))
    log(f"memory visit frames resolved={len(memory_positions)}")

    place_candidates = {}
    for place in used_places:
        candidates = []
        for visit in places[place]["visits"]:
            key = (visit["log"], str(visit["token"]))
            found = memory_positions.get(key)
            if found is None:
                continue
            k, frame, length = found
            if k + args.frames > length:
                continue
            candidates.append((key, k, frame))
            if len(candidates) >= args.max_visits_per_place:
                break
        if not candidates:
            raise ValueError(f"no valid memory candidates for place {place}")
        place_candidates[place] = candidates
    log(
        "candidates: places={} total={} min={} max={}".format(
            len(place_candidates),
            sum(len(v) for v in place_candidates.values()),
            min(len(v) for v in place_candidates.values()),
            max(len(v) for v in place_candidates.values()),
        )
    )

    signature_entries = []
    seen_candidates = set()
    for place in used_places:
        for (key, k, _) in place_candidates[place]:
            if key in seen_candidates:
                continue
            seen_candidates.add(key)
            log_name, token = key
            path = memory_raw[log_name][k]["path"]
            signature_entries.append(("memory", f"{log_name}|{token}", path))
    for token in sorted(wanted_tokens):
        log_name, k, frame, _ = target_frames[token]
        signature_entries.append(("target", token, frame["path"]))
    log(f"signature frames={len(signature_entries)}")

    vae = build_vae("cuda")
    signatures = encode_signatures(signature_entries, vae, "cuda")

    # Optional sanity check: the first-frame encoding must equal the full clip's
    # first latent frame signature already stored in the old memory bank.
    checked = 0
    max_diff = 0.0
    for (kind, key), signature in signatures.items():
        if kind != "memory":
            continue
        log_name, token = key.split("|", 1)
        old_path = os.path.join(args.old_bank, f"{log_name}_{token}_s1.npz")
        if log_name and token and os.path.exists(old_path):
            with np.load(old_path) as data:
                stored = np.asarray(data["scene_token"], dtype=np.float32)
            max_diff = max(max_diff, float(np.abs(stored - signature).max()))
            checked += 1
            if checked >= 5:
                break
    log(f"signature cross-check clips={checked} max_abs_diff={max_diff:.6g}")

    place_selection = {}
    for place in used_places:
        candidates = place_candidates[place]
        candidate_signatures = [
            signatures[("memory", f"{key[0]}|{key[1]}")] for key, _, _ in candidates
        ]
        signatures_flat = [sig.reshape(-1) for sig in candidate_signatures]
        mean_signature = np.mean(signatures_flat, axis=0)
        kappa = place_consistency(signatures_flat)
        chosen = max(
            range(len(candidates)),
            key=lambda i: cosine(signatures_flat[i], mean_signature),
        )
        key, k, frame = candidates[chosen]
        place_selection[place] = {
            "key": key,
            "k": k,
            "frame": frame,
            "kappa": kappa,
            "signature": candidate_signatures[chosen],
            "candidates": len(candidates),
        }
    log(f"selected memory visits={len({v['key'] for v in place_selection.values()})}")

    selected_keys = sorted({value["key"] for value in place_selection.values()})
    bank_paths = {}
    pending = []
    reused = 0
    for key in selected_keys:
        log_name, token = key
        old_path = os.path.join(args.old_bank, f"{log_name}_{token}_s1.npz")
        if os.path.exists(old_path):
            bank_paths[key] = old_path
            reused += 1
            continue
        out_path = os.path.join(args.bank_out, f"{log_name}_{token}_s1.npz")
        bank_paths[key] = out_path
        if os.path.exists(out_path):
            continue
        k = memory_positions[key][0]
        frames = memory_raw[log_name]
        if k + args.frames > len(frames):
            raise ValueError(f"selected memory clip is too short: {key}")
        paths = [frames[k + j]["path"] for j in range(args.frames)]
        pending.append((out_path, paths))
    log(f"selected bank: reused={reused} pending={len(pending)}")
    if pending:
        started = time.time()
        done = 0
        for offset in range(0, len(pending), args.batch_clips):
            batch = pending[offset : offset + args.batch_clips]
            clips = [[{"path": path} for path in paths] for _, paths in batch]
            encoded = encode_clips(vae, clips, FRAME_SIZE, workers=args.workers)
            for (out_path, _), (latents, scene_token) in zip(batch, encoded):
                save_npz(
                    out_path,
                    np.asarray(latents, dtype=np.float16),
                    np.asarray(scene_token, dtype=np.float32),
                )
            done += len(batch)
            if done % (args.batch_clips * 5) == 0 or done == len(pending):
                elapsed = time.time() - started
                log(
                    f"encode selected {done}/{len(pending)} {elapsed:.0f}s "
                    f"{done / max(elapsed, 1e-9):.2f} clips/s"
                )
    log("memory bank ready")

    pairs = []
    skipped = collections.Counter()
    for record in records:
        token = record["token"]
        place = target_place[token]
        selection = place_selection[place]
        log_name, k, frame, length = target_frames[token]
        if k + args.frames > length:
            skipped["short_target"] += 1
            continue
        memory_key = selection["key"]
        memory_log, memory_token = memory_key
        memory_frame = selection["frame"]
        target_pose = np.asarray(frame["pose"][:3], dtype=np.float64)
        memory_pose = np.asarray(memory_frame["pose"][:3], dtype=np.float64)
        dpos, dyaw = pose_residual(memory_pose, target_pose)
        target_speed = float(np.linalg.norm(np.asarray(frame["ego"][:2], dtype=np.float64)))
        memory_speed = float(
            np.linalg.norm(np.asarray(memory_frame["ego"][:2], dtype=np.float64))
        )
        gap = abs(float(memory_frame["ts"]) - float(frame["ts"])) / 1e6
        target_signature = signatures[("target", token)]
        features = feature_vector(
            cos_mem_cur=cosine(selection["signature"], target_signature),
            dpos=dpos,
            dyaw=dyaw,
            log_ratio=speed_ratio(memory_speed, target_speed),
            gap_seconds=gap,
            exposures=int(places[place]["exposures"]),
            kappa=float(selection["kappa"]),
            target_speed=target_speed,
            command_match=tuple(memory_frame["cmd"]) == tuple(frame["cmd"]),
        )
        pairs.append(
            {
                "token": token,
                "log": log_name,
                "place": place,
                "exposure": int(places[place]["exposures"]),
                "kappa": round(float(selection["kappa"]), 4),
                "dpos": round(float(dpos), 4),
                "dyaw": round(float(dyaw), 4),
                "memory": {
                    "log": memory_log,
                    "token": memory_token,
                    "path": bank_paths[memory_key],
                },
                "target": {"log": log_name, "token": token},
                "features": [float(value) for value in features],
                "gap_days": round(gap / 86400.0, 4),
                "same_log": bool(memory_log == log_name),
                "proprio": [float(value) for value in record["proprio"]],
            }
        )
    log(f"pairs={len(pairs)} skipped={dict(skipped)}")

    payload = {
        "target_split": "test",
        "memory_split": "trainval",
        "feature_names": FEATURE_NAMES,
        "config": {k: v for k, v in vars(args).items()},
        "stats": {
            "n_pairs": len(pairs),
            "n_places": len(used_places),
            "n_targets": len(records),
            "selected_memory_clips": len(selected_keys),
            "reused_memory_clips": reused,
            "encoded_memory_clips": len(pending),
            "skipped": dict(skipped),
        },
        "records": pairs,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    log(f"-> {args.out}")


if __name__ == "__main__":
    main()
