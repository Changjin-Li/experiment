"""P1: retime and re-project a remembered clip onto the target visit's geometry.

The bank clip is a different traversal of the same place, so its two failure
modes are temporal (it covers a different distance in the same 4 s) and spatial
(it starts a metre or two off and points a few degrees away).  Both are pure
geometry and can be undone without touching the frozen model:

* retime -- resample the clip along its own arc length so memory frame ``j``
  covers the distance the target covers at ``j``;
* re-project -- apply the ground-plane homography induced by the two camera
  poses, so the remembered image lands in the target's viewpoint.  Pixels above
  the horizon are not on the ground plane, so they keep the retimed memory
  frame and only the road is rewritten.

This script only measures alignment on decoded pixels (no VAE, no DiT), which is
the cheap way to catch a wrong sign or a wrong camera height before spending an
encode pass on it.  ``--target true`` uses the target visit's real future;
``--target constvel`` extrapolates the current speed along the current heading;
``--target plan`` uses the frozen planner's own 8 waypoints (written by
``experiment/plan_target_tracks.py``), which is the only deployable option.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.rfwm.injection.geometry import (  # noqa: E402
    camera_intrinsics,
    constant_velocity_track as straight_track,
    ground_homography,
    relative_track,
    retime_schedule,
    sample_pose,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_index(path: str):
    raw = json.load(open(path, "r", encoding="utf-8"))
    positions = {}
    for log_name, entries in raw.items():
        for k, entry in enumerate(entries):
            positions[(log_name, str(entry["token"]))] = k
    return raw, positions


def clip_entries(raw: dict, positions: dict, log_name: str, token: str, count: int):
    k = positions[(log_name, str(token))]
    entries = raw[log_name][k : k + count]
    if len(entries) < count:
        raise IndexError(f"clip {log_name}/{token} has only {len(entries)} frames")
    return entries


def clip_track(entries: list[dict]) -> np.ndarray:
    """Track of one clip from its index entries (timestamp, pose, ego speed)."""
    return relative_track(
        yaw=[entry["pose"][2] for entry in entries],
        speed=[float(np.hypot(entry["ego"][0], entry["ego"][1])) for entry in entries],
        timestamps=[entry["ts"] / 1e6 for entry in entries],
    )


def constant_velocity_track(entries: list[dict]) -> np.ndarray:
    """Straight-line extrapolation of the current speed (no future information)."""
    first = entries[0]
    return straight_track(
        timestamps=[entry["ts"] / 1e6 for entry in entries],
        speed=float(np.hypot(first["ego"][0], first["ego"][1])),
        frames=len(entries),
    )


def retime(track_memory: np.ndarray, track_target: np.ndarray) -> np.ndarray:
    return retime_schedule(track_memory, track_target)


def decode(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def normalize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def blend_frames(images: list[np.ndarray], tau: float) -> np.ndarray:
    low = int(math.floor(tau))
    high = min(low + 1, len(images) - 1)
    weight = tau - low
    if weight <= 1e-3 or high == low:
        return images[low]
    return cv2.addWeighted(images[low], 1.0 - weight, images[high], weight, 0.0)


def reproject(
    image: np.ndarray,
    source_pose: np.ndarray,
    target_pose: np.ndarray,
    K: np.ndarray,
    height: float,
) -> np.ndarray:
    """Warp the road part of ``image`` into the target camera, keep the rest."""
    homography = ground_homography(source_pose, target_pose, K, height)
    h, w = image.shape[:2]
    warped = cv2.warpPerspective(image, homography, (w, h), flags=cv2.INTER_LINEAR)
    # only the road (below the source horizon) is valid geometry
    source_ground = np.zeros((h, w), dtype=np.float32)
    source_ground[int(K[1, 2]) + 8 :] = 1.0
    source_ground = cv2.GaussianBlur(source_ground, (0, 0), 6.0)
    valid = cv2.warpPerspective(
        source_ground, homography, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    target_ground = np.zeros((h, w), dtype=np.float32)
    target_ground[int(K[1, 2]) + 8 :] = 1.0
    target_ground = cv2.GaussianBlur(target_ground, (0, 0), 6.0)
    mask = np.clip(valid * target_ground, 0.0, 1.0)[..., None]
    return (mask * warped.astype(np.float32) + (1.0 - mask) * image.astype(np.float32)).astype(
        np.uint8
    )


def frame_error(variant: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((variant - target) ** 2) / max(np.mean(target**2), 1e-6))


def match_appearance(variant: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Match per-channel mean/std of ``variant`` to ``target``.

    The two visits are minutes-to-months apart, so exposure and white balance
    differ far more than the geometry does.  Removing the first two moments of the
    colour distribution turns the error into a geometry-dominated number instead
    of an appearance-dominated one.
    """
    out = np.empty_like(variant)
    for channel in range(variant.shape[2]):
        source = variant[..., channel]
        out[..., channel] = (
            (source - source.mean()) / max(source.std(), 1e-6) * target[..., channel].std()
            + target[..., channel].mean()
        )
    return out


def save_montage(path: str, rows: list[tuple[str, list[np.ndarray]]]) -> None:
    strips = []
    for label, frames in rows:
        strip = np.concatenate([cv2.resize(f, (322, 184)) for f in frames], axis=1)
        cv2.putText(strip, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        strips.append(strip)
    cv2.imwrite(path, cv2.cvtColor(np.concatenate(strips, axis=0), cv2.COLOR_RGB2BGR))


def build_frames(
    memory_images: list[np.ndarray],
    track_memory: np.ndarray,
    track_target: np.ndarray,
    tau: np.ndarray,
    K: np.ndarray,
    cam_height: float,
    variants: tuple[str, ...],
) -> dict[str, list[np.ndarray]]:
    """All frames (including the conditioning frame 0) of every requested variant."""
    out = {name: [] for name in variants}
    for j in range(len(memory_images)):
        if "raw" in out:
            out["raw"].append(memory_images[j])
        retimed = blend_frames(memory_images, tau[j])
        if "retime" in out:
            out["retime"].append(retimed)
        if "warp" in out:
            out["warp"].append(
                reproject(memory_images[j], track_memory[j], track_target[j], K, cam_height)
            )
        if "retime+warp" in out:
            out["retime+warp"].append(
                reproject(retimed, sample_pose(track_memory, tau[j]), track_target[j], K, cam_height)
            )
    return out


def clip_tensor(images: list[np.ndarray], size: tuple[int, int]):
    import torch

    frames = [
        torch.from_numpy(
            cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        ).permute(2, 0, 1).float()
        / 255.0
        for image in images
    ]
    return ((torch.stack(frames, dim=1) - 0.5) / 0.5).to(torch.float32)


def encode_clip_batch(vae, clips) -> list[tuple[np.ndarray, np.ndarray]]:
    """VAE-encode in-memory clips; mirrors ``video_memory.encode_clips`` without decoding."""
    import torch

    from dcrm.experiments.video_memory import _split_scene_token

    device = next(vae.parameters()).device
    videos = [clip.to(device=device, dtype=torch.bfloat16) for clip in clips]
    with torch.no_grad():
        latents = vae.encode(videos, device=str(device))
    results = []
    for index in range(len(videos)):
        clip_latents = latents[index].float()
        results.append(
            (
                clip_latents.cpu().numpy().astype(np.float16),
                _split_scene_token(clip_latents).astype(np.float32),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--memory-index", default="", help="defaults to --index")
    parser.add_argument("--target-index", default="", help="defaults to --index")
    parser.add_argument("--out", default="outputs/rfwm/results/align_pixel")
    parser.add_argument("--stage", choices=("pixel", "encode", "both"), default="pixel")
    parser.add_argument("--variants", default="retime,retime+warp")
    parser.add_argument("--bank-out", default="")
    parser.add_argument("--pairs-out", default="")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--cam-height", type=float, default=1.7)
    parser.add_argument("--target", choices=("true", "constvel", "plan"), default="true")
    parser.add_argument(
        "--plan-tracks",
        default="",
        help="plan file written by experiment/plan_target_tracks.py (--target plan)",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--examples", type=int, default=2)
    args = parser.parse_args()

    size = (args.height, args.width)
    records = json.load(open(args.pairs, "r", encoding="utf-8"))["records"]
    if args.limit:
        records = records[: args.limit]
    encode_variants = [name.strip() for name in args.variants.split(",") if name.strip()]
    wanted = list(dict.fromkeys(
        ([] if args.stage == "encode" else ["raw", "retime", "warp", "retime+warp"])
        + (encode_variants if args.stage != "pixel" else [])
    ))
    if args.stage != "pixel" and (not args.bank_out or not args.pairs_out):
        raise SystemExit("--stage encode needs --bank-out and --pairs-out")
    plans = {}
    if args.target == "plan":
        if not args.plan_tracks:
            raise SystemExit("--target plan needs --plan-tracks")
        plans = {
            row["token"]: np.asarray(row["track"], dtype=np.float64)
            for row in json.load(open(args.plan_tracks, "r", encoding="utf-8"))["records"]
        }
        log(f"plan tracks={len(plans)} <- {args.plan_tracks}")
    log(f"pairs={len(records)} target geometry={args.target} stage={args.stage} variants={wanted}")

    raw, positions = load_index(args.index)
    memory_raw, memory_positions = (
        load_index(args.memory_index) if args.memory_index else (raw, positions)
    )
    target_raw, target_positions = (
        load_index(args.target_index) if args.target_index else (raw, positions)
    )
    first = clip_entries(
        memory_raw,
        memory_positions,
        records[0]["memory"]["log"],
        records[0]["memory"]["token"],
        args.frames,
    )
    probe = decode(first[0]["path"])
    height_px, width_px = probe.shape[:2]
    K = camera_intrinsics(width_px, height_px)
    log(f"frames {width_px}x{height_px} f=({K[0, 0]:.0f},{K[1, 1]:.0f}) c=({K[0, 2]:.0f},{K[1, 2]:.0f})")
    os.makedirs(args.out, exist_ok=True)

    vae = None
    pending = {name: [] for name in (encode_variants if args.stage != "pixel" else [])}
    pending_meta = {name: [] for name in pending}
    if pending:
        from dcrm.experiments.video_memory import build_vae, save_npz

        vae = build_vae("cuda")
        log("vae ready")

    def flush(name: str) -> None:
        if not pending[name]:
            return
        encoded = encode_clip_batch(vae, pending[name])
        for path, (latents, scene_token) in zip(pending_meta[name], encoded):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            save_npz(path, latents, scene_token)
        log(f"{name}: flushed {len(encoded)} clips")
        pending[name].clear()
        pending_meta[name].clear()

    rows = []
    pool = ThreadPoolExecutor(max_workers=args.workers)
    started = time.time()
    for number, record in enumerate(records):
        memory = clip_entries(
            memory_raw,
            memory_positions,
            record["memory"]["log"],
            record["memory"]["token"],
            args.frames,
        )
        target = clip_entries(
            target_raw,
            target_positions,
            record["target"]["log"],
            record["target"]["token"],
            args.frames,
        )
        track_memory = clip_track(memory)
        if args.target == "true":
            track_target = clip_track(target)
        elif args.target == "constvel":
            track_target = constant_velocity_track(target)
        else:
            track_target = plans[record["target"]["token"]]
        tau = retime(track_memory, track_target)
        memory_images = list(pool.map(decode, [entry["path"] for entry in memory]))
        target_images = list(pool.map(decode, [entry["path"] for entry in target]))
        frames = build_frames(
            memory_images, track_memory, track_target, tau, K, args.cam_height, tuple(wanted)
        )

        if pending:
            for name in pending:
                pending[name].append(clip_tensor(frames[name], size))
                pending_meta[name].append(
                    os.path.join(
                        args.bank_out,
                        name,
                        f"{record['memory']['log']}_{record['memory']['token']}_s1.npz",
                    )
                )
                if len(pending[name]) >= args.batch:
                    flush(name)
        if args.stage != "encode":
            target_norm = [normalize(image, size) for image in target_images[1:]]
            errors = {}
            for name in wanted:
                plain, matched = [], []
                for image, reference in zip(frames[name][1:], target_norm):
                    variant = normalize(image, size)
                    plain.append(frame_error(variant, reference))
                    matched.append(frame_error(match_appearance(variant, reference), reference))
                errors[name] = plain
                errors[f"{name}@matched"] = matched
            rows.append({"place": record["place"], "errors": errors, "tau": tau.tolist()})
            if number < args.examples:
                save_montage(
                    os.path.join(args.out, f"example_{number}.png"),
                    [
                        ("memory raw", frames["raw"][1:6]),
                        ("retime+warp", frames["retime+warp"][1:6]),
                        ("target", target_images[1:6]),
                    ],
                )
        if (number + 1) % 25 == 0:
            log(f"{number + 1}/{len(records)} {time.time() - started:.0f}s")

    for name in pending:
        flush(name)

    if pending:
        stem = os.path.splitext(os.path.basename(args.pairs))[0]
        os.makedirs(args.pairs_out, exist_ok=True)
        payload = json.load(open(args.pairs, "r", encoding="utf-8"))
        for name in encode_variants:
            aligned = json.loads(json.dumps(payload))
            aligned["records"] = aligned["records"][: len(records)]
            for record in aligned["records"]:
                source = record["memory"]["path"]
                record["memory"]["source_path"] = source
                record["memory"]["aligned"] = name
                record["memory"]["path"] = os.path.join(
                    args.bank_out,
                    name,
                    f"{record['memory']['log']}_{record['memory']['token']}_s1.npz",
                )
            aligned["config"] = {**aligned["config"], "aligned": name, "target_geometry": args.target}
            out_path = os.path.join(args.pairs_out, f"{stem}_{name}_{args.target}.json")
            with open(out_path, "w", encoding="utf-8") as handle:
                json.dump(aligned, handle)
            log(f"pairs -> {out_path}")

    if args.stage == "encode":
        return

    summary = {"n": len(rows), "target": args.target, "cam_height": args.cam_height,
               "conditions": {}}
    reported = list(wanted) + [f"{name}@matched" for name in wanted]
    for name in reported:
        baseline = "raw@matched" if name.endswith("@matched") else "raw"
        values = np.asarray([row["errors"][name] for row in rows], dtype=np.float64)
        reference = np.asarray([row["errors"][baseline] for row in rows], dtype=np.float64)
        delta = (values - reference).mean(axis=1)
        summary["conditions"][name] = {
            "per_frame": [round(float(v), 4) for v in values.mean(axis=0)],
            "mean": round(float(values.mean()), 4),
            "vs_raw": round(float(delta.mean()), 4),
            "se": round(float(delta.std(ddof=1) / math.sqrt(len(delta))), 4),
            "wins": int((delta < 0).sum()),
        }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    frames_count = len(summary["conditions"]["raw"]["per_frame"])
    print("condition".ljust(18) + "".join(f"f{t + 1:>2} " for t in range(frames_count)) + "   mean  vs_raw")
    for name in reported:
        item = summary["conditions"][name]
        print(
            name.ljust(18)
            + "".join(f"{v:5.3f} " for v in item["per_frame"])
            + f"  {item['mean']:.4f}  {item['vs_raw']:+.4f} (se {item['se']:.4f}, {item['wins']}/{len(rows)} wins)"
        )



if __name__ == "__main__":
    main()
