"""Build 3D-consensus fused visual memories for repeated route segments.

For each selected memory segment, the pipeline:

1. expands the stored visits using the clip index so high-repeat segments keep
   more than the historical three-visit structure cap;
2. reconstructs every visit with frozen VGGT depth and the known ego trajectory,
   producing metric point clouds in the segment canonical frame;
3. voxelizes all visits together and keeps points supported by multiple visits,
   giving every visit a per-pixel 3D static-consistency map;
4. encodes visit clips with the frozen Wan VAE and fuses each appearance
   prototype with the 3D-guided multi-visit consensus;
5. writes fused clips into a new memory root that mirrors the original memory
   index so existing evaluation scripts can consume it without changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time

import numpy as np

from dcrm.data.clip_index import load_index
from dcrm.experiments.config import apply_defaults
from dcrm.experiments.provenance import save_json
from dcrm.memory import MemoryConfig, load_memory
from dcrm.memory.encoding import encode_clips_batch, fusion_cache_name
from dcrm.memory.segments import extract_visit
from dcrm.paths import (
    OUTPUTS_ROOT,
    VGGT_CHECKPOINT,
    VGGT_ROOT,
    clip_index_path,
)
from dcrm.memory3d.alignment import (
    render_static_points_to_latent_view,
    resolve_prototype_camera,
    visit_camera_frames,
    warp_visit_to_prototype_view,
)
from dcrm.memory3d.consensus import (
    build_visit_static_and_observed_maps,
    build_voxel_consensus,
)
from dcrm.memory3d.fusion import (
    appearance_weights_from_descriptors,
    fuse_prototype_with_3d_consensus,
)
from dcrm.memory3d.geometry import camera_intrinsics, local_to_map, map_to_canonical
from dcrm.memory3d.reconstruction import load_vggt_model, reconstruct_visit


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _safe_key(key: str) -> str:
    return key.replace(":", "_")


def _load_segment_list(path: str) -> list[str]:
    if not path:
        return []
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [line.strip() for line in text.splitlines() if line.strip()]
    if isinstance(payload, list):
        return [str(item) for item in payload]
    if isinstance(payload, dict):
        values = payload.get("segment_keys") or payload.keys()
        return [str(item) for item in values]
    raise ValueError(f"unsupported segment list format: {path}")


def _resolve_segment_visits(
    segment: dict,
    raw_index: dict,
    positions: dict,
    memory_config: MemoryConfig,
    max_visits: int,
) -> list[dict]:
    frames = int(memory_config.frames)
    visits = []
    seen = set()
    for item in segment.get("source_visits", []):
        log_name = str(item.get("log", ""))
        token = str(item.get("token", ""))
        key = (log_name, token)
        if not log_name or not token or key in seen:
            continue
        if key not in positions:
            continue
        entries = raw_index[log_name]
        start = int(positions[key])
        if start + frames > len(entries):
            continue
        visit = extract_visit(
            entries,
            start,
            frames=frames,
            frame_dt=float(memory_config.frame_dt),
            segment_length_m=float(memory_config.segment_length_m),
            min_progress_coverage=float(memory_config.min_progress_coverage),
        )
        if visit is None:
            continue
        seen.add(key)
        visits.append(
            {
                "log": log_name,
                "token": token,
                "ts": int(item.get("ts", 0)),
                "quality": float(item.get("quality", 1.0)),
                "frame_paths": list(visit["frame_paths"]),
                "frame_indices": [int(value) for value in visit["frame_indices"]],
                "window_entries": entries[start : start + frames],
            }
        )
    if max_visits > 0 and len(visits) > max_visits:
        ordered = sorted(visits, key=lambda item: (item["ts"], item["token"]))
        indices = np.linspace(0, len(ordered) - 1, int(max_visits)).round().astype(int)
        selected = []
        used = set()
        for index in indices.tolist():
            if index not in used:
                used.add(index)
                selected.append(ordered[index])
        visits = selected
    return visits


def _visit_cache_path(cache_dir: str, visit: dict, n_vggt_frames: int) -> str:
    digest = hashlib.sha1()
    digest.update(f"vggt_frames={int(n_vggt_frames)}|".encode("utf-8"))
    for path in visit["frame_paths"]:
        digest.update(str(path).encode("utf-8"))
        digest.update(b"|")
    return os.path.join(cache_dir, digest.hexdigest()[:20] + ".npz")


def _load_or_copy_memory_root(memory_path: str, out_root: str) -> None:
    os.makedirs(out_root, exist_ok=True)
    source_abs = os.path.abspath(memory_path)
    target_abs = os.path.abspath(os.path.join(out_root, "memory_index.json"))
    if source_abs != target_abs and not os.path.exists(target_abs):
        try:
            os.link(source_abs, target_abs)
        except OSError:
            shutil.copyfile(source_abs, target_abs)
    memory_root = os.path.dirname(source_abs)
    clips_source = os.path.join(memory_root, "clips")
    clips_target = os.path.join(out_root, "clips")
    if os.path.isdir(clips_source) and not os.path.exists(clips_target):
        try:
            os.symlink(os.path.abspath(clips_source), clips_target, target_is_directory=True)
        except OSError:
            pass
    os.makedirs(os.path.join(out_root, "fused_clips"), exist_ok=True)


def _encode_latents(
    vae,
    paths: list[str],
    cache: dict[tuple[str, ...], np.ndarray],
    args,
    device: str,
) -> np.ndarray:
    key = tuple(paths)
    if key in cache:
        return cache[key]
    encoded = encode_clips_batch(
        vae,
        [list(paths)],
        size=(int(args.encode_height), int(args.encode_width)),
        device=device,
        workers=int(args.encode_workers),
        batch_size=1,
    )
    latent = encoded[0][0].astype(np.float32)
    cache[key] = latent
    return latent


def _preload_prototype_latent(
    prototype: dict,
    memory_root: str,
    vae,
    cache: dict[tuple[str, ...], np.ndarray],
    args,
    device: str,
) -> np.ndarray | None:
    clip_rel = str(prototype.get("clip_path", ""))
    if clip_rel:
        clip_path = os.path.normpath(os.path.join(memory_root, clip_rel))
        if os.path.exists(clip_path):
            with np.load(clip_path) as payload:
                latent = np.asarray(payload["latents"], dtype=np.float32)
            return latent
    frame_paths = prototype.get("frame_paths") or []
    if not frame_paths:
        return None
    return _encode_latents(vae, list(frame_paths), cache, args, device)


def _ensure_descriptors(
    frame_paths: list[list[str]],
    pool_size: int,
    cache: dict[str, np.ndarray],
) -> None:
    from dcrm.memory.appearance import image_descriptor

    for paths in frame_paths:
        if not paths:
            continue
        path = str(paths[0])
        if path not in cache:
            cache[path] = image_descriptor(path, size=int(pool_size))


def _process_segment(
    segment_key: str,
    segment: dict,
    *,
    args,
    memory_config: MemoryConfig,
    memory_root: str,
    out_root: str,
    raw_index: dict,
    positions: dict,
    vggt_model,
    vae,
    device: str,
    latent_cache: dict,
    descriptor_cache: dict,
    canonical_cloud_dir: str,
) -> dict:
    started = time.time()
    visits = _resolve_segment_visits(
        segment,
        raw_index,
        positions,
        memory_config,
        max_visits=int(args.max_3d_visits),
    )
    record = {
        "segment_key": segment_key,
        "n_valid_visits": int(segment.get("n_valid_visits", 0)),
        "n_source_visits": int(segment.get("n_source_visits", 0)),
        "visits_candidates": len(visits),
        "visits_used": 0,
        "prototypes": [],
    }
    if len(visits) < 2:
        record["skipped"] = "fewer than two resolvable visits"
        return record
    canonical_frame = np.asarray(segment["canonical_frame"], dtype=np.float64)
    visit_recons = []
    visit_records = []
    for visit in visits:
        cache_path = _visit_cache_path(args.cache_dir, visit, int(args.vggt_frames))
        try:
            reconstruction = reconstruct_visit(
                vggt_model,
                visit["window_entries"],
                visit["frame_indices"],
                total_frames=int(memory_config.frames),
                n_vggt_frames=int(args.vggt_frames),
                point_stride=int(args.point_stride),
                conf_quantile=float(args.conf_quantile),
                ground_height=float(args.ground_height),
                device=device,
                cache_path=cache_path,
                unprojection=str(args.unprojection),
            )
        except Exception as error:
            log(f"segment={segment_key} visit={visit['log']}/{visit['token']} failed: {error}")
            continue
        if len(reconstruction.points) < 32:
            continue
        visit_recons.append(
            {
                "visit": visit,
                "reconstruction": reconstruction,
                "canonical_points": map_to_canonical(
                    reconstruction.points, canonical_frame
                ),
            }
        )
        visit_records.append(
            {
                "log": visit["log"],
                "token": visit["token"],
                "points": int(len(reconstruction.points)),
                "depth_scale": round(float(reconstruction.depth_scale), 4),
            }
        )
    if len(visit_recons) < 2:
        record["skipped"] = "fewer than two reconstructed visits"
        record["visits_detail"] = visit_records
        return record
    record["visits_used"] = len(visit_recons)
    record["visits_detail"] = visit_records

    consensus = build_voxel_consensus(
        [item["canonical_points"] for item in visit_recons],
        voxel_size=float(args.voxel_size),
        min_visits=int(args.min_static_visits),
        point_conf_per_visit=[
            item["reconstruction"].point_conf for item in visit_recons
        ],
        min_visit_fraction=float(args.min_static_visit_fraction),
    )
    record["voxel_consensus"] = consensus["stats"]
    if consensus["stats"].get("static_voxels", 0) == 0:
        record["skipped"] = "no static voxels"
        return record
    for item, support in zip(visit_recons, consensus["point_support"]):
        item["support"] = support

    if bool(args.save_static_cloud):
        os.makedirs(canonical_cloud_dir, exist_ok=True)
        cloud_path = os.path.join(canonical_cloud_dir, f"{_safe_key(segment_key)}.npz")
        static_points = consensus["static_points"]
        static_support = consensus["static_support"]
        if int(args.max_static_points) > 0 and len(static_points) > int(
            args.max_static_points
        ):
            rng = np.random.default_rng(int(args.seed))
            chosen = rng.choice(
                len(static_points),
                size=int(args.max_static_points),
                replace=False,
            )
            chosen.sort()
            static_points = static_points[chosen]
            static_support = static_support[chosen]
        np.savez_compressed(
            cloud_path,
            points=static_points.astype(np.float16),
            support=static_support.astype(np.int16),
        )
        record["static_cloud"] = cloud_path

    visit_latents = []
    valid_visit_recons = []
    for item in visit_recons:
        visit = item["visit"]
        try:
            latent = _encode_latents(
                vae, visit["frame_paths"], latent_cache, args, device
            )
        except Exception as error:
            log(f"segment={segment_key} latent encode failed: {error}")
            continue
        visit_latents.append(latent)
        valid_visit_recons.append(item)
    if len(visit_latents) < 2:
        record["skipped"] = "fewer than two encoded visit latents"
        return record
    latent_shape = visit_latents[0].shape
    for index, latent in enumerate(visit_latents):
        if latent.shape != latent_shape:
            raise ValueError(
                f"inconsistent visit latent shapes: {latent.shape} vs {latent_shape}"
            )
    visit_recons = valid_visit_recons
    point_supports = [item["support"] for item in visit_recons]

    latent_frames = int(latent_shape[1])
    latent_h = int(latent_shape[2])
    latent_w = int(latent_shape[3])
    static_maps = []
    observed_maps = []
    support_target = float(
        consensus.get("min_required_visits", int(args.min_static_visits))
    )
    for item, support in zip(visit_recons, point_supports):
        reconstruction = item["reconstruction"]
        static_map, observed_map = build_visit_static_and_observed_maps(
            reconstruction.frame_slots,
            reconstruction.pixel_y,
            reconstruction.pixel_x,
            support,
            reconstruction.image_shape,
            reconstruction.sampled_positions,
            reconstruction.total_frames,
            (latent_frames, latent_h, latent_w),
            point_conf=reconstruction.point_conf,
            support_target=support_target,
        )
        static_maps.append(static_map)
        observed_maps.append(observed_map)
    qualities = [float(item["visit"]["quality"]) for item in visit_recons]
    first_frame_paths = [item["visit"]["frame_paths"] for item in visit_recons]
    if bool(args.appearance_weighting):
        _ensure_descriptors(
            first_frame_paths,
            int(memory_config.appearance_pool),
            descriptor_cache,
        )
        descriptors = [
            descriptor_cache.get(str(paths[0]))
            if paths
            else None
            for paths in first_frame_paths
        ]
    else:
        descriptors = [None for _ in visit_recons]
    image_size = (int(args.encode_height), int(args.encode_width))
    intrinsics = camera_intrinsics(int(args.encode_width), int(args.encode_height))
    static_points_map = local_to_map(consensus["static_points"], canonical_frame)
    dense_static_points_map = static_points_map
    if bool(args.view_alignment):
        dense_parts = []
        static_threshold = int(
            consensus.get("min_required_visits", int(args.min_static_visits))
        )
        for item in visit_recons:
            mask = np.asarray(item["support"]) >= static_threshold
            if np.any(mask):
                dense_parts.append(
                    local_to_map(item["canonical_points"][mask], canonical_frame)
                )
        if dense_parts:
            dense_points = np.concatenate(dense_parts, axis=0)
            limit = int(args.max_dense_static_points)
            if limit > 0 and len(dense_points) > limit:
                rng = np.random.default_rng(int(args.seed))
                chosen = rng.choice(len(dense_points), size=limit, replace=False)
                chosen.sort()
                dense_points = dense_points[chosen]
            dense_static_points_map = dense_points

    for prototype in segment.get("prototypes", []):
        clip_path = str(prototype.get("clip_path", ""))
        if not clip_path:
            continue
        prototype_latent = _preload_prototype_latent(
            prototype, memory_root, vae, latent_cache, args, device
        )
        if prototype_latent is None:
            continue
        if prototype_latent.shape != latent_shape:
            record["prototypes"].append(
                {
                    "clip_path": clip_path,
                    "skipped": f"shape mismatch {prototype_latent.shape} vs {latent_shape}",
                }
            )
            continue
        if bool(args.appearance_weighting):
            appearance = appearance_weights_from_descriptors(
                descriptors,
                prototype.get("appearance"),
                floor=float(args.appearance_floor),
                power=float(args.appearance_power),
            )
        else:
            appearance = np.ones(len(visit_latents), dtype=np.float32)
        selected_indices = list(range(len(visit_latents)))
        members = prototype.get("members") or []
        if members:
            member_keys = {
                (str(member.get("log", "")), str(member.get("token", "")))
                for member in members
            }
            matched = [
                index
                for index, item in enumerate(visit_recons)
                if (
                    str(item["visit"]["log"]),
                    str(item["visit"]["token"]),
                )
                in member_keys
            ]
            if len(matched) >= 2:
                selected_indices = matched
        selected_latents = [visit_latents[i] for i in selected_indices]
        selected_qualities = [qualities[i] for i in selected_indices]
        selected_static = [static_maps[i] for i in selected_indices]
        selected_observed = [observed_maps[i] for i in selected_indices]
        selected_appearance = appearance[selected_indices]
        view_alignment_stats = {"applied": False}
        if bool(args.view_alignment):
            prototype_camera = resolve_prototype_camera(
                prototype,
                raw_index,
                positions,
                frames=int(memory_config.frames),
                frame_dt=float(memory_config.frame_dt),
                segment_length_m=float(memory_config.segment_length_m),
                min_progress_coverage=float(memory_config.min_progress_coverage),
            )
            if prototype_camera is not None:
                prototype_window, prototype_indices = prototype_camera
                prototype_frames = visit_camera_frames(
                    prototype_window,
                    prototype_indices,
                    int(memory_config.frames),
                    latent_frames,
                )
                alignment_scale = max(int(args.alignment_scale), 1)
                target_points, target_valid = render_static_points_to_latent_view(
                    dense_static_points_map,
                    prototype_frames,
                    image_size,
                    (
                        latent_frames,
                        latent_h * alignment_scale,
                        latent_w * alignment_scale,
                    ),
                    intrinsics,
                )
                if float(target_valid.mean()) > 0.02:
                    warped_latents = []
                    warped_static = []
                    warped_observed = []
                    coverages = []
                    shifts = []
                    for index in selected_indices:
                        item = visit_recons[index]
                        visit_frames = visit_camera_frames(
                            item["visit"]["window_entries"],
                            item["visit"]["frame_indices"],
                            int(memory_config.frames),
                            latent_frames,
                        )
                        warped, warped_s, warped_o, stats = warp_visit_to_prototype_view(
                            visit_latents[index],
                            static_maps[index],
                            observed_maps[index],
                            visit_frames,
                            target_points,
                            target_valid,
                            image_size,
                            intrinsics,
                        )
                        warped_latents.append(warped)
                        warped_static.append(warped_s)
                        warped_observed.append(warped_o)
                        coverages.append(float(stats["warp_coverage"]))
                        shifts.append(float(stats["mean_latent_cell_shift"]))
                    selected_latents = warped_latents
                    selected_static = warped_static
                    selected_observed = warped_observed
                    view_alignment_stats = {
                        "applied": True,
                        "alignment_scale": alignment_scale,
                        "dense_static_points": int(len(dense_static_points_map)),
                        "target_grid_shape": [
                            int(latent_h * alignment_scale),
                            int(latent_w * alignment_scale),
                        ],
                        "target_valid_fraction": round(
                            float(np.mean(target_valid)), 4
                        ),
                        "mean_warp_coverage": round(
                            float(np.mean(coverages)) if coverages else 0.0, 4
                        ),
                        "mean_latent_cell_shift": round(
                            float(np.mean(shifts)) if shifts else 0.0, 4
                        ),
                    }
        fused, diagnostics = fuse_prototype_with_3d_consensus(
            prototype_latent,
            selected_latents,
            selected_qualities,
            selected_static,
            selected_appearance,
            selected_observed,
            bands=4,
            structure_bands=int(args.fusion_structure_bands),
            structure_weight=float(memory_config.structure_weight),
            band_decay=float(memory_config.structure_band_decay),
            robust_tau=float(args.robust_tau),
            variance_tau=float(args.fusion_variance_tau),
            min_effective_visits=float(args.min_effective_visits),
            support_floor=float(args.support_floor),
            unobserved_weight=float(args.unobserved_weight),
        )
        diagnostics["cluster_members_available"] = bool(members)
        diagnostics["cluster_members_matched"] = len(selected_indices)
        diagnostics["view_alignment"] = view_alignment_stats
        fused_name = fusion_cache_name(clip_path, memory_config)
        fused_path = os.path.join(out_root, "fused_clips", fused_name)
        os.makedirs(os.path.dirname(fused_path), exist_ok=True)
        np.savez(fused_path, latents=fused.astype(np.float16))
        diagnostics_out = {
            "clip_path": clip_path,
            "fused_path": fused_path,
            "appearance_weights": [
                round(float(appearance[i]), 4) for i in selected_indices
            ],
            **diagnostics,
        }
        record["prototypes"].append(diagnostics_out)
        log(
            f"segment={segment_key} prototype={os.path.basename(clip_path)} "
            f"visits={diagnostics['visits']} conf={diagnostics['mean_confidence']:.4f} "
            f"static={diagnostics.get('mean_static_mass', 0.0):.4f}"
        )
    record["seconds"] = round(time.time() - started, 2)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--memory",
        default=os.path.join(OUTPUTS_ROOT, "memory", "trainval", "memory_index.json"),
    )
    parser.add_argument("--index", default=clip_index_path("trainval"))
    parser.add_argument(
        "--out-root",
        default=os.path.join(OUTPUTS_ROOT, "memory", "trainval_3d"),
    )
    parser.add_argument("--vggt-root", default=VGGT_ROOT)
    parser.add_argument("--vggt-checkpoint", default=VGGT_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--segment-file", default="")
    parser.add_argument("--max-segments", type=int, default=0)
    parser.add_argument(
        "--segment-sampling", choices=("ordered", "random"), default="ordered"
    )
    parser.add_argument("--min-valid-visits", type=int, default=2)
    parser.add_argument("--max-valid-visits", type=int, default=0)
    parser.add_argument("--max-3d-visits", type=int, default=24)
    parser.add_argument("--vggt-frames", type=int, default=5)
    parser.add_argument("--point-stride", type=int, default=2)
    parser.add_argument("--conf-quantile", type=float, default=0.5)
    parser.add_argument("--ground-height", type=float, default=1.7)
    parser.add_argument(
        "--unprojection", choices=("vggt", "hybrid", "known"), default="hybrid"
    )
    parser.add_argument("--voxel-size", type=float, default=0.35)
    parser.add_argument("--min-static-visits", type=int, default=2)
    parser.add_argument("--min-static-visit-fraction", type=float, default=0.25)
    parser.add_argument("--support-floor", type=float, default=0.05)
    parser.add_argument("--unobserved-weight", type=float, default=0.5)
    parser.add_argument("--robust-tau", type=float, default=4.0)
    parser.add_argument("--fusion-variance-tau", type=float, default=4.0)
    parser.add_argument("--fusion-structure-bands", type=int, default=2)
    parser.add_argument("--view-alignment", type=int, default=0)
    parser.add_argument("--alignment-scale", type=int, default=2)
    parser.add_argument("--max-dense-static-points", type=int, default=400000)
    parser.add_argument("--min-effective-visits", type=float, default=1.0)
    parser.add_argument("--appearance-weighting", type=int, default=1)
    parser.add_argument("--appearance-floor", type=float, default=0.05)
    parser.add_argument("--appearance-power", type=float, default=4.0)
    parser.add_argument("--encode-height", type=int, default=384)
    parser.add_argument("--encode-width", type=int, default=672)
    parser.add_argument("--encode-workers", type=int, default=32)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--save-static-cloud", type=int, default=1)
    parser.add_argument("--max-static-points", type=int, default=150000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()

    memory = load_memory(args.memory)
    memory_root = os.path.dirname(os.path.abspath(args.memory))
    memory_values = dict(memory.get("config", {}))
    memory_values.update(
        {
            "structure_bands": memory_values.get("structure_bands", 4),
            "structure_weight": memory_values.get("structure_weight", 0.9),
            "structure_band_decay": memory_values.get("structure_band_decay", 1.0),
            "structure_variance_tau": memory_values.get("structure_variance_tau", 4.0),
            "structure_consistency_tau": memory_values.get("structure_consistency_tau", 4.0),
        }
    )
    memory_config = MemoryConfig.from_mapping(memory_values)
    args.cache_dir = args.cache_dir or os.path.join(args.out_root, "vggt_cache")
    os.makedirs(args.cache_dir, exist_ok=True)
    _load_or_copy_memory_root(args.memory, args.out_root)
    canonical_cloud_dir = os.path.join(args.out_root, "static_clouds")

    requested = _load_segment_list(args.segment_file)
    segments = memory.get("segments", {})
    if requested:
        selected_keys = [key for key in requested if key in segments]
    else:
        selected_keys = sorted(
            segments.keys(),
            key=lambda key: (
                -int(segments[key].get("n_valid_visits", 0)),
                key,
            ),
        )
    filtered_keys = []
    for key in selected_keys:
        valid_visits = int(segments[key].get("n_valid_visits", 0))
        if valid_visits < int(args.min_valid_visits):
            continue
        if int(args.max_valid_visits) > 0 and valid_visits > int(args.max_valid_visits):
            continue
        filtered_keys.append(key)
    if args.segment_sampling == "random":
        rng = np.random.default_rng(int(args.seed))
        rng.shuffle(filtered_keys)
    if int(args.max_segments) > 0:
        filtered_keys = filtered_keys[: int(args.max_segments)]
    log(
        f"memory={args.memory} segments={len(segments)} selected={len(filtered_keys)} "
        f"out={args.out_root}"
    )
    if not filtered_keys:
        raise ValueError("no memory segments selected")

    raw_index, positions = load_index(args.index)
    log("loading VGGT and VAE")
    vggt_model = load_vggt_model(
        args.vggt_root, args.vggt_checkpoint, device=args.device
    )
    from dcrm.memory.encoding import build_vae

    vae = build_vae(args.device)
    latent_cache: dict[tuple[str, ...], np.ndarray] = {}
    descriptor_cache: dict[str, np.ndarray] = {}
    records = []
    started = time.time()
    for number, segment_key in enumerate(filtered_keys):
        segment = segments[segment_key]
        try:
            record = _process_segment(
                segment_key,
                segment,
                args=args,
                memory_config=memory_config,
                memory_root=memory_root,
                out_root=args.out_root,
                raw_index=raw_index,
                positions=positions,
                vggt_model=vggt_model,
                vae=vae,
                device=args.device,
                latent_cache=latent_cache,
                descriptor_cache=descriptor_cache,
                canonical_cloud_dir=canonical_cloud_dir,
            )
        except Exception as error:
            log(f"segment={segment_key} failed: {error}")
            record = {"segment_key": segment_key, "error": str(error)}
        records.append(record)
        log(
            f"[{number + 1}/{len(filtered_keys)}] segment={segment_key} "
            f"visits={record.get('visits_used', 0)} "
            f"prototypes={len(record.get('prototypes', []))} "
            f"elapsed={time.time() - started:.0f}s"
        )
    sidecar_dir = os.path.join(args.out_root, "sidecar")
    os.makedirs(sidecar_dir, exist_ok=True)
    with open(os.path.join(sidecar_dir, "segments.jsonl"), "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    summary = {
        "memory": args.memory,
        "out_root": args.out_root,
        "requested_segments": len(filtered_keys),
        "processed_segments": len(
            [record for record in records if record.get("visits_used", 0) >= 2]
        ),
        "fused_prototypes": int(
            sum(len(record.get("prototypes", [])) for record in records)
        ),
        "seconds": round(time.time() - started, 1),
        "config": vars(args),
    }
    save_json(os.path.join(args.out_root, "summary.json"), summary, config=vars(args))
    log(f"done fused_prototypes={summary['fused_prototypes']} seconds={summary['seconds']}")


if __name__ == "__main__":
    main()
