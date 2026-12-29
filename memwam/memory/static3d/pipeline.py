"""Build static-scene SSM memories for repeated route segments.

For each selected memory segment, the pipeline:

1. expands the stored visits using the clip index and reconstructs every visit
   with frozen VGGT depth and the known ego trajectory, producing metric point
   clouds in the segment canonical frame;
2. runs visibility/free-space consensus to separate static surface, dynamic
   conflict, occlusion and unknown voxels, giving each visit point a static
   weight;
3. builds static-only surfels from VGGT points and latent features, fuses them
   in the shared 3D canonical frame, and renders the fused static surface into
   the prototype camera view, which also aligns residual lateral/yaw offsets
   between visits;
4. replaces geometrically supported prototype latent cells with the rendered
   static latent and stores a per-cell static reliability map alongside each
   fused clip for reliability-gated memory injection.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import time

import numpy as np

from memwam.data.clip_index import load_index
from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memory.config import MemoryConfig
from memwam.memory.route.build import load_memory
from memwam.memory.encoding import encode_clips_batch, fusion_cache_name
from memwam.memory.route.segments import extract_visit
from memwam.paths import (
    OUTPUTS_ROOT,
    VGGT_CHECKPOINT,
    VGGT_ROOT,
    clip_index_path,
)
from memwam.memory.static3d.alignment import (
    resolve_prototype_camera,
    slot_camera_frames,
    visit_camera_frames,
)
from memwam.memory.static3d.fusion import appearance_weights_from_descriptors
from memwam.memory.static3d.geometry import camera_intrinsics, map_to_canonical
from memwam.memory.static3d.reconstruction import load_vggt_model, reconstruct_visit
from memwam.memory.static3d.static_memory import compose_static_memory
from memwam.memory.static3d.posterior import compose_static_posterior
from memwam.memory.static3d.surfel import (
    build_segment_surfels,
    fuse_surfels_for_prototype,
)
from memwam.memory.static3d.visibility import build_visibility_consensus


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
    os.makedirs(os.path.join(out_root, "fused_clips"), exist_ok=True)


def _encode_latents(
    vae,
    paths: list[str],
    cache: collections.OrderedDict,
    args,
    device: str,
) -> np.ndarray:
    key = tuple(paths)
    if key in cache:
        cache.move_to_end(key)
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
    max_entries = max(int(getattr(args, "latent_cache_size", 64)), 1)
    while len(cache) > max_entries:
        cache.popitem(last=False)
    return latent


def _preload_prototype_latent(
    prototype: dict,
    memory_root: str,
    vae,
    cache: collections.OrderedDict,
    args,
    device: str,
) -> np.ndarray | None:
    clip_rel = str(prototype.get("clip_path", ""))
    if clip_rel:
        clip_path = os.path.normpath(os.path.join(memory_root, clip_rel))
        if os.path.exists(clip_path):
            with np.load(clip_path) as payload:
                return np.asarray(payload["latents"], dtype=np.float32)
    frame_paths = prototype.get("frame_paths") or []
    if not frame_paths:
        return None
    return _encode_latents(vae, list(frame_paths), cache, args, device)


def _ensure_descriptors(
    frame_paths: list[list[str]],
    pool_size: int,
    cache: dict[str, np.ndarray],
) -> None:
    from memwam.memory.route.appearance import image_descriptor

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
    latent_cache: collections.OrderedDict,
    descriptor_cache: dict,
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
    if len(visits) < 1:
        record["skipped"] = "no resolvable visits"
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
            log(
                f"segment={segment_key} visit={visit['log']}/{visit['token']} "
                f"failed: {error}"
            )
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
    if len(visit_recons) < 1:
        record["skipped"] = "no reconstructed visits"
        record["visits_detail"] = visit_records
        return record
    single_visit = len(visit_recons) == 1
    if single_visit and not bool(args.single_visit_3d):
        record["skipped"] = "single-visit 3D reconstruction disabled"
        record["visits_detail"] = visit_records
        return record
    record["visits_used"] = len(visit_recons)
    record["visits_detail"] = visit_records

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
    if len(visit_latents) < 1:
        record["skipped"] = "no encoded visit latents"
        return record
    latent_shape = visit_latents[0].shape
    for latent in visit_latents:
        if latent.shape != latent_shape:
            raise ValueError(
                f"inconsistent visit latent shapes: {latent.shape} vs {latent_shape}"
            )
    visit_recons = valid_visit_recons
    latent_frames = int(latent_shape[1])
    latent_h = int(latent_shape[2])
    latent_w = int(latent_shape[3])

    visit_frames = [
        visit_camera_frames(
            item["visit"]["window_entries"],
            item["visit"]["frame_indices"],
            int(memory_config.frames),
            latent_frames,
        )
        for item in visit_recons
    ]
    if single_visit:
        item = visit_recons[0]
        reconstruction = item["reconstruction"]
        canonical_points = item["canonical_points"]
        frame_slots = np.asarray(reconstruction.frame_slots, dtype=np.int64)
        slot_frames = slot_camera_frames(
            item["visit"]["window_entries"],
            [int(index) for index in reconstruction.frame_window_indices],
        )
        pseudo_points = []
        pseudo_frames = []
        pseudo_conf = []
        slot_indices = []
        for slot in range(len(slot_frames)):
            mask = frame_slots == slot
            if not np.any(mask):
                continue
            pseudo_points.append(canonical_points[mask])
            pseudo_conf.append(reconstruction.point_conf[mask])
            pseudo_frames.append([slot_frames[slot]])
            slot_indices.append(np.flatnonzero(mask))
        if len(pseudo_points) < 2:
            record["skipped"] = "single visit has fewer than two frame views"
            return record
        consensus = build_visibility_consensus(
            pseudo_points,
            pseudo_frames,
            canonical_frame,
            (int(args.encode_height), int(args.encode_width)),
            voxel_size=float(args.voxel_size),
            min_visits=int(args.single_visit_min_static_views),
            point_conf_per_visit=pseudo_conf,
            min_visit_fraction=float(args.single_visit_min_static_fraction),
            surface_tolerance=float(args.visibility_surface_tolerance),
            surface_ratio=float(args.visibility_surface_ratio),
            conflict_weight=float(args.visibility_conflict_weight),
            max_conflict_fraction=float(args.visibility_max_conflict_fraction),
            consistency_sigma=float(args.visibility_consistency_sigma),
            observation_sigma=float(args.visibility_observation_sigma),
            grid_scale=int(args.visibility_grid_scale),
        )
        full_weights = np.zeros(len(canonical_points), dtype=np.float32)
        for indices, weights in zip(slot_indices, consensus["point_static_weight"]):
            full_weights[indices] = weights
        point_static_weights = [full_weights]
        record["evidence_mode"] = "intra_visit"
    else:
        consensus = build_visibility_consensus(
            [item["canonical_points"] for item in visit_recons],
            visit_frames,
            canonical_frame,
            (int(args.encode_height), int(args.encode_width)),
            voxel_size=float(args.voxel_size),
            min_visits=int(args.min_static_visits),
            point_conf_per_visit=[
                item["reconstruction"].point_conf for item in visit_recons
            ],
            min_visit_fraction=float(args.min_static_visit_fraction),
            surface_tolerance=float(args.visibility_surface_tolerance),
            surface_ratio=float(args.visibility_surface_ratio),
            conflict_weight=float(args.visibility_conflict_weight),
            max_conflict_fraction=float(args.visibility_max_conflict_fraction),
            consistency_sigma=float(args.visibility_consistency_sigma),
            observation_sigma=float(args.visibility_observation_sigma),
            grid_scale=int(args.visibility_grid_scale),
        )
        point_static_weights = consensus["point_static_weight"]
        record["evidence_mode"] = "cross_visit"
    record["visibility_consensus"] = {
        **consensus["stats"],
        "evidence_mode": record["evidence_mode"],
    }
    if consensus["stats"].get("static_voxels", 0) == 0:
        record["skipped"] = "no static voxels"
        return record

    surfels = build_segment_surfels(
        visit_recons,
        visit_latents,
        point_weights=point_static_weights,
        voxel_size=float(args.surfel_voxel_size),
        sigma_min=float(args.surfel_sigma_min),
        sigma_span=float(args.surfel_sigma_span),
        min_points_per_surfel=float(args.surfel_min_points),
    )
    if surfels is None:
        record["skipped"] = "no static surfels"
        return record
    record["surfels"] = {
        "count": int(len(surfels["positions"])),
        "voxels": int(len(np.unique(surfels["voxel_ids"]))),
        "mean_variance": round(float(surfels["variance"].mean()), 4),
        "mean_quality": round(float(surfels["quality"].mean()), 4),
    }

    qualities = [float(item["visit"]["quality"]) for item in visit_recons]
    first_frame_paths = [item["visit"]["frame_paths"] for item in visit_recons]
    if bool(args.appearance_weighting):
        _ensure_descriptors(
            first_frame_paths,
            int(memory_config.appearance_pool),
            descriptor_cache,
        )
        descriptors = [
            descriptor_cache.get(str(paths[0])) if paths else None
            for paths in first_frame_paths
        ]
    else:
        descriptors = [None for _ in visit_recons]
    image_size = (int(args.encode_height), int(args.encode_width))
    intrinsics = camera_intrinsics(int(args.encode_width), int(args.encode_height))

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
                    "skipped": (
                        f"shape mismatch {prototype_latent.shape} vs {latent_shape}"
                    ),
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
        if members and bool(args.member_filter):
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

        prototype_camera = resolve_prototype_camera(
            prototype,
            raw_index,
            positions,
            frames=int(memory_config.frames),
            frame_dt=float(memory_config.frame_dt),
            segment_length_m=float(memory_config.segment_length_m),
            min_progress_coverage=float(memory_config.min_progress_coverage),
        )
        fused_reliability = np.ones(
            (latent_frames, latent_h, latent_w), dtype=np.float32
        )
        fused_variance = None
        fused_band_precision = None
        static_memory_stats = {"applied": False}
        if prototype_camera is not None:
            prototype_window, prototype_indices = prototype_camera
            prototype_frames = visit_camera_frames(
                prototype_window,
                prototype_indices,
                int(memory_config.frames),
                latent_frames,
            )
            surfel_render = fuse_surfels_for_prototype(
                surfels,
                selected_indices,
                appearance,
                prototype_frames,
                canonical_frame,
                image_size,
                (latent_frames, latent_h, latent_w),
                intrinsics=intrinsics,
                robust_sigma=float(args.surfel_robust_sigma),
                depth_tolerance=float(args.surfel_depth_tolerance),
                depth_sigma=float(args.surfel_depth_sigma),
                n_visits=len(visit_latents),
            )
            if surfel_render is not None:
                surfel_confidence = surfel_render["confidence"]
                coverage = float((surfel_confidence > 0.05).mean())
                if coverage > float(args.static_memory_min_coverage):
                    reliability_scale = (
                        float(args.single_visit_static_reliability_scale)
                        if single_visit
                        else 1.0
                    )
                    if bool(args.posterior_fusion):
                        composed = compose_static_posterior(
                            prototype_latent,
                            surfel_render["latent"],
                            surfel_confidence,
                            rendered_variance=surfel_render.get("variance"),
                            reliability_target=float(
                                args.static_memory_reliability_target
                            ),
                            replacement_weight=float(
                                args.static_memory_replacement_weight
                            ),
                            reliability_scale=reliability_scale,
                            prior_variance=float(args.posterior_prior_variance),
                            observation_variance_floor=float(
                                args.posterior_observation_floor
                            ),
                            band_count=int(args.posterior_band_count),
                        )
                    else:
                        composed = compose_static_memory(
                            prototype_latent,
                            surfel_render["latent"],
                            surfel_confidence,
                            reliability_target=float(
                                args.static_memory_reliability_target
                            ),
                            replacement_weight=float(
                                args.static_memory_replacement_weight
                            ),
                            reliability_scale=reliability_scale,
                        )
                    fused = composed["latent"]
                    fused_reliability = composed["reliability"]
                    fused_variance = composed.get("variance")
                    fused_band_precision = composed.get("band_precision")
                    static_memory_stats = {
                        "applied": True,
                        "mode": (
                            "visibility_surfel_static_posterior"
                            if bool(args.posterior_fusion)
                            else "visibility_surfel_static_memory"
                        ),
                        "posterior_source": (
                            "vggt_surfel_posterior"
                            if bool(args.posterior_fusion)
                            else "legacy_linear"
                        ),
                        "evidence_mode": (
                            "intra_visit" if single_visit else "cross_visit"
                        ),
                        "n_visits": int(len(visit_recons)),
                        "reliability_scale": reliability_scale,
                        "reliability_target": float(
                            args.static_memory_reliability_target
                        ),
                        "replacement_weight": float(
                            args.static_memory_replacement_weight
                        ),
                        "latent_coverage": round(composed["coverage"], 4),
                        "mean_reliability": round(composed["mean_reliability"], 4),
                        "mean_variance": round(
                            float(composed.get("mean_variance", 0.0)), 4
                        ),
                        "surfels": surfel_render["stats"],
                        "voxel_size": float(args.surfel_voxel_size),
                    }
                else:
                    fused = prototype_latent.astype(np.float32)
            else:
                fused = prototype_latent.astype(np.float32)
        else:
            fused = prototype_latent.astype(np.float32)
        mean_confidence = (
            float(fused_reliability.mean()) if static_memory_stats["applied"] else 0.0
        )
        static_fraction = (
            float((fused_reliability > 0.05).mean())
            if static_memory_stats["applied"]
            else 0.0
        )
        mean_static_mass = float(
            static_memory_stats.get("surfels", {}).get("mean_support", 0.0)
        )
        diagnostics_out = {
            "clip_path": clip_path,
            "visits": int(len(selected_indices)),
            "mean_confidence": round(mean_confidence, 6),
            "mean_static_mass": round(mean_static_mass, 6),
            "static_fraction": round(static_fraction, 6),
            "signal_scale": round(float(np.mean(fused.astype(np.float64) ** 2)), 6),
            "cluster_members_available": bool(members),
            "cluster_members_matched": int(len(selected_indices)),
            "appearance_weights": [
                round(float(appearance[i]), 4) for i in selected_indices
            ],
            "static_memory": static_memory_stats,
        }
        fused_name = fusion_cache_name(clip_path, memory_config)
        fused_path = os.path.join(out_root, "fused_clips", fused_name)
        os.makedirs(os.path.dirname(fused_path), exist_ok=True)
        fused_payload = {
            "latents": fused.astype(np.float16),
            "reliability": fused_reliability.astype(np.float16),
        }
        if fused_variance is not None:
            fused_payload["variance"] = fused_variance.astype(np.float16)
        if fused_band_precision is not None:
            fused_payload["band_precision"] = fused_band_precision.astype(np.float16)
        fused_abs = os.path.abspath(fused_path)
        temp_path = (
            os.path.splitext(fused_abs)[0] + f".tmp{os.getpid()}.npz"
        )
        np.savez(temp_path, **fused_payload)
        os.replace(temp_path, fused_abs)
        diagnostics_out["fused_path"] = os.path.join("fused_clips", fused_name)
        record["prototypes"].append(diagnostics_out)
        log(
            f"segment={segment_key} prototype={os.path.basename(clip_path)} "
            f"visits={diagnostics_out['visits']} "
            f"rel={diagnostics_out['mean_confidence']:.4f} "
            f"static={diagnostics_out['static_fraction']:.4f}"
        )
    record["seconds"] = round(time.time() - started, 2)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--memory",
        default=os.path.join(
            OUTPUTS_ROOT, "memory", "trainval_layered", "memory_index.json"
        ),
    )
    parser.add_argument("--index", default=clip_index_path("trainval"))
    parser.add_argument(
        "--out-root",
        default=os.path.join(OUTPUTS_ROOT, "memory", "trainval_3d_ssm_unified"),
    )
    parser.add_argument("--vggt-root", default=VGGT_ROOT)
    parser.add_argument("--vggt-checkpoint", default=VGGT_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--segment-file", default="")
    parser.add_argument("--max-segments", type=int, default=0)
    parser.add_argument(
        "--segment-sampling", choices=("ordered", "random"), default="ordered"
    )
    parser.add_argument("--min-valid-visits", type=int, default=1)
    parser.add_argument("--single-visit-3d", type=int, default=1)
    parser.add_argument("--single-visit-min-static-views", type=int, default=2)
    parser.add_argument("--single-visit-min-static-fraction", type=float, default=0.25)
    parser.add_argument(
        "--single-visit-static-reliability-scale", type=float, default=0.5
    )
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
    parser.add_argument("--visibility-surface-tolerance", type=float, default=0.75)
    parser.add_argument("--visibility-surface-ratio", type=float, default=0.06)
    parser.add_argument("--visibility-conflict-weight", type=float, default=1.0)
    parser.add_argument("--visibility-max-conflict-fraction", type=float, default=0.5)
    parser.add_argument("--visibility-consistency-sigma", type=float, default=0.75)
    parser.add_argument("--visibility-observation-sigma", type=float, default=0.75)
    parser.add_argument("--visibility-grid-scale", type=int, default=4)
    parser.add_argument("--surfel-voxel-size", type=float, default=0.5)
    parser.add_argument("--surfel-sigma-min", type=float, default=0.05)
    parser.add_argument("--surfel-sigma-span", type=float, default=0.5)
    parser.add_argument("--surfel-min-points", type=float, default=4.0)
    parser.add_argument("--surfel-robust-sigma", type=float, default=0.5)
    parser.add_argument("--surfel-depth-tolerance", type=float, default=0.75)
    parser.add_argument("--surfel-depth-sigma", type=float, default=0.5)
    parser.add_argument("--static-memory-reliability-target", type=float, default=0.5)
    parser.add_argument("--static-memory-replacement-weight", type=float, default=1.0)
    parser.add_argument("--static-memory-min-coverage", type=float, default=0.02)
    parser.add_argument("--posterior-fusion", type=int, default=1)
    parser.add_argument("--posterior-prior-variance", type=float, default=0.25)
    parser.add_argument("--posterior-observation-floor", type=float, default=0.02)
    parser.add_argument("--posterior-band-count", type=int, default=4)
    parser.add_argument("--member-filter", type=int, default=1)
    parser.add_argument("--appearance-weighting", type=int, default=1)
    parser.add_argument("--appearance-floor", type=float, default=0.05)
    parser.add_argument("--appearance-power", type=float, default=4.0)
    parser.add_argument("--encode-height", type=int, default=384)
    parser.add_argument("--encode-width", type=int, default=672)
    parser.add_argument("--encode-workers", type=int, default=32)
    parser.add_argument("--latent-cache-size", type=int, default=64)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--sidecar-name", default="")
    parser.add_argument("--summary-name", default="")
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
            "structure_consistency_tau": memory_values.get(
                "structure_consistency_tau", 4.0
            ),
        }
    )
    memory_config = MemoryConfig.from_mapping(memory_values)
    args.cache_dir = args.cache_dir or os.path.join(args.out_root, "vggt_cache")
    os.makedirs(args.cache_dir, exist_ok=True)
    _load_or_copy_memory_root(args.memory, args.out_root)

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
    if int(args.num_shards) > 1:
        if not 0 <= int(args.shard_index) < int(args.num_shards):
            raise ValueError(
                f"shard_index={args.shard_index} out of range for "
                f"num_shards={args.num_shards}"
            )
        filtered_keys = [
            key
            for index, key in enumerate(filtered_keys)
            if index % int(args.num_shards) == int(args.shard_index)
        ]
    if int(args.max_segments) > 0:
        filtered_keys = filtered_keys[: int(args.max_segments)]
    log(
        f"memory={args.memory} segments={len(segments)} selected={len(filtered_keys)} "
        f"shard={args.shard_index}/{args.num_shards} out={args.out_root}"
    )
    if not filtered_keys:
        raise ValueError("no memory segments selected")

    sidecar_dir = os.path.join(args.out_root, "sidecar")
    os.makedirs(sidecar_dir, exist_ok=True)
    if args.sidecar_name:
        sidecar_name = str(args.sidecar_name)
    elif int(args.num_shards) > 1:
        sidecar_name = f"segments_shard_{int(args.shard_index)}.jsonl"
    else:
        sidecar_name = "segments.jsonl"
    sidecar_path = os.path.join(sidecar_dir, sidecar_name)
    done_keys: set[str] = set()
    if bool(args.resume) and os.path.isfile(sidecar_path):
        with open(sidecar_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = row.get("segment_key")
                if not key or row.get("error"):
                    continue
                done_keys.add(str(key))
        filtered_keys = [key for key in filtered_keys if key not in done_keys]
        log(
            f"resume sidecar={sidecar_path} completed={len(done_keys)} "
            f"pending={len(filtered_keys)}"
        )
    if args.summary_name:
        summary_filename = str(args.summary_name)
    else:
        summary_filename = (
            f"summary_shard_{int(args.shard_index)}.json"
            if int(args.num_shards) > 1
            else "summary.json"
        )
    if not filtered_keys:
        summary = {
            "memory": args.memory,
            "out_root": args.out_root,
            "shard_index": int(args.shard_index),
            "num_shards": int(args.num_shards),
            "sidecar": sidecar_path,
            "requested_segments": 0,
            "pending_segments": 0,
            "resumed_segments": len(done_keys),
            "processed_segments": 0,
            "fused_prototypes": 0,
            "seconds": 0.0,
            "config": vars(args),
        }
        save_json(
            os.path.join(args.out_root, summary_filename),
            summary,
            config=vars(args),
        )
        log("no pending segments; skipping model load")
        return

    raw_index, positions = load_index(args.index)
    log("loading VGGT and VAE")
    vggt_model = load_vggt_model(
        args.vggt_root, args.vggt_checkpoint, device=args.device
    )
    from memwam.memory.encoding import build_vae

    vae = build_vae(args.device)
    latent_cache: collections.OrderedDict = collections.OrderedDict()
    descriptor_cache: dict[str, np.ndarray] = {}
    processed_count = 0
    fused_count = 0
    started = time.time()
    record_handle = open(
        sidecar_path,
        "a" if bool(args.resume) else "w",
        encoding="utf-8",
    )
    try:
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
                )
            except Exception as error:
                log(f"segment={segment_key} failed: {error}")
                record = {"segment_key": segment_key, "error": str(error)}
            record_handle.write(json.dumps(record) + "\n")
            record_handle.flush()
            if record.get("visits_used", 0) >= 1:
                processed_count += 1
            fused_count += len(record.get("prototypes", []))
            log(
                f"[{number + 1}/{len(filtered_keys)}] segment={segment_key} "
                f"visits={record.get('visits_used', 0)} "
                f"prototypes={len(record.get('prototypes', []))} "
                f"elapsed={time.time() - started:.0f}s"
            )
    finally:
        record_handle.close()
    summary = {
        "memory": args.memory,
        "out_root": args.out_root,
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
        "sidecar": sidecar_path,
        "requested_segments": len(filtered_keys),
        "pending_segments": len(filtered_keys),
        "resumed_segments": len(done_keys),
        "processed_segments": processed_count,
        "fused_prototypes": int(fused_count),
        "seconds": round(time.time() - started, 1),
        "config": vars(args),
    }
    save_json(
        os.path.join(args.out_root, summary_filename),
        summary,
        config=vars(args),
    )
    log(f"done fused_prototypes={summary['fused_prototypes']} seconds={summary['seconds']}")


if __name__ == "__main__":
    main()
