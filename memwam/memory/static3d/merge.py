"""Incremental posterior memory bank seeding, missing-segment listing and merge."""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import time

import numpy as np

from memwam.experiments.provenance import save_json
from memwam.memory.config import MemoryConfig
from memwam.memory.encoding import fusion_cache_name
from memwam.memory.static3d.posterior import (
    derive_variance_from_reliability,
    spectral_precision_summary,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _memory_config(memory: dict) -> MemoryConfig:
    values = dict(memory.get("config", {}))
    values.update(
        {
            "structure_bands": values.get("structure_bands", 4),
            "structure_weight": values.get("structure_weight", 0.9),
            "structure_band_decay": values.get("structure_band_decay", 1.0),
            "structure_variance_tau": values.get("structure_variance_tau", 4.0),
            "structure_consistency_tau": values.get(
                "structure_consistency_tau", 4.0
            ),
        }
    )
    return MemoryConfig.from_mapping(values)


def _atomic_save_npz(path: str, payload: dict) -> None:
    absolute = os.path.abspath(path)
    os.makedirs(os.path.dirname(absolute), exist_ok=True)
    temp = os.path.splitext(absolute)[0] + f".tmp{os.getpid()}.npz"
    np.savez(temp, **payload)
    os.replace(temp, absolute)


def _source_fused_name(prototype: dict, config: MemoryConfig) -> str:
    fused = str(prototype.get("fused_path", "") or "")
    if fused:
        return os.path.basename(fused)
    return fusion_cache_name(str(prototype.get("clip_path", "")), config)


def _upgrade_prototype(
    prototype: dict,
    source_fused_dir: str,
    out_fused_dir: str,
    config: MemoryConfig,
    bands: int,
) -> tuple[dict | None, str]:
    source_name = _source_fused_name(prototype, config)
    source_path = os.path.join(source_fused_dir, source_name)
    if not os.path.isfile(source_path):
        return None, "missing_source"
    target_path = os.path.join(out_fused_dir, source_name)
    with np.load(source_path) as clip:
        latents = np.asarray(clip["latents"], dtype=np.float32)
        reliability = (
            np.asarray(clip["reliability"], dtype=np.float32)
            if "reliability" in clip.files
            else np.ones(latents.shape[1:], dtype=np.float32)
        )
        has_variance = "variance" in clip.files
        has_band = "band_precision" in clip.files
        variance = (
            np.asarray(clip["variance"], dtype=np.float32)
            if has_variance
            else None
        )
        band_precision = (
            np.asarray(clip["band_precision"], dtype=np.float32)
            if has_band
            else None
        )
    if not has_variance:
        variance = derive_variance_from_reliability(reliability)
    if not has_band or band_precision is None or band_precision.shape != (
        int(bands),
        latents.shape[1],
    ):
        band_precision, _ = spectral_precision_summary(
            latents, reliability, bands=int(bands)
        )
    if os.path.isfile(target_path) and has_variance and has_band:
        status = "already_posterior"
    else:
        _atomic_save_npz(
            target_path,
            {
                "latents": latents.astype(np.float16),
                "reliability": reliability.astype(np.float16),
                "variance": variance.astype(np.float16),
                "band_precision": band_precision.astype(np.float16),
            },
        )
        status = "upgraded"
    updated = dict(prototype)
    updated["fused_path"] = os.path.join("fused_clips", source_name)
    static_memory = dict(updated.get("static_memory") or {})
    if not static_memory.get("posterior_source"):
        static_memory["posterior_source"] = "reliability_fallback"
    static_memory["mean_variance"] = round(float(variance.mean()), 4)
    updated["static_memory"] = static_memory
    return updated, status


def seed_existing(
    source_root: str,
    out_root: str,
    *,
    bands: int = 4,
    overwrite_sidecar: bool = True,
    workers: int = 32,
) -> dict:
    """Copy/upgrade existing static clips into a posterior-ready output root."""
    source_root = os.path.abspath(source_root)
    out_root = os.path.abspath(out_root)
    memory_path = os.path.join(source_root, "memory_index.json")
    with open(memory_path, "r", encoding="utf-8") as handle:
        memory = json.load(handle)
    config = _memory_config(memory)
    source_fused_dir = os.path.join(source_root, "fused_clips")
    out_fused_dir = os.path.join(out_root, "fused_clips")
    out_sidecar_dir = os.path.join(out_root, "sidecar")
    os.makedirs(out_fused_dir, exist_ok=True)
    os.makedirs(out_sidecar_dir, exist_ok=True)
    target_memory = os.path.join(out_root, "memory_index.json")
    if not os.path.exists(target_memory):
        try:
            os.link(memory_path, target_memory)
        except OSError:
            shutil.copyfile(memory_path, target_memory)
    source_sidecar = os.path.join(source_root, "sidecar", "segments.jsonl")
    rows = []
    with open(source_sidecar, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    tasks = []
    for row_index, row in enumerate(rows):
        for prototype_index, prototype in enumerate(row.get("prototypes", [])):
            tasks.append((row_index, prototype_index, prototype))
    log(
        f"seeding source_rows={len(rows)} prototypes={len(tasks)} "
        f"workers={int(workers)}"
    )
    results = {}
    counts = {
        "rows": 0,
        "prototypes": 0,
        "missing_source": 0,
        "upgraded": 0,
        "already_posterior": 0,
    }
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(int(workers), 1)
    ) as pool:
        futures = {
            pool.submit(
                _upgrade_prototype,
                prototype,
                source_fused_dir,
                out_fused_dir,
                config,
                int(bands),
            ): (row_index, prototype_index)
            for row_index, prototype_index, prototype in tasks
        }
        done = 0
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            updated, status = future.result()
            counts[status] = counts.get(status, 0) + 1
            if updated is not None:
                results[key] = updated
            done += 1
            if done % 500 == 0 or done == len(tasks):
                log(
                    f"seeded prototypes={done}/{len(tasks)} "
                    f"elapsed={time.time() - started:.0f}s counts={counts}"
                )
    out_rows = []
    for row_index, row in enumerate(rows):
        kept = []
        for prototype_index in range(len(row.get("prototypes", []))):
            updated = results.get((row_index, prototype_index))
            if updated is not None:
                kept.append(updated)
        if not kept:
            continue
        updated_row = dict(row)
        updated_row["prototypes"] = kept
        out_rows.append(updated_row)
    counts["rows"] = len(out_rows)
    counts["prototypes"] = sum(len(row["prototypes"]) for row in out_rows)
    target_sidecar = os.path.join(out_sidecar_dir, "segments.jsonl")
    mode = "w" if overwrite_sidecar else "a"
    with open(target_sidecar, mode, encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row) + "\n")
    log(
        f"seeded rows={counts['rows']} prototypes={counts['prototypes']} "
        f"upgraded={counts['upgraded']} already={counts['already_posterior']} "
        f"missing_source={counts['missing_source']} "
        f"elapsed={time.time() - started:.0f}s"
    )
    return counts


def list_missing(out_root: str) -> dict:
    """Write missing segment keys (never handled or errored) as a JSON list."""
    out_root = os.path.abspath(out_root)
    memory_path = os.path.join(out_root, "memory_index.json")
    with open(memory_path, "r", encoding="utf-8") as handle:
        memory = json.load(handle)
    segments = memory.get("segments", {})
    handled = set()
    sidecar_files = [os.path.join(out_root, "sidecar", "segments.jsonl")]
    sidecar_files.extend(
        sorted(glob.glob(os.path.join(out_root, "sidecar", "segments_shard_*.jsonl")))
    )
    for path in sidecar_files:
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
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
                handled.add(str(key))
    missing = [key for key in segments if key not in handled]
    missing.sort(
        key=lambda key: (
            -int(segments[key].get("n_valid_visits", 0)),
            key,
        )
    )
    output_path = os.path.join(out_root, "sidecar", "missing_segments.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(missing, handle)
    valid_visits = sum(
        int(segments[key].get("n_valid_visits", 0)) for key in missing
    )
    prototypes = sum(
        len(segments[key].get("prototypes", [])) for key in missing
    )
    log(
        f"total_segments={len(segments)} handled={len(handled)} "
        f"missing={len(missing)} missing_valid_visits={valid_visits} "
        f"missing_prototypes={prototypes} -> {output_path}"
    )
    return {
        "total_segments": len(segments),
        "handled_segments": len(handled),
        "missing_segments": len(missing),
        "missing_valid_visits": valid_visits,
        "missing_prototypes": prototypes,
    }


def merge_bank(
    out_root: str,
    *,
    bands: int = 4,
    verify: bool = True,
) -> dict:
    """Merge seed and shard sidecars into the final sidecar and summary."""
    out_root = os.path.abspath(out_root)
    memory_path = os.path.join(out_root, "memory_index.json")
    with open(memory_path, "r", encoding="utf-8") as handle:
        memory = json.load(handle)
    segments = memory.get("segments", {})
    sidecar_files = [os.path.join(out_root, "sidecar", "segments.jsonl")]
    sidecar_files.extend(
        sorted(glob.glob(os.path.join(out_root, "sidecar", "segments_shard_*.jsonl")))
    )
    rows_by_key = {}
    sources = set()
    for path in sidecar_files:
        if not os.path.isfile(path):
            continue
        sources.add(os.path.basename(path))
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = row.get("segment_key")
                if not key:
                    continue
                key = str(key)
                previous = rows_by_key.get(key)
                if row.get("error"):
                    if previous is None or previous.get("error"):
                        rows_by_key[key] = row
                    continue
                has_prototypes = bool(row.get("prototypes"))
                previous_has = bool(previous and previous.get("prototypes"))
                if previous is None or has_prototypes or not previous_has:
                    rows_by_key[key] = row
    rows = [rows_by_key[key] for key in sorted(rows_by_key)]
    target_sidecar = os.path.join(out_root, "sidecar", "segments.jsonl")
    temp_sidecar = target_sidecar + f".tmp{os.getpid()}"
    with open(temp_sidecar, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    os.replace(temp_sidecar, target_sidecar)
    covered_segments = 0
    prototype_count = 0
    missing_segments = []
    posterior_sources = {}
    missing_fused = 0
    missing_fields = 0
    fused_dir = os.path.join(out_root, "fused_clips")
    for key, segment in segments.items():
        row = rows_by_key.get(str(key))
        if row is None or row.get("error"):
            missing_segments.append(key)
            continue
        if row.get("prototypes"):
            covered_segments += 1
        else:
            covered_segments += 1
        for prototype in row.get("prototypes", []):
            prototype_count += 1
            static = prototype.get("static_memory") or {}
            source = str(static.get("posterior_source", "unknown"))
            posterior_sources[source] = posterior_sources.get(source, 0) + 1
            fused = str(prototype.get("fused_path", ""))
            fused_path = (
                fused
                if os.path.isabs(fused)
                else os.path.join(out_root, fused)
            )
            if not os.path.isfile(fused_path):
                fused_path = os.path.join(fused_dir, os.path.basename(fused))
            if not os.path.isfile(fused_path):
                missing_fused += 1
                continue
            if verify:
                try:
                    with np.load(fused_path) as clip:
                        fields = set(clip.files)
                        if "latents" not in fields or "reliability" not in fields:
                            missing_fields += 1
                        elif "variance" not in fields or "band_precision" not in fields:
                            missing_fields += 1
                        elif clip["band_precision"].shape[0] != int(bands):
                            missing_fields += 1
                except Exception:
                    missing_fused += 1
    missing_path = os.path.join(out_root, "sidecar", "missing_segments.json")
    with open(missing_path, "w", encoding="utf-8") as handle:
        json.dump(sorted(missing_segments), handle)
    summary = {
        "memory": memory_path,
        "out_root": out_root,
        "requested_segments": len(segments),
        "processed_segments": covered_segments,
        "fused_prototypes": prototype_count,
        "missing_segments": len(missing_segments),
        "missing_fused_clips": missing_fused,
        "missing_or_invalid_fields": missing_fields,
        "coverage_fraction": round(
            covered_segments / max(len(segments), 1), 4
        ),
        "posterior_sources": posterior_sources,
        "merged_sidecars": sorted(sources),
        "seconds": round(time.time(), 1),
    }
    save_json(
        os.path.join(out_root, "summary.json"),
        summary,
        config={"out_root": out_root, "bands": int(bands)},
    )
    log(
        f"merged segments={covered_segments}/{len(segments)} "
        f"prototypes={prototype_count} missing_segments={len(missing_segments)} "
        f"missing_fused={missing_fused} missing_fields={missing_fields} "
        f"sources={posterior_sources}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    seed = subparsers.add_parser("seed")
    seed.add_argument("--source-root", required=True)
    seed.add_argument("--out-root", required=True)
    seed.add_argument("--bands", type=int, default=4)
    seed.add_argument("--overwrite-sidecar", type=int, default=1)
    seed.add_argument("--workers", type=int, default=32)
    missing = subparsers.add_parser("list-missing")
    missing.add_argument("--out-root", required=True)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--out-root", required=True)
    merge.add_argument("--bands", type=int, default=4)
    merge.add_argument("--verify", type=int, default=1)
    args = parser.parse_args()
    if args.command == "seed":
        seed_existing(
            args.source_root,
            args.out_root,
            bands=int(args.bands),
            overwrite_sidecar=bool(args.overwrite_sidecar),
            workers=int(args.workers),
        )
    elif args.command == "list-missing":
        list_missing(args.out_root)
    else:
        merge_bank(
            args.out_root,
            bands=int(args.bands),
            verify=bool(args.verify),
        )


if __name__ == "__main__":
    main()
