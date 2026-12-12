"""Compare the memory gate against the plain sampler on a whole split.

Every sample is drawn with the same joint sampler and the same start noise, so
the only difference between the policies is the memory conditioning:

* ``base``   - ``alpha = 0``: plain action flow from noise (the original model);
* ``memory`` - learned ``alpha`` for the flow start plus the learned additive
  bias ``b`` on the video-side memory K/V;
* ``alpha*`` - fixed injection strengths, kept as references.

The split is streamed in batches: latents and memory clips are cached on disk,
trajectories are scored by a recycled PDM worker pool, and rows are appended to
``rows.jsonl`` so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dcrm.eval.metrics import ade as trajectory_ade
from dcrm.rfwm.familiarity.gate import AlphaGate, BiasGate
from scripts.gate_pdm import (
    EXPOSURE_BUCKETS,
    FIXED_PROMPT,
    H,
    features_of,
    load_model,
    traj_to_action,
)
from scripts.train_gate_reinforce import (
    LatentCache,
    MemoryClipCache,
    RecyclingPool,
    actions_to_traj,
    compact_memory_paths,
    resident_mb,
    sample_actions,
)


def log(message: str) -> None:
    print(message, flush=True)


def noise_for(token: str, seed: int) -> torch.Tensor:
    """Deterministic start noise per (token, seed) so all policies stay paired."""
    state = np.random.RandomState((int(token[:8], 16) + 7919 * seed) % (2**31))
    return torch.from_numpy(state.randn(H, 3).astype(np.float32))


def summarize(rows: list[dict], names: list[str], partial: bool) -> dict:
    """Mean PDMS per policy plus the paired gain against the plain sampler."""
    base = np.asarray([row["base"] for row in rows], dtype=np.float64)
    out = {
        "n": len(rows),
        "partial": partial,
        "base_pdms": round(float(np.nanmean(base)), 4),
        "policies": {},
    }
    for name in names:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        valid = np.isfinite(values) & np.isfinite(base)
        delta = values[valid] - base[valid]
        out["policies"][name] = {
            "pdms": round(float(np.nanmean(values)), 4),
            "gain_vs_base": round(float(delta.mean()), 4),
            "gain_se": round(float(delta.std(ddof=1) / np.sqrt(len(delta))), 4),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
            "n": int(valid.sum()),
            "nan": int((~np.isfinite(values)).sum()),
        }
        if name == "memory":
            out["policies"][name]["alpha_mean"] = round(float(np.mean([row["alpha"] for row in rows])), 3)
            if "bias" in rows[0]:
                out["policies"][name]["bias_mean"] = round(float(np.mean([row["bias"] for row in rows])), 3)
    for lo, hi in EXPOSURE_BUCKETS:
        subset = [row for row in rows if lo <= row["exposure"] <= hi]
        if not subset:
            continue
        entry = {"n": len(subset), "base": round(float(np.mean([row["base"] for row in subset])), 4)}
        for name in names:
            entry[name] = round(float(np.mean([row[name] for row in subset])), 4)
        out[f"exp{lo}-{hi if hi < 10**9 else 'inf'}"] = entry
    # The plain sampler fails outright on some scenes; report them separately
    # because a single rescue dominates the mean gain of a small sample.
    zero = np.isfinite(base) & (base == 0.0)
    if zero.any():
        entry = {"n": int(zero.sum())}
        for name in names:
            values = np.asarray([row[name] for row in rows], dtype=np.float64)[zero]
            entry[name] = round(float(np.nanmean(values)), 4)
        out["base_zero"] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--alpha-model", default="")
    parser.add_argument("--video-gate", default="")
    parser.add_argument("--memory-index", default="")
    parser.add_argument("--latent-cache", default="")
    parser.add_argument("--fixed-alphas", default="", help="comma separated reference injections")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pool-refresh", type=int, default=200)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    records = json.load(open(args.records, encoding="utf-8"))
    records = [record for record in records if "mem_log" in record and "mem_traj" in record]
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise SystemExit("no records with memory")
    log(f"records={len(records)} logs={len({record['log'] for record in records})}")

    rows_path = os.path.join(args.out, "rows.jsonl")
    rows = []
    done = set()
    if os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                rows.append(row)
                done.add(row["token"])
        log(f"resume: {len(done)} rows already scored")

    host = load_model(prompt=FIXED_PROMPT, checkpoint=args.checkpoint)
    alpha_gate = AlphaGate.load(args.alpha_model) if args.alpha_model else None
    bias_gate = BiasGate.load(args.video_gate) if args.video_gate else None
    if bias_gate is not None and args.memory_index == "":
        raise SystemExit("--video-gate requires --memory-index")

    raw = np.stack([features_of(record) for record in records]).astype(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite memory features")
    alphas = alpha_gate.predict_alpha(raw) if alpha_gate is not None else np.zeros(len(records))
    biases = bias_gate.predict_bias(raw) if bias_gate is not None else np.zeros(len(records))

    cache_dir = args.latent_cache or os.path.join(args.out, "latents")
    latent_cache = LatentCache(host, cache_dir, args.threads)
    clip_cache = None
    if bias_gate is not None:
        clip_index = json.load(open(args.memory_index, encoding="utf-8"))
        memory_paths = compact_memory_paths(records, clip_index)
        del clip_index
        clip_cache = MemoryClipCache(host, os.path.join(cache_dir, "memory"), memory_paths, args.threads)
        log(f"memory clips={len(memory_paths)}")

    priors = {
        record["token"]: torch.from_numpy(
            traj_to_action(np.asarray(record["mem_traj"], dtype=np.float32))
        )
        for record in records
    }
    fixed = [float(part) for part in args.fixed_alphas.split(",") if part.strip()]
    names = ["base"] + (["memory"] if alpha_gate is not None else []) + [f"alpha{value:g}" for value in fixed]

    pending = [index for index, record in enumerate(records) if record["token"] not in done]
    log(f"names={names} pending={len(pending)} batch={args.batch} seeds={args.seeds}")

    rows_handle = open(rows_path, "a", encoding="utf-8")
    with RecyclingPool(args.split, args.workers, args.pool_refresh) as pool:
        for start in range(0, len(pending), args.batch):
            chunk = [records[index] for index in pending[start : start + args.batch]]
            positions = pending[start : start + args.batch]
            tokens = [record["token"] for record in chunk]
            latents = latent_cache.get_many(chunk)
            clips = clip_cache.get_many(chunk) if clip_cache is not None else None

            specs = [("base", np.zeros(len(chunk)), None)]
            if alpha_gate is not None:
                specs.append(("memory", alphas[positions], biases[positions] if bias_gate is not None else None))
            for value in fixed:
                specs.append((f"alpha{value:g}", np.full(len(chunk), value), None))

            results = {name: [] for name, _, _ in specs}
            for name, alpha_values, bias_values in specs:
                for seed in range(args.seeds):
                    noises = {token: noise_for(token, seed) for token in tokens}
                    actions = sample_actions(
                        host,
                        chunk,
                        latents,
                        clips if bias_values is not None else None,
                        priors,
                        noises,
                        torch.as_tensor(alpha_values, device=host.cfg.device, dtype=torch.float32),
                        torch.as_tensor(bias_values, device=host.cfg.device, dtype=torch.float32)
                        if bias_values is not None
                        else None,
                        args.steps,
                    )
                    results[name].append(actions_to_traj(actions))

            requests, owners = [], []
            for name, _, _ in specs:
                for seed_actions in results[name]:
                    for record, traj in zip(chunk, seed_actions):
                        requests.append((record["log"], record["token"], traj))
                        owners.append((name, record["token"]))
            scores = pool.score(requests)
            table = {}
            for (name, token), score in zip(owners, scores):
                table.setdefault(token, {}).setdefault(name, []).append(score)

            for offset, (record, position) in enumerate(zip(chunk, positions)):
                entry = {
                    "token": record["token"],
                    "log": record["log"],
                    "exposure": record["exposure"],
                    "alpha": float(alphas[position]),
                    "ade_mem": float(record.get("mem_ade", float("nan"))),
                    "ade": float(
                        trajectory_ade(
                            results["base"][0][offset],
                            np.asarray(record["future"], dtype=np.float64),
                        )
                    ),
                }
                if bias_gate is not None:
                    entry["bias"] = float(biases[position])
                for name in names:
                    entry[name] = float(np.nanmean(table[record["token"]][name]))
                rows.append(entry)
                rows_handle.write(json.dumps(entry) + "\n")
            rows_handle.flush()

            if (start // args.batch + 1) % args.log_every == 0:
                summary = summarize(rows, names, partial=True)
                workers_ram = " ".join(f"{pid}:{resident_mb(pid):.0f}" for pid in pool.pids)
                log(
                    f"{len(rows)}/{len(records)} base={summary['base_pdms']} "
                    + " ".join(
                        f"{name}={summary['policies'][name]['pdms']}({summary['policies'][name]['gain_vs_base']:+.4f})"
                        for name in names
                        if name != "base"
                    )
                    + f" ram self={resident_mb():.0f}MB pool=[{workers_ram}]"
                )
                with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
                    json.dump(summary, handle, indent=1)
    rows_handle.close()

    summary = summarize(rows, names, partial=False)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
