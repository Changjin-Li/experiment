"""P0: verify that the place unit is meaningful.

For places with >= 2 visits, compare future latents from the same place with
latents from different places. Reports same-vs-different AUROC, retrieval
precision@1, and repeatability (mean same-place cosine similarity).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.paths import VIDEO_MEMORY_DIR, place_index_path, result_path

PLACE_INDEX = place_index_path("mini")
MEM = VIDEO_MEMORY_DIR
OUT = result_path("place_unit_eval.json")


def find_latent(token: str, latent_dir: str, log: str) -> str | None:
    patterns = [
        os.path.join(latent_dir, f"{log}_{token}_s1.npz"),
        os.path.join(latent_dir, f"s1_{log}_{token}.npz"),
        os.path.join(latent_dir, f"{token}_s1.npz"),
        os.path.join(latent_dir, f"*{token}*s1*.npz"),
        os.path.join(latent_dir, f"*{token}*.npz"),
    ]
    for p in patterns:
        hits = glob.glob(p)
        if hits:
            return hits[0]
    return None


def load_vec(path: str, key: str = "latents") -> np.ndarray:
    data = np.load(path)
    if key not in data:
        key = "latents" if "latents" in data else list(data.keys())[0]
    v = np.asarray(data[key], dtype=np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-8)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC; higher similarity means same place."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv)
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    for v in np.unique(allv):
        idx = np.where(allv == v)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    r_pos = ranks[: len(pos)]
    return float((r_pos.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bucket(n: int) -> str:
    if n >= 10:
        return "10+"
    if n >= 5:
        return "5-9"
    return str(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--place-index", default=PLACE_INDEX)
    ap.add_argument("--latent-dir", default=MEM)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-diff-pairs", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vector-key", default="latents", choices=("latents", "scene_token"))
    args = ap.parse_args()

    data = json.load(open(args.place_index))
    groups = {}
    for key, info in data["places"].items():
        visits = []
        for v in info["visits"]:
            path = find_latent(v["token"], args.latent_dir, v["log"])
            if path:
                visits.append(load_vec(path, args.vector_key))
        if len(visits) >= 2:
            groups[key] = np.stack(visits)

    if not groups:
        print("no places with >=2 encoded latents; provide --latent-dir", flush=True)
        return

    pos = []
    pos_buckets = []
    for key, g in groups.items():
        b = bucket(len(g))
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                pos.append(float(g[i] @ g[j]))
                pos_buckets.append(b)
    pos = np.asarray(pos)
    pos_buckets = np.asarray(pos_buckets)

    rng = np.random.default_rng(args.seed)
    keys = list(groups)
    neg = []
    for _ in range(min(args.max_diff_pairs, max(len(pos) * 4, 1))):
        a, b = rng.choice(len(keys), size=2, replace=False)
        ga, gb = groups[keys[a]], groups[keys[b]]
        i, j = rng.integers(len(ga)), rng.integers(len(gb))
        neg.append(float(ga[i] @ gb[j]))
    neg = np.asarray(neg)

    # retrieval precision@1: nearest other visit should be from the same place
    hits, total = 0, 0
    for key, g in groups.items():
        for i in range(len(g)):
            best_key, best_sim = None, -2.0
            for other_key, other in groups.items():
                if other_key == key:
                    sims = g @ other.T
                    sims[i] = -2.0
                    s = float(sims.max())
                else:
                    s = float((g[i] @ other.T).max())
                if s > best_sim:
                    best_sim, best_key = s, other_key
            hits += int(best_key == key)
            total += 1

    breakdown = {}
    for b in ("2", "3", "4", "5-9", "10+"):
        mask = pos_buckets == b
        if not mask.any():
            continue
        breakdown[b] = {
            "n_places": int(sum(1 for g in groups.values() if bucket(len(g)) == b)),
            "n_pairs": int(mask.sum()),
            "kappa": round(float(pos[mask].mean()), 4),
            "auroc": round(auroc(pos[mask], neg), 4),
        }

    result = {
        "n_places": len(groups),
        "n_same_pairs": int(len(pos)),
        "n_diff_pairs": int(len(neg)),
        "same_mean": round(float(pos.mean()), 4),
        "diff_mean": round(float(neg.mean()), 4),
        "auroc": round(auroc(pos, neg), 4),
        "retrieval_precision_at1": round(hits / max(total, 1), 4),
        "repeatability_kappa": round(float(pos.mean()), 4),
        "kappa_by_exposure": breakdown,
        "vector_key": args.vector_key,
        "stats": data.get("stats", {}),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
