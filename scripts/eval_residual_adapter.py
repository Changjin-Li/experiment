"""Module probes on mini place latents.

1) Compatibility score vs actual prototype error: does cosine between the
   current scene token and the prototype's scene token predict the future
   latent error?  (validates the `compat` gate feature)
2) Leave-place-out residual adapter: PCA + ridge maps (prototype future,
   current observation) to the real future.  (validates the Delta_theta design)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.paths import PLACE_LATENTS_DIR, place_index_path, result_path

PLACE = place_index_path("mini")
LAT = PLACE_LATENTS_DIR
OUT = result_path("module_probe.json")


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-8))


def spearman(x, y):
    def rank(a):
        a = np.asarray(a)
        order = np.argsort(a)
        r = np.empty(len(a), dtype=np.float64)
        r[order] = np.arange(1, len(a) + 1)
        for v in np.unique(a):
            idx = np.where(a == v)[0]
            if len(idx) > 1:
                r[idx] = r[idx].mean()
        return r
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def auc(pos, neg):
    pos = np.asarray(pos)
    neg = np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv)
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):
        idx = np.where(allv == v)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_pairs():
    places = json.load(open(PLACE))["places"]
    pairs = {}
    for key, info in places.items():
        visits = []
        for v in info["visits"]:
            path = os.path.join(LAT, f"{v['log']}_{v['token']}_s1.npz")
            if not os.path.exists(path):
                continue
            d = np.load(path)
            visits.append(
                {
                    "vec": np.asarray(d["latents"], dtype=np.float32),
                    "token": np.asarray(d["scene_token"], dtype=np.float32),
                    "log": v["log"],
                }
            )
        if len(visits) == 2:
            pairs[key] = visits
    return pairs


def compat_probe(pairs):
    all_tokens = np.stack([v["token"].mean(0) for pair in pairs.values() for v in pair])
    global_mean = all_tokens.mean(0)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    rows = []
    for key, (a, b) in pairs.items():
        ta, tb = a["token"].mean(0), b["token"].mean(0)
        rows.append(
            {
                "err": rel_l2(a["vec"].ravel(), b["vec"].ravel()),
                "raw": cos(ta, tb),
                "centered": cos(ta - global_mean, tb - global_mean),
            }
        )
    err = np.asarray([r["err"] for r in rows])
    med = np.median(err)
    good = err <= med
    out = {"n_places": len(err), "auc_by_score": {}, "spearman_by_score": {}}
    for name in ("raw", "centered"):
        comp = np.asarray([r[name] for r in rows])
        out["auc_by_score"][name] = round(auc(comp[good], comp[~good]), 4)
        out["spearman_by_score"][name] = round(spearman(comp, err), 4)
    out["spearman_note"] = "negative means higher compatibility -> lower error"
    return out


def adapter_probe(pairs, n_components=48, alphas=(0.1, 1.0, 10.0, 100.0), folds=5):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge

    Xp, Xc, Y, groups = [], [], [], []
    for key, (a, b) in pairs.items():
        for src, dst in ((a, b), (b, a)):
            Xp.append(src["vec"].ravel())
            Xc.append(dst["token"].mean(0))
            Y.append(dst["vec"].ravel())
            groups.append(key)
    Xp = np.asarray(Xp, dtype=np.float32)
    Xc = np.asarray(Xc, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    groups = np.asarray(groups)

    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    fold_idx = np.array([fold_of[g] for g in groups])

    results = {}
    base_err = []
    for alpha in alphas:
        errs = []
        for f in range(folds):
            tr = fold_idx != f
            te = fold_idx == f
            pca_p = PCA(n_components=n_components, svd_solver="randomized", random_state=0).fit(Xp[tr])
            pca_y = PCA(n_components=n_components, svd_solver="randomized", random_state=0).fit(Y[tr])
            feat_tr = np.concatenate([pca_p.transform(Xp[tr]), Xc[tr]], axis=1)
            feat_te = np.concatenate([pca_p.transform(Xp[te]), Xc[te]], axis=1)
            ridge = Ridge(alpha=alpha).fit(feat_tr, pca_y.transform(Y[tr]))
            pred = pca_y.inverse_transform(ridge.predict(feat_te))
            for p, t in zip(pred, Y[te]):
                errs.append(rel_l2(p, t))
            if alpha == alphas[0]:
                for p, t in zip(Xp[te], Y[te]):
                    base_err.append(rel_l2(p, t))
        results[str(alpha)] = round(float(np.mean(errs)), 4)
    raw = round(float(np.mean(base_err)), 4)
    return {
        "n_samples": int(len(Y)),
        "n_groups": int(len(uniq)),
        "components": n_components,
        "raw_prototype_rel_l2": raw,
        "adapter_rel_l2_by_alpha": results,
        "best_improvement_pct": round(float((1 - min(results.values()) / raw) * 100), 1),
    }


def main():
    pairs = load_pairs()
    out = {"compat": compat_probe(pairs)}
    print(json.dumps(out["compat"], indent=1), flush=True)

    out["adapter"] = adapter_probe(pairs)
    print(json.dumps(out["adapter"], indent=1), flush=True)

    # conformal smoke on the earlier mini fast/slow run if present
    fs = result_path("fast_slow_eval.json")
    if os.path.exists(fs):
        from dcrm.rfwm.familiarity.conformal import empirical_coverage, split_conformal_threshold

        d = json.load(open(fs))
        fast = [r["proto_fast"]["rel_l2"] for r in d["per_pair"]]
        slow = [r["rand_slow"]["rel_l2"] for r in d["per_pair"]]
        thr = split_conformal_threshold(fast, slow, delta=0.1, epsilon=0.05)
        deltas = [f - s - 0.05 for f, s in zip(fast, slow)]
        out["conformal_smoke"] = {
            "n_pairs": len(fast),
            "threshold": round(float(thr), 4),
            "coverage": round(float(empirical_coverage(deltas, thr)), 4),
        }
        print(json.dumps(out["conformal_smoke"], indent=1), flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
