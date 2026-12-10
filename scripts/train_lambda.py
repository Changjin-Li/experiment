"""Learn the memory/model fusion coefficient lambda.

Per token we scan lambda in {0, .25, .5, .75, 1} and score the blended
trajectory with PDM.  A small regressor maps memory/context features to the
oracle lambda; evaluation is place-grouped cross-validation.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
KEYS = [
    "exposure", "n_mem", "log_dt", "pose_dpos", "pose_dyaw",
    "speed", "accel", "mode_prob", "mode_spread",
    "mem_hard_brakes", "mem_min_accel", "mem_mean_speed",
]


def interp(grid, lam, field):
    xs = np.array(LAMBDAS)
    ys = np.array([grid[f"{x:g}"][field] for x in LAMBDAS])
    return float(np.interp(float(np.clip(lam, 0.0, 1.0)), xs, ys))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.dir, "*.json"))):
        if os.path.basename(path) == "summary.json":
            continue
        try:
            r = json.load(open(path))
        except Exception:
            continue
        if "lambda_grid" not in r:
            continue
        rows.append(r)
    print(f"tokens={len(rows)}", flush=True)
    if len(rows) < 5:
        return

    X = np.array([[r["features"][k] for k in KEYS] for r in rows], dtype=np.float32)
    groups = np.array([r["place"] for r in rows])
    oracle = np.array([float(r["oracle_lambda"]) for r in rows])
    oracle_pdm = np.array([max(v["pdm"] for v in r["lambda_grid"].values()) for r in rows])

    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    gkf = GroupKFold(n_splits=min(5, len(set(groups))))
    pred_lam = np.zeros(len(rows))
    for tr, te in gkf.split(X, oracle, groups=groups):
        model = make_pipeline(StandardScaler(), Ridge(alpha=args.alpha))
        model.fit(X[tr], oracle[tr])
        pred_lam[te] = np.clip(model.predict(X[te]), 0.0, 1.0)

    fixed = {}
    for lam in LAMBDAS:
        p = np.array([r["lambda_grid"][f"{lam:g}"]["pdm"] for r in rows])
        a = np.array([r["lambda_grid"][f"{lam:g}"]["ade"] for r in rows])
        fixed[f"{lam:g}"] = {"pdm": round(float(p.mean()), 4), "ade": round(float(a.mean()), 3)}

    learned_pdm = np.array([interp(r["lambda_grid"], l, "pdm") for r, l in zip(rows, pred_lam)])
    learned_ade = np.array([interp(r["lambda_grid"], l, "ade") for r, l in zip(rows, pred_lam)])

    out = {
        "n_tokens": len(rows),
        "fixed_lambda": fixed,
        "oracle": {"pdm": round(float(oracle_pdm.mean()), 4)},
        "learned": {
            "pdm": round(float(learned_pdm.mean()), 4),
            "ade": round(float(learned_ade.mean()), 3),
            "lambda_mae": round(float(np.abs(pred_lam - oracle).mean()), 4),
            "lambda_mean_pred": round(float(pred_lam.mean()), 4),
            "lambda_mean_oracle": round(float(oracle.mean()), 4),
            "corr": round(float(np.corrcoef(pred_lam, oracle)[0, 1]) if pred_lam.std() > 0 else 0.0, 3),
        },
        "feature_weights": dict(zip(KEYS, [round(float(v), 4) for v in
                                           (Ridge(alpha=args.alpha).fit(StandardScaler().fit_transform(X), oracle).coef_)])),
    }
    print(json.dumps(out, indent=1), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
