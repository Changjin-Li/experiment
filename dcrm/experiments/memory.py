"""Reusable place-memory sample builders for NAVSIM experiments.

load_visits turns a clip index into per-place visits with future trajectories and
build_samples turns those visits into gated residual candidates shared by the
training and evaluation scripts.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from dcrm.rfwm.route.matcher import grid_place_id
from dcrm.rfwm.route.segmenter import segment_visits

H = 8

DEFAULT_MIN_GAP_S = 60.0
DEFAULT_MAX_GAP_S = 30.0 * 86400.0
DEFAULT_MAX_DPOS = 2.0
DEFAULT_MAX_DYAW = np.deg2rad(10.0)
DEFAULT_SPEED_RATIO = (0.5, 2.0)
DEFAULT_ALPHAS = (0.25, 0.5, 1.0)


def rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def to_local(pts: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (pts - p[:2]) @ rot(p[2])


def to_global(pts: np.ndarray, p: np.ndarray) -> np.ndarray:
    return pts @ rot(p[2]).T + p[:2]


def ang_diff(a: float, b: float) -> float:
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def token_positions(source):
    positions = {}
    for frames in source.frames_by_scene().values():
        for index in range(1, len(frames) - H):
            positions.setdefault(frames[index].token, (frames, index))
    return positions


def load_visits(source, index_path, cell_size, heading_bins, min_frames, outcomes=None):
    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    positions = token_positions(source)
    places = defaultdict(list)
    for stream, frames in sorted(index.items()):
        keys, items, token_info = [], [], {}
        for entry in frames:
            token = str(entry["token"])
            location = positions.get(token)
            if location is None:
                continue
            sequence, i = location
            p = sequence[i].pose
            keys.append(grid_place_id(p[0], p[1], p[2], cell_size, heading_bins))
            items.append(
                {
                    "log": stream,
                    "token": token,
                    "pose": (p[0], p[1], p[2]),
                    "time": float(sequence[i].timestamp_us) / 1e6,
                }
            )
            token_info[token] = (sequence, i)
        for v in segment_visits(keys, items, min_frames=min_frames, level="micro"):
            location = token_info.get(str(v.token))
            if location is None:
                continue
            sequence, i = location
            if i < 1 or i + H >= len(sequence):
                continue
            p_prev, p0 = sequence[i - 1].pose, sequence[i].pose
            ts = float(sequence[i].timestamp_us) / 1e6
            ts_prev = float(sequence[i - 1].timestamp_us) / 1e6
            dt = ts - ts_prev if ts > ts_prev > 0 else 0.5
            delta = (p0[:2] - p_prev[:2])[None, :] @ rot(p0[2]) / dt
            v_local = delta[0]
            cv = np.stack([v_local * (k * dt) for k in range(1, H + 1)])
            future = np.stack(
                [to_local(sequence[i + k].pose[:2][None, :], p0)[0] for k in range(1, H + 1)]
            )
            acceleration = sequence[i].ego
            accel = float(np.linalg.norm(acceleration[2:4])) if acceleration.size >= 4 else 0.0
            outcome = (outcomes or {}).get(f"{stream}_{v.token}", {})
            places[v.place.key].append(
                {
                    "log": stream,
                    "token": str(v.token),
                    "pose": p0,
                    "future": future,
                    "cv": cv,
                    "speed": float(np.linalg.norm(v_local)),
                    "accel": accel,
                    "time": ts,
                    "dt": dt,
                    "command": tuple(int(value) for value in sequence[i].command),
                    "hard_brakes": float(outcome.get("hard_brakes", 0.0)),
                    "min_accel": float(outcome.get("min_accel", 0.0)),
                    "mean_speed": float(outcome.get("mean_speed", 0.0)),
                    "path_len": float(outcome.get("path_len", 0.0)),
                }
            )
    return places


def candidate_gate(
    dpos,
    dyaw,
    dt,
    speed_ratio,
    command_match,
    min_gap_s=DEFAULT_MIN_GAP_S,
    max_gap_s=DEFAULT_MAX_GAP_S,
    max_dpos=DEFAULT_MAX_DPOS,
    max_dyaw=DEFAULT_MAX_DYAW,
    speed_ratio_range=DEFAULT_SPEED_RATIO,
):
    """Return True when a remembered visit is comparable with the target frame."""
    if dt < min_gap_s or dt > max_gap_s:
        return False
    if np.linalg.norm(dpos) > max_dpos:
        return False
    if dyaw > max_dyaw:
        return False
    if not command_match:
        return False
    return speed_ratio_range[0] <= speed_ratio <= speed_ratio_range[1]


def weighted_median(values, weights):
    """Weighted median over the first axis of an (N, D) array."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    order = np.argsort(values, axis=0)
    ordered = np.take_along_axis(values, order, axis=0)
    expanded = np.repeat(weights[:, None], values.shape[1], axis=1)
    ordered_weights = np.take_along_axis(expanded, order, axis=0)
    cumulative = np.cumsum(ordered_weights, axis=0)
    cutoff = 0.5 * cumulative[-1]
    index = np.clip((cumulative < cutoff).sum(axis=0), 0, values.shape[0] - 1)
    return ordered[index, np.arange(values.shape[1])]


def build_samples(
    places,
    max_mem=10,
    min_gap_s=DEFAULT_MIN_GAP_S,
    max_gap_s=DEFAULT_MAX_GAP_S,
    max_dpos=DEFAULT_MAX_DPOS,
    max_dyaw=DEFAULT_MAX_DYAW,
    speed_ratio_range=DEFAULT_SPEED_RATIO,
    exclude_same_log=False,
    alphas=DEFAULT_ALPHAS,
):
    """Build one sample per visit using only temporally earlier memories.

    Candidates are gated by pose, time, command and speed compatibility, then
    stored as residuals w.r.t. the constant velocity prediction so that a single
    misplaced memory cannot move the whole trajectory.
    """
    samples = []
    for key, visits in places.items():
        visits = sorted(visits, key=lambda visit: visit["time"])
        for target_index, target in enumerate(visits):
            past = [
                visit
                for visit in visits
                if visit["time"] < target["time"] - min_gap_s
            ]
            if exclude_same_log:
                past = [visit for visit in past if visit["log"] != target["log"]]

            cands = []
            for memory in past:
                traj = to_local(to_global(memory["future"], memory["pose"]), target["pose"])
                dpos = to_local(memory["pose"][:2][None, :], target["pose"])[0]
                dyaw = ang_diff(memory["pose"][2], target["pose"][2])
                dt = target["time"] - memory["time"]
                speed_ratio = memory["speed"] / max(target["speed"], 0.1)
                command_match = tuple(memory["command"]) == tuple(target["command"])
                if not candidate_gate(
                    dpos,
                    dyaw,
                    dt,
                    speed_ratio,
                    command_match,
                    min_gap_s=min_gap_s,
                    max_gap_s=max_gap_s,
                    max_dpos=max_dpos,
                    max_dyaw=max_dyaw,
                    speed_ratio_range=speed_ratio_range,
                ):
                    continue
                residual = traj - target["cv"]
                weight = float(
                    np.exp(
                        -np.linalg.norm(dpos) / 1.5
                        - dyaw / 0.15
                        - np.log10(dt / 3600.0 + 1.0) / 2.0
                    )
                )
                cands.append(
                    {
                        "traj": traj,
                        "res": residual,
                        "raw": memory["future"],
                        "dpos": dpos,
                        "dyaw": dyaw,
                        "dt": dt,
                        "speed": memory["speed"],
                        "accel": memory["accel"],
                        "w": weight,
                        "ade": float(np.linalg.norm(traj - target["future"], axis=1).mean()),
                    }
                )
            cands.sort(key=lambda cand: cand["dt"])
            cands = cands[:max_mem]

            mem_hard = float(np.mean([m.get("hard_brakes", 0.0) for m in past])) if past else 0.0
            mem_min_accel = float(np.min([m.get("min_accel", 0.0) for m in past])) if past else 0.0
            mem_speed = float(np.mean([m.get("mean_speed", 0.0) for m in past])) if past else 0.0

            zeros = np.zeros((H, 2))
            mean_res = zeros.copy()
            std_res = zeros.copy()
            median_res = zeros.copy()
            mean_traj = zeros.copy()
            std_traj = zeros.copy()
            mean_raw = zeros.copy()
            std_raw = zeros.copy()
            mode_res = zeros.copy()
            mode_prob, mode_spread = 0.0, 0.0
            mean_dpos = np.zeros(2)
            mean_dyaw = 0.0
            median_dt = 0.0

            if cands:
                weights = np.asarray([cand["w"] for cand in cands], dtype=np.float64)
                res_stack = np.stack([cand["res"] for cand in cands])
                traj_stack = np.stack([cand["traj"] for cand in cands])
                raw_stack = np.stack([cand["raw"] for cand in cands])
                mean_res = np.average(res_stack, axis=0, weights=weights)
                std_res = np.std(res_stack, axis=0)
                median_res = weighted_median(
                    res_stack.reshape(len(cands), -1), weights
                ).reshape(H, 2)
                mean_traj = np.average(traj_stack, axis=0, weights=weights)
                std_traj = np.std(traj_stack, axis=0)
                mean_raw = np.average(raw_stack, axis=0, weights=weights)
                std_raw = np.std(raw_stack, axis=0)
                mean_dpos = np.mean([cand["dpos"] for cand in cands], axis=0)
                mean_dyaw = float(np.mean([cand["dyaw"] for cand in cands]))
                median_dt = float(np.median([cand["dt"] for cand in cands]))
                if len(cands) >= 2:
                    try:
                        from sklearn.cluster import KMeans

                        flat = res_stack.reshape(len(cands), -1)
                        k = min(3, len(cands))
                        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(flat)
                        centers = km.cluster_centers_.reshape(k, H, 2)
                        first = np.linalg.norm(centers[:, 0], axis=1)
                        best = int(np.argmin(first))
                        mode_res = centers[best]
                        mode_prob = float(np.mean(km.labels_ == best))
                        mode_spread = float(
                            np.mean(np.linalg.norm(flat - centers.reshape(k, -1)[km.labels_], axis=1))
                        )
                    except Exception:
                        pass

            pool = []

            def add_pool(kind, traj, residual, alpha, dpos, dyaw, dt, speed, accel):
                pool.append(
                    {
                        "kind": kind,
                        "traj": traj,
                        "res": residual,
                        "alpha": float(alpha),
                        "dpos": np.asarray(dpos, dtype=np.float64),
                        "dyaw": float(dyaw),
                        "dt": float(dt),
                        "speed": float(speed),
                        "accel": float(accel),
                        "ade": float(np.linalg.norm(traj - target["future"], axis=1).mean()),
                    }
                )

            add_pool(
                "cv",
                target["cv"],
                zeros,
                0.0,
                np.zeros(2),
                0.0,
                0.0,
                target["speed"],
                target["accel"],
            )
            if cands:
                for alpha in alphas:
                    add_pool(
                        "res_mean",
                        target["cv"] + alpha * mean_res,
                        alpha * mean_res,
                        alpha,
                        mean_dpos,
                        mean_dyaw,
                        median_dt,
                        target["speed"],
                        target["accel"],
                    )
                add_pool(
                    "res_median",
                    target["cv"] + median_res,
                    median_res,
                    1.0,
                    mean_dpos,
                    mean_dyaw,
                    median_dt,
                    target["speed"],
                    target["accel"],
                )
                for cand in cands:
                    add_pool(
                        "cand",
                        cand["traj"],
                        cand["res"],
                        1.0,
                        cand["dpos"],
                        cand["dyaw"],
                        cand["dt"],
                        cand["speed"],
                        cand["accel"],
                    )

            samples.append(
                {
                    "place": key,
                    "log": target["log"],
                    "token": target["token"],
                    "time": target["time"],
                    "exposure": int(target_index + 1),
                    "target": target["future"].ravel(),
                    "cv": target["cv"].ravel(),
                    "mean_res": mean_res.ravel(),
                    "std_res": std_res.ravel(),
                    "median_res": median_res.ravel(),
                    "mean_t": mean_traj.ravel(),
                    "std_t": std_traj.ravel(),
                    "mean_r": mean_raw.ravel(),
                    "std_r": std_raw.ravel(),
                    "mode": mode_res.ravel(),
                    "mode_prob": mode_prob,
                    "mode_spread": mode_spread,
                    "speed": target["speed"],
                    "accel": target["accel"],
                    "command": np.asarray(target["command"], dtype=np.float32),
                    "n_mem": float(len(cands)),
                    "has_memory": bool(cands),
                    "log_dt": float(np.log10(median_dt / 3600.0 + 1.0)),
                    "pose_dpos": float(np.mean([np.linalg.norm(cand["dpos"]) for cand in cands]))
                    if cands
                    else 0.0,
                    "pose_dyaw": mean_dyaw,
                    "mem_hard_brakes": mem_hard,
                    "mem_min_accel": mem_min_accel,
                    "mem_mean_speed": mem_speed,
                    "cands": cands,
                    "pool": pool,
                    "oracle_cand_ade": float(min(cand["ade"] for cand in cands))
                    if cands
                    else float(np.linalg.norm(target["cv"] - target["future"], axis=1).mean()),
                    "oracle_pool_ade": float(min(item["ade"] for item in pool)),
                }
            )
    return samples


def aggregate_features(samples, variant):
    rows = []
    for s in samples:
        state = np.array(
            [
                s["speed"],
                s["accel"],
                s["n_mem"],
                s["log_dt"],
                s["pose_dpos"],
                s["pose_dyaw"],
                s["exposure"],
            ]
        )
        base = [s["cv"], state, s["command"]]
        if variant == "state_ridge":
            rows.append(np.concatenate(base))
        elif variant == "mem_trans_ridge":
            rows.append(np.concatenate(base + [s["mean_t"], s["std_t"]]))
        elif variant == "mem_res_ridge":
            rows.append(np.concatenate(base + [s["mean_res"], s["std_res"]]))
        elif variant in ("mem_modes_ridge", "mem_modes_mlp"):
            rows.append(
                np.concatenate(
                    base
                    + [
                        s["mean_res"],
                        s["std_res"],
                        s["mode"],
                        np.array([s["mode_prob"], s["mode_spread"]]),
                    ]
                )
            )
        else:
            raise ValueError(variant)
    return np.stack(rows).astype(np.float32)


def candidate_rows(samples):
    rows, labels, sample_idx, groups = [], [], [], []
    for i, s in enumerate(samples):
        for item in s["pool"]:
            rows.append(
                np.concatenate(
                    [
                        item["res"].ravel(),
                        item["dpos"],
                        np.array(
                            [
                                item["dyaw"],
                                np.log10(item["dt"] / 3600.0 + 1.0),
                                item["speed"],
                                item["accel"],
                                s["speed"],
                                s["accel"],
                                item["alpha"],
                                1.0 if item["kind"] == "cv" else 0.0,
                                s["exposure"],
                            ]
                        ),
                        s["command"],
                    ]
                )
            )
            labels.append(item["ade"])
            sample_idx.append(i)
            groups.append(s["place"])
    return np.stack(rows).astype(np.float32), np.asarray(labels), np.asarray(sample_idx), np.asarray(groups)


def by_exposure(ade, exposure):
    out = {}
    for b in ("1", "2", "3", "4", "5+"):
        m = exposure >= 5 if b == "5+" else exposure == int(b)
        if m.sum():
            out[b] = {"n": int(m.sum()), "ade": round(float(ade[m].mean()), 3)}
    return out



