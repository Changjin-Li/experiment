"""Scenario descriptor: how compatible is the remembered clip with *this* frame.

The strength of the memory injection has to depend on the decision scene, not on
a fixed constant, so the descriptor is built from quantities that are available
before the rollout starts:

* the pooled latent of the memory clip's first frame against the pooled latent of
  the current observation (``cos_mem_cur``);
* the ego-pose residual between the two visits, expressed in the current frame
  (``dpos``, ``dyaw``);
* the speed ratio ``v_mem / v_cur`` (a 4 s memory clip covers a different
  distance when the speeds differ);
* the revisit gap, the place exposure and its internal consistency ``kappa``.

None of these look at the current visit's future, so the gate cannot leak the
answer it is scored on.  The earlier place-only descriptor (exposure, kappa,
gap, speeds) was measured to carry almost no information about the per-scene
error; ``speed_diff`` and ``retrieval_sim`` were the only features with signal,
which is what motivated moving the descriptor to the memory-current pair.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "cos_mem_cur",
    "dpos",
    "dyaw",
    "log_speed_ratio",
    "log_gap_days",
    "log_exposure",
    "kappa",
    "speed",
    "command_match",
]

# Action-side descriptor: the same alignment/gap terms minus the two features that
# need an encoded clip signature (``cos_mem_cur``, ``kappa``), so it is available
# for every scene from the clip and place indexes alone.
ACTION_FEATURE_NAMES = [
    "dpos",
    "dyaw",
    "log_speed_ratio",
    "log_gap_days",
    "log_exposure",
    "speed",
    "command_match",
]

SPEED_SCALE = 10.0
POS_SCALE = 10.0
_DAY_SECONDS = 86400.0
_SPEED_RATIO_MIN = 0.2
_SPEED_RATIO_MAX = 5.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two flattened vectors."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(a @ b / denom)


def place_consistency(signatures: list[np.ndarray]) -> float:
    """Mean pairwise cosine of a place's visit signatures (``kappa``)."""
    if len(signatures) < 2:
        return 1.0
    sims = []
    for i in range(len(signatures)):
        for j in range(i + 1, len(signatures)):
            sims.append(cosine(signatures[i], signatures[j]))
    return float(np.mean(sims))


def pose_residual(memory_pose: np.ndarray, target_pose: np.ndarray) -> tuple[float, float]:
    """Translation and heading of the memory visit in the current ego frame.

    Both poses are ``[x, y, yaw]`` in the shared map frame.  The residual is
    rotated into the target frame so ``dpos`` is a metric distance and ``dyaw`` a
    signed heading offset, both normalised to O(1).
    """
    m = np.asarray(memory_pose, dtype=np.float64)
    t = np.asarray(target_pose, dtype=np.float64)
    delta = m[:2] - t[:2]
    yaw = float(t[2])
    rotation = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    local = rotation @ delta
    dyaw = float(np.arctan2(np.sin(m[2] - yaw), np.cos(m[2] - yaw)))
    return float(np.linalg.norm(local) / POS_SCALE), float(dyaw / np.pi)


def speed_ratio(memory_speed: float, target_speed: float) -> float:
    """``log(v_mem / v_cur)``, clipped so a stopped ego cannot blow it up."""
    ratio = float(memory_speed) / max(float(target_speed), 1e-3)
    ratio = min(max(ratio, _SPEED_RATIO_MIN), _SPEED_RATIO_MAX)
    return float(np.log(ratio))


def feature_vector(
    *,
    cos_mem_cur: float,
    dpos: float,
    dyaw: float,
    log_ratio: float,
    gap_seconds: float,
    exposures: int,
    kappa: float,
    target_speed: float,
    command_match: bool,
) -> np.ndarray:
    """Return the fixed-order scenario descriptor for one (place, memory, target) triple."""
    return np.array(
        [
            float(cos_mem_cur),
            float(dpos),
            float(dyaw),
            float(log_ratio),
            float(np.log1p(abs(float(gap_seconds)) / _DAY_SECONDS)),
            float(np.log1p(max(int(exposures), 1))),
            float(kappa),
            float(target_speed) / SPEED_SCALE,
            1.0 if command_match else 0.0,
        ],
        dtype=np.float32,
    )


def action_feature_vector(
    *,
    dpos: float,
    dyaw: float,
    log_ratio: float,
    gap_seconds: float,
    exposures: int,
    target_speed: float,
    command_match: bool,
) -> np.ndarray:
    """Return the action-side descriptor for one (memory, target) pair."""
    return np.array(
        [
            float(dpos),
            float(dyaw),
            float(log_ratio),
            float(np.log1p(abs(float(gap_seconds)) / _DAY_SECONDS)),
            float(np.log1p(max(int(exposures), 1))),
            float(target_speed) / SPEED_SCALE,
            1.0 if command_match else 0.0,
        ],
        dtype=np.float32,
    )


def normalize_features(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardise a descriptor with statistics fitted on the training split."""
    features = np.asarray(features, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)
    return ((features - mean) / std).astype(np.float32)
