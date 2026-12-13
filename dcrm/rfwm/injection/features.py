"""Static, place-level descriptor used to initialise the video rollout.

The descriptor never touches the target visit's future (or even its current
frame latent): it is built from the place index, the revisit metadata and the
memory clips only.  That is deliberate.  The base model already pins the current
observation as latent frame 0, so the initialisation only has to supply a prior
over the *future*, and a prior that is a function of the place -- not of the
frame -- is the analogue of a driver's route schema.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "log_exposure",
    "log_n_logs",
    "kappa",
    "retrieval_sim",
    "log_gap_days",
    "same_log",
    "command_match",
    "speed_diff",
    "speed",
    "memory_speed",
]

SPEED_SCALE = 10.0
_DAY_SECONDS = 86400.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two flattened vectors."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(a @ b / denom)


def place_consistency(signatures: list[np.ndarray]) -> float:
    """Mean pairwise cosine of a place's visit signatures (``kappa``).

    High values mean the revisits look alike, i.e. the consolidated place schema
    is stable and a prototype is worth injecting; low values mean the place is
    multimodal and the memory should be trusted less.
    """
    if len(signatures) < 2:
        return 1.0
    sims = []
    for i in range(len(signatures)):
        for j in range(i + 1, len(signatures)):
            sims.append(cosine(signatures[i], signatures[j]))
    return float(np.mean(sims))


def feature_vector(
    *,
    exposures: int,
    n_logs: int,
    kappa: float,
    retrieval_sim: float,
    gap_seconds: float,
    same_log: bool,
    command_match: bool,
    memory_speed: float,
    target_speed: float,
) -> np.ndarray:
    """Return the fixed-order static descriptor for one (place, memory, target) triple."""
    return np.array(
        [
            float(np.log1p(max(int(exposures), 1))),
            float(np.log1p(max(int(n_logs), 1))),
            float(kappa),
            float(retrieval_sim),
            float(np.log1p(abs(float(gap_seconds)) / _DAY_SECONDS)),
            1.0 if same_log else 0.0,
            1.0 if command_match else 0.0,
            abs(float(memory_speed) - float(target_speed)) / SPEED_SCALE,
            float(target_speed) / SPEED_SCALE,
            float(memory_speed) / SPEED_SCALE,
        ],
        dtype=np.float32,
    )


def normalize_features(
    features: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Standardise a descriptor with statistics fitted on the training split."""
    features = np.asarray(features, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)
    return ((features - mean) / std).astype(np.float32)
