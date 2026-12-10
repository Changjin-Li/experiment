"""RF-WM: Route-Familiarity World Models.

The package is numpy-first so the core logic can be tested without torch. The
SimWAM integration lives in the top-level ``dcrm`` modules and in ``outputs/``.
"""

from .route.place import CanonicalFrame, PlaceId, PlaceVisit
from .route.segmenter import segment_visits
from .memory.place_memory import PlaceMemory, Prototype
from .memory.store import MemoryStore
from .familiarity.features import FEATURE_NAMES, familiarity_features
from .familiarity.gate import LogisticGate
from .familiarity.conformal import conformal_quantile, split_conformal_threshold
from .rollout.prototype_init import add_noise, warm_start
from .rollout.fast_path import fast_rollout
from .decision.hazard_prior import HazardEvent, HazardPrior
from .decision.risk_ranking import cvar, rank_candidates, risk_adjusted_scores

__all__ = [
    "CanonicalFrame",
    "PlaceId",
    "PlaceVisit",
    "segment_visits",
    "Prototype",
    "PlaceMemory",
    "MemoryStore",
    "FEATURE_NAMES",
    "familiarity_features",
    "LogisticGate",
    "conformal_quantile",
    "split_conformal_threshold",
    "add_noise",
    "warm_start",
    "fast_rollout",
    "HazardEvent",
    "HazardPrior",
    "cvar",
    "risk_adjusted_scores",
    "rank_candidates",
]
