"""RF-WM: Route-Familiarity World Models.

The package is numpy-first so the place unit can be tested without torch; the
torch side lives in :mod:`dcrm.rfwm.injection` (schema gate) and
:mod:`dcrm.rollout` (frozen-model rollout).
"""

from .route.place import CanonicalFrame, PlaceId, PlaceVisit
from .route.segmenter import segment_visits
from .familiarity.conformal import (
    conformal_quantile,
    empirical_coverage,
    split_conformal_threshold,
)

__all__ = [
    "CanonicalFrame",
    "PlaceId",
    "PlaceVisit",
    "segment_visits",
    "conformal_quantile",
    "empirical_coverage",
    "split_conformal_threshold",
]
