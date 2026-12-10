"""Familiarity subpackage."""

from .features import FEATURE_NAMES, familiarity_features
from .gate import LogisticGate
from .conformal import (
    conformal_quantile,
    empirical_coverage,
    risk_control_threshold,
    split_conformal_threshold,
)

__all__ = [
    "FEATURE_NAMES",
    "familiarity_features",
    "LogisticGate",
    "conformal_quantile",
    "split_conformal_threshold",
    "risk_control_threshold",
    "empirical_coverage",
]
