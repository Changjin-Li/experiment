"""Conditional-redundancy diagnostics and decision-value memory gating."""

from .diagnostics import (
    coverage_frontier,
    paired_summary,
    stratified_paired_summary,
)
from .scene_prior import ScenePriorPredictor
from .value_gate import ValueOfInformationGate

__all__ = [
    "ScenePriorPredictor",
    "ValueOfInformationGate",
    "coverage_frontier",
    "paired_summary",
    "stratified_paired_summary",
]
