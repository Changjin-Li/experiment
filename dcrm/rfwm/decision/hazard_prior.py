"""Hazard timing prior for anticipatory decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

import numpy as np


@dataclass
class HazardEvent:
    kind: str
    time_offset: float
    severity: float = 1.0


@dataclass
class HazardPrior:
    events: List[HazardEvent] = field(default_factory=list)
    bandwidth: float = 0.5

    def add(self, event: HazardEvent) -> None:
        self.events.append(event)

    def extend(self, events: Iterable[HazardEvent]) -> None:
        self.events.extend(events)

    def risk_at(self, t: float) -> float:
        if not self.events:
            return 0.0
        e = np.array([ev.time_offset for ev in self.events])
        s = np.array([ev.severity for ev in self.events])
        w = np.exp(-0.5 * ((float(t) - e) / self.bandwidth) ** 2)
        return float((s * w).sum())

    def curve(self, times: np.ndarray) -> np.ndarray:
        return np.array([self.risk_at(float(t)) for t in np.asarray(times)], dtype=np.float32)

    @classmethod
    def from_counts(cls, counts: Dict[str, float], time_offset: float = 0.0, bandwidth: float = 0.5) -> "HazardPrior":
        prior = cls(bandwidth=bandwidth)
        for kind, sev in counts.items():
            prior.add(HazardEvent(kind=kind, time_offset=time_offset, severity=float(sev)))
        return prior
