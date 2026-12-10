"""Place memory: multimodal future prototypes + outcome / hazard / maneuver stats."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..route.place import PlaceId


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return x / (np.linalg.norm(x) + 1e-8)


@dataclass
class Prototype:
    latent: np.ndarray
    count: int = 0
    outcome_mean: np.ndarray = field(default_factory=lambda: np.zeros(6))
    outcome_var: np.ndarray = field(default_factory=lambda: np.zeros(6))
    hazard_counts: Dict[str, float] = field(default_factory=dict)
    maneuver_mean: Optional[np.ndarray] = None
    context_counts: Dict[str, int] = field(default_factory=dict)
    log_counts: Dict[str, int] = field(default_factory=dict)

    def unit(self) -> np.ndarray:
        return _unit(self.latent)


@dataclass
class PlaceMemory:
    """Memory for one place, with up to ``max_modes`` future prototypes."""

    place: PlaceId
    prototypes: List[Prototype] = field(default_factory=list)
    exposures: int = 0
    kappa: float = 1.0
    max_modes: int = 5
    ema: float = 0.9
    new_mode_threshold: float = 0.35

    def add(
        self,
        latent: np.ndarray,
        outcome: Optional[np.ndarray] = None,
        hazards: Optional[Dict[str, float]] = None,
        maneuver: Optional[np.ndarray] = None,
        context: Optional[Dict[str, Any]] = None,
        log: str = "",
    ) -> None:
        latent = np.asarray(latent, dtype=np.float32)
        outcome = None if outcome is None else np.asarray(outcome, dtype=np.float32).reshape(6)
        hazards = dict(hazards or {})
        context = dict(context or {})
        v = _unit(latent)
        self.exposures += 1

        if not self.prototypes:
            p = Prototype(
                latent=latent.copy(),
                count=1,
                outcome_mean=np.zeros(6) if outcome is None else outcome.copy(),
                outcome_var=np.zeros(6),
                hazard_counts=hazards,
                maneuver_mean=None if maneuver is None else np.asarray(maneuver, dtype=np.float32),
                context_counts={self._ctx_key(context): 1} if context else {},
                log_counts={log: 1} if log else {},
            )
            self.prototypes.append(p)
            self.kappa = 1.0
            return

        sims = np.array([float(v @ p.unit()) for p in self.prototypes])
        best = int(np.argmax(sims))
        sim = float(sims[best])
        p = self.prototypes[best]

        if sim < 1.0 - self.new_mode_threshold and len(self.prototypes) < self.max_modes:
            p = Prototype(
                latent=latent.copy(),
                count=0,
                outcome_mean=np.zeros(6) if outcome is None else outcome.copy(),
                outcome_var=np.zeros(6),
                hazard_counts={},
                maneuver_mean=None if maneuver is None else np.asarray(maneuver, dtype=np.float32),
                context_counts={},
                log_counts={},
            )
            self.prototypes.append(p)
            sim = 1.0

        a = self.ema
        p.latent = (a * p.latent + (1.0 - a) * latent).astype(np.float32)
        p.count += 1
        if log:
            p.log_counts[log] = p.log_counts.get(log, 0) + 1
        if outcome is not None:
            p.outcome_mean = (a * p.outcome_mean + (1.0 - a) * outcome).astype(np.float32)
            p.outcome_var = (
                a * p.outcome_var + (1.0 - a) * (outcome - p.outcome_mean) ** 2
            ).astype(np.float32)
        for k, val in hazards.items():
            p.hazard_counts[k] = p.hazard_counts.get(k, 0.0) + float(val)
        if maneuver is not None:
            m = np.asarray(maneuver, dtype=np.float32)
            p.maneuver_mean = m.copy() if p.maneuver_mean is None else (
                a * p.maneuver_mean + (1.0 - a) * m
            ).astype(np.float32)
        if context:
            key = self._ctx_key(context)
            p.context_counts[key] = p.context_counts.get(key, 0) + 1
        self.kappa = float(a * self.kappa + (1.0 - a) * sim)

    def effective_exposure(self) -> int:
        """Exposure measured in distinct context buckets, not raw visits."""
        keys = set()
        for p in self.prototypes:
            keys.update(p.context_counts)
        return len(keys) if keys else self.exposures

    def outcome_summary(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.prototypes:
            return np.zeros(6), np.zeros(6)
        w = np.array([max(p.count, 1) for p in self.prototypes], dtype=np.float64)
        w = w / w.sum()
        mean = np.sum([wi * p.outcome_mean for wi, p in zip(w, self.prototypes)], axis=0)
        var = np.sum(
            [wi * (p.outcome_var + (p.outcome_mean - mean) ** 2) for wi, p in zip(w, self.prototypes)],
            axis=0,
        )
        return mean.astype(np.float32), var.astype(np.float32)

    def select(
        self,
        query_latent: np.ndarray,
        context: Optional[Dict[str, Any]] = None,
        top_k: int = 1,
        exclude_log: Optional[str] = None,
    ) -> List[Tuple[Prototype, float]]:
        if not self.prototypes:
            return []
        q = _unit(query_latent)
        q_ndim = np.asarray(query_latent).ndim
        key = self._ctx_key(context or {})
        scored = []
        for p in self.prototypes:
            if exclude_log and p.log_counts and set(p.log_counts) <= {exclude_log}:
                continue
            ref = p.latent
            if ref.size != q.size and ref.ndim == q_ndim + 1:
                ref = ref[:, 0]
            sim = float(q @ _unit(ref))
            ctx_bonus = 1.0 if (not context or p.context_counts.get(key, 0) > 0) else 0.9
            scored.append((p, sim * ctx_bonus))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    @staticmethod
    def _ctx_key(context: Dict[str, Any]) -> str:
        return "|".join(f"{k}={context[k]}" for k in sorted(context))

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "PlaceMemory":
        with open(path, "rb") as f:
            return pickle.load(f)
