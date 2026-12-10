"""Store of place memories with online consolidation."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ..route.place import PlaceId
from .place_memory import PlaceMemory


@dataclass
class MemoryStore:
    places: Dict[str, PlaceMemory] = field(default_factory=dict)
    max_modes: int = 5
    ema: float = 0.9

    def observe(
        self,
        place: PlaceId,
        latent: np.ndarray,
        outcome: Optional[np.ndarray] = None,
        hazards: Optional[Dict[str, float]] = None,
        maneuver: Optional[np.ndarray] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> PlaceMemory:
        mem = self.places.get(place.key)
        if mem is None:
            mem = PlaceMemory(place=place, max_modes=self.max_modes, ema=self.ema)
            self.places[place.key] = mem
        mem.add(latent, outcome=outcome, hazards=hazards, maneuver=maneuver, context=context)
        return mem

    def get(self, key: str) -> Optional[PlaceMemory]:
        return self.places.get(key)

    def stats(self) -> Dict[str, Any]:
        exposures = np.array([m.exposures for m in self.places.values()], dtype=np.int64)
        effective = np.array([m.effective_exposure() for m in self.places.values()], dtype=np.int64)
        return {
            "n_places": len(self.places),
            "exposures_total": int(exposures.sum()) if len(exposures) else 0,
            "places_ge3": int((exposures >= 3).sum()) if len(exposures) else 0,
            "places_eff_ge3": int((effective >= 3).sum()) if len(effective) else 0,
            "max_exposures": int(exposures.max()) if len(exposures) else 0,
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "MemoryStore":
        with open(path, "rb") as f:
            return pickle.load(f)
