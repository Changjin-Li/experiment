"""Layered memory construction: route, static 3D and episodic memory."""

from memwam.memory.config import MemoryConfig
from memwam.memory.episodic import (
    build_memory_bank as build_episodic_memory_bank,
    load_memory_bank,
    save_memory_bank,
)
from memwam.memory.route import (
    build_memory,
    candidate_keys,
    extract_visit,
    load_memory,
    retrieve_memory,
    save_memory,
    segment_key,
)

__all__ = [
    "MemoryConfig",
    "build_memory",
    "build_episodic_memory_bank",
    "candidate_keys",
    "extract_visit",
    "load_memory",
    "load_memory_bank",
    "retrieve_memory",
    "save_memory",
    "save_memory_bank",
    "segment_key",
]
