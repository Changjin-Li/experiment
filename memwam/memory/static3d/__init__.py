"""Static-scene SSM memory extraction, surfel fusion and reliable injection."""

from memwam.memory.static3d.fusion import appearance_weights_from_descriptors
from memwam.memory.static3d.geometry import (
    camera_intrinsics,
    camera_rotation,
    local_to_map,
    map_to_canonical,
    map_to_local,
)
from memwam.memory.static3d.static_memory import compose_static_memory
from memwam.memory.static3d.surfel import (
    build_segment_surfels,
    build_visit_surfels,
    fuse_surfels_for_prototype,
)
from memwam.memory.static3d.visibility import build_visibility_consensus

__all__ = [
    "appearance_weights_from_descriptors",
    "build_segment_surfels",
    "build_visit_surfels",
    "build_visibility_consensus",
    "camera_intrinsics",
    "camera_rotation",
    "compose_static_memory",
    "fuse_surfels_for_prototype",
    "local_to_map",
    "map_to_canonical",
    "map_to_local",
]
