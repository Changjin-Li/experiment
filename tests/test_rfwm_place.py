import numpy as np

from dcrm.rfwm.route.place import CanonicalFrame, PlaceId
from dcrm.rfwm.route.segmenter import segment_visits


def test_canonical_frame_roundtrip():
    frame = CanonicalFrame(origin_xy=np.array([10.0, 20.0]), heading=0.5)
    xy = np.array([[12.0, 25.0], [-3.0, 4.0]])
    local = frame.to_local(xy)
    back = frame.to_global(local)
    assert np.allclose(back, xy)


def test_transform_poses_wraps_heading():
    frame = CanonicalFrame(origin_xy=np.array([0.0, 0.0]), heading=3.0)
    poses = np.array([[1.0, 0.0, 3.1], [1.0, 0.0, 2.8]])
    local = frame.transform_poses(poses)
    assert np.all(np.abs(local[:, 2]) <= np.pi + 1e-6)
    assert np.isclose(local[0, 2], 0.1)
    assert np.isclose(local[1, 2], -0.2)


def test_segment_visits_groups_and_indexes():
    keys = ["a", "a", "a", "b", "b", None, "c", "c"]
    frames = [
        {"token": f"t{i}", "log": "L", "pose": (i, 0.0, 0.0), "time": float(i), "context": {"hour_bucket": 1}}
        for i in range(len(keys))
    ]
    visits = segment_visits(keys, frames, min_frames=2)
    assert [v.place.key for v in visits] == ["a", "b", "c"]
    assert visits[0].exposure_index == 0
    assert visits[0].duration == 2.0
    assert visits[0].frame.origin_xy[0] == 0.0


def test_segment_visits_min_frames():
    keys = ["a", "a", "b"]
    frames = [{"token": f"t{i}", "log": "L", "pose": (i, 0.0, 0.0), "time": float(i)} for i in range(3)]
    assert segment_visits(keys, frames, min_frames=3) == []
    assert len(segment_visits(keys, frames, min_frames=2)) == 1


def test_place_id_key():
    p = PlaceId(key="g:1:2:3")
    assert p.key == "g:1:2:3"
    assert p.level == "micro"
