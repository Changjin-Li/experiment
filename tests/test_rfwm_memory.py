import numpy as np

from dcrm.rfwm.memory.place_memory import PlaceMemory
from dcrm.rfwm.memory.retime import retime_trajectory
from dcrm.rfwm.memory.store import MemoryStore
from dcrm.rfwm.route.place import PlaceId


def _latent(x, y=0.0):
    return np.array([x, y, 0.0, 0.0], dtype=np.float32)


def test_retime_trajectory_rescales_arclength():
    traj = np.stack([np.arange(1, 9) * 2.0, np.zeros(8)], axis=1)
    assert np.allclose(retime_trajectory(traj, 1.0), traj)
    faster = retime_trajectory(traj, 2.0)
    assert np.isclose(np.linalg.norm(faster[-1]), np.linalg.norm(traj[-1]) / 2.0)
    assert np.allclose(faster[:, 1], 0.0)


def test_retime_trajectory_keeps_pacing():
    # 4 m, 2 m, 2 m per step; a ratio of 2 means the current visit is slower.
    traj = np.stack([[4.0, 0.0], [6.0, 0.0], [8.0, 0.0]])
    out = retime_trajectory(traj, 2.0)
    steps = np.linalg.norm(np.diff(np.vstack([np.zeros((1, 2)), out]), axis=0), axis=1)
    assert np.allclose(steps, [2.0, 1.0, 1.0])



def test_place_memory_adds_modes_and_exposures():
    mem = PlaceMemory(place=PlaceId("p"), max_modes=5)
    mem.add(_latent(1.0), outcome=np.ones(6), context={"hour": 1})
    mem.add(_latent(1.0), outcome=np.ones(6), context={"hour": 1})
    mem.add(_latent(0.0, 1.0), outcome=np.zeros(6), context={"hour": 2})
    assert mem.exposures == 3
    assert len(mem.prototypes) == 2
    assert mem.effective_exposure() == 2


def test_place_memory_select_prefers_match():
    mem = PlaceMemory(place=PlaceId("p"))
    mem.add(_latent(1.0), outcome=np.ones(6), context={"hour": 1})
    mem.add(_latent(0.0, 1.0), outcome=np.zeros(6), context={"hour": 2})
    selected = mem.select(_latent(1.0), context={"hour": 1}, top_k=1)
    assert selected
    assert selected[0][1] > 0.9


def test_place_memory_select_matches_clip_start():
    mem = PlaceMemory(place=PlaceId("p"))
    near = np.zeros((2, 3, 2, 2), dtype=np.float32)
    near[:, 0] = 1.0
    far = np.zeros((2, 3, 2, 2), dtype=np.float32)
    far[:, 0] = -1.0
    mem.add(near)
    mem.add(far)
    selected = mem.select(np.ones((2, 2, 2), dtype=np.float32), top_k=1)
    assert selected[0][0] is mem.prototypes[0]


def test_outcome_summary():
    mem = PlaceMemory(place=PlaceId("p"))
    mem.add(_latent(1.0), outcome=np.ones(6))
    mean, var = mem.outcome_summary()
    assert np.allclose(mean, 1.0)
    assert np.allclose(var, 0.0, atol=1e-5)


def test_store_stats():
    store = MemoryStore()
    place = PlaceId("p")
    store.observe(place, _latent(1.0), context={"hour": 1})
    store.observe(place, _latent(1.0), context={"hour": 1})
    store.observe(place, _latent(1.0), context={"hour": 1})
    stats = store.stats()
    assert stats["n_places"] == 1
    assert stats["exposures_total"] == 3
    assert stats["places_ge3"] == 1
