"""Tests for the shared trajectory metrics."""

import numpy as np

from memwam.eval.metrics import ade, ade_fde, fde


def test_ade_and_fde_single_trajectory():
    target = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    prediction = np.array([[0.0, 0.0], [1.0, 1.0], [4.0, 0.0]])
    assert ade(prediction, target) == (0.0 + 1.0 + 2.0) / 3.0
    assert fde(prediction, target) == 2.0


def test_ade_fde_batch_shapes():
    target = np.zeros((2, 8, 2))
    prediction = np.ones((2, 8, 2))
    ade_values, fde_values = ade_fde(prediction, target)
    assert np.allclose(ade_values, np.sqrt(2.0))
    assert np.allclose(fde_values, np.sqrt(2.0))


def test_ade_fde_accepts_flattened_input():
    target = np.zeros((2, 16))
    prediction = np.ones((2, 16))
    ade_values, fde_values = ade_fde(prediction, target)
    assert np.allclose(ade_values, np.sqrt(2.0))
    assert np.allclose(fde_values, np.sqrt(2.0))
