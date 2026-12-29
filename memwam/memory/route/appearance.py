"""Cheap image appearance descriptors for memory prototype selection."""

from __future__ import annotations

import numpy as np


def image_descriptor(path: str, size: int = 8) -> np.ndarray:
    """Compact RGB thumbnail descriptor computed without running the VAE."""
    import cv2

    image = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_8)
    if image is None:
        raise FileNotFoundError(f"cannot decode frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (int(size), int(size)), interpolation=cv2.INTER_AREA)
    array = image.astype(np.float32) / 255.0
    # Remove per-channel mean so the descriptor captures spatial layout and
    # relative colour contrast rather than global exposure/white balance.
    array = array - array.mean(axis=(0, 1), keepdims=True)
    vector = array.reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm > 1e-8:
        vector = vector / norm
    return vector
