"""Small numpy gates for the familiar fast path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class LogisticGate:
    l2: float = 1e-3
    lr: float = 0.1
    epochs: int = 500
    w: Optional[np.ndarray] = None
    b: float = 0.0
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.mean is None:
            self.mean = X.mean(axis=0)
            # Constant features must not be divided by ~0, which overflows the
            # sigmoid and turns every probability into NaN.
            self.std = np.maximum(X.std(axis=0), 1e-6)
        return (X - self.mean) / self.std

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticGate":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        Xs = self._standardize(X)
        n, d = Xs.shape
        self.w = np.zeros(d)
        self.b = 0.0
        if y.min() == y.max():
            return self
        for _ in range(self.epochs):
            p = 1.0 / (1.0 + np.exp(-(Xs @ self.w + self.b)))
            g = p - y
            self.w -= self.lr * (Xs.T @ g / n + self.l2 * self.w)
            self.b -= self.lr * float(g.mean())
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros(len(X))
        Xs = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        logits = Xs @ self.w + self.b
        logits = np.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

    def decide(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return self.predict_proba(X) >= threshold

    def save(self, path: str) -> None:
        np.savez(
            path,
            w=self.w,
            b=np.array([self.b]),
            mean=self.mean,
            std=self.std,
            l2=np.array([self.l2]),
        )

    @classmethod
    def load(cls, path: str) -> "LogisticGate":
        data = np.load(path)
        gate = cls(l2=float(data["l2"][0]) if "l2" in data else 1e-3)
        gate.w = data["w"]
        gate.b = float(data["b"][0])
        gate.mean = data["mean"]
        gate.std = data["std"]
        return gate


@dataclass
class AlphaGate:
    """Parametric memory injection strength ``alpha = sigmoid(w . f + b)``.

    ``alpha`` is the weight of the memory trajectory in the flow initialization:
    ``x_start = alpha * prior + (1 - alpha) * noise``. The parameters are learned
    by gradient descent through the sampler, so this class only holds the
    inference-side copy that is written out after training.
    """

    w: Optional[np.ndarray] = None
    b: float = 0.0
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None
    steps: int = 10

    def predict_alpha(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros(len(X))
        Xs = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        logits = np.nan_to_num(Xs @ self.w + self.b, nan=0.0, posinf=50.0, neginf=-50.0)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind=np.array(["alpha"]),
            w=self.w,
            b=np.array([self.b]),
            mean=self.mean,
            std=self.std,
            steps=np.array([self.steps]),
        )

    @classmethod
    def load(cls, path: str) -> "AlphaGate":
        data = np.load(path)
        if "kind" in data and str(data["kind"][0]) != "alpha":
            raise ValueError(f"{path} holds a {str(data['kind'][0])!r} gate, not an alpha gate")
        gate = cls()
        gate.w = data["w"]
        gate.b = float(data["b"][0])
        gate.mean = data["mean"]
        gate.std = data["std"]
        if "steps" in data:
            gate.steps = int(data["steps"][0])
        return gate


@dataclass
class BiasGate:
    """Additive attention bias for the video-side memory K/V.

    ``b = w . f + b0`` scales the logits of the memory columns appended to the
    action attention: ``b -> -inf`` hides the visual memory, ``b > 0`` raises its
    weight. Trained jointly with :class:`AlphaGate` by REINFORCE.
    """

    w: Optional[np.ndarray] = None
    b: float = 0.0
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None

    def predict_bias(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros(len(X))
        Xs = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        bias = Xs @ self.w + self.b
        return np.nan_to_num(bias, nan=0.0, posinf=50.0, neginf=-50.0)

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind=np.array(["video_bias"]),
            w=self.w,
            b=np.array([self.b]),
            mean=self.mean,
            std=self.std,
        )

    @classmethod
    def load(cls, path: str) -> "BiasGate":
        data = np.load(path)
        if "kind" in data and str(data["kind"][0]) != "video_bias":
            raise ValueError(f"{path} holds a {str(data['kind'][0])!r} gate, not a video bias gate")
        gate = cls()
        gate.w = data["w"]
        gate.b = float(data["b"][0])
        gate.mean = data["mean"]
        gate.std = data["std"]
        return gate
