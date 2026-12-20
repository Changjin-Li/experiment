"""Small MLP regressor that predicts route-memory prior ADE for filtering."""

from __future__ import annotations

import json
import os

import numpy as np

from memwam_test.memory_retrieval.features import FEATURE_NAMES


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


class PriorAdeRanker:
    """Two-hidden-layer MLP predicting log(prior ADE + 0.05) from features."""

    def __init__(
        self,
        feature_names: list[str],
        mean: np.ndarray,
        std: np.ndarray,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        target_offset: float = 0.05,
    ):
        self.feature_names = list(feature_names)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.weights = [np.asarray(item, dtype=np.float32) for item in weights]
        self.biases = [np.asarray(item, dtype=np.float32) for item in biases]
        self.target_offset = float(target_offset)

    def predict_log(self, features: np.ndarray) -> np.ndarray:
        x = (np.asarray(features, dtype=np.float32) - self.mean) / self.std
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = x @ weight.T + bias
            if index < len(self.weights) - 1:
                x = _gelu(x)
        return x.reshape(-1)

    def predict(self, features: np.ndarray) -> np.ndarray:
        log_value = self.predict_log(features)
        lower = float(np.log(self.target_offset))
        return np.exp(np.clip(log_value, lower, 6.0)) - self.target_offset

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "feature_names": np.asarray(self.feature_names),
            "mean": self.mean,
            "std": self.std,
            "target_offset": np.asarray([self.target_offset], dtype=np.float32),
        }
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            payload[f"weight_{index}"] = weight
            payload[f"bias_{index}"] = bias
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str) -> "PriorAdeRanker":
        data = np.load(path, allow_pickle=False)
        feature_names = [str(item) for item in data["feature_names"]]
        weights = []
        biases = []
        index = 0
        while f"weight_{index}" in data:
            weights.append(data[f"weight_{index}"])
            biases.append(data[f"bias_{index}"])
            index += 1
        return cls(
            feature_names=feature_names,
            mean=data["mean"],
            std=data["std"],
            weights=weights,
            biases=biases,
            target_offset=float(data["target_offset"][0]),
        )

    @classmethod
    def train(
        cls,
        features: np.ndarray,
        target_ade: np.ndarray,
        *,
        train_mask: np.ndarray,
        val_mask: np.ndarray,
        hidden: int = 64,
        epochs: int = 220,
        learning_rate: float = 3e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
        target_offset: float = 0.05,
    ) -> tuple["PriorAdeRanker", dict]:
        rng = np.random.default_rng(int(seed))
        x_raw = np.asarray(features, dtype=np.float32)
        mean = x_raw[train_mask].mean(axis=0)
        std = x_raw[train_mask].std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        x = (x_raw - mean) / std
        y = np.log(np.maximum(target_ade, 0.0) + target_offset).astype(np.float32)
        dim = x.shape[1]
        weights = [
            rng.normal(0.0, np.sqrt(2.0 / dim), size=(hidden, dim)).astype(
                np.float32
            ),
            rng.normal(0.0, np.sqrt(2.0 / hidden), size=(hidden, hidden)).astype(
                np.float32
            ),
            rng.normal(0.0, np.sqrt(1.0 / hidden), size=(1, hidden)).astype(
                np.float32
            ),
        ]
        biases = [
            np.zeros(hidden, dtype=np.float32),
            np.zeros(hidden, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        ]
        parameters = weights + biases
        moments = [np.zeros_like(item) for item in parameters]
        velocities = [np.zeros_like(item) for item in parameters]
        train_indices = np.flatnonzero(train_mask)
        val_indices = np.flatnonzero(val_mask)
        batch_size = min(128, max(len(train_indices), 1))
        best_val = float("inf")
        best_weights = [item.copy() for item in weights]
        best_biases = [item.copy() for item in biases]
        step = 0
        history = []
        for epoch in range(int(epochs)):
            rng.shuffle(train_indices)
            for offset in range(0, len(train_indices), batch_size):
                batch = train_indices[offset : offset + batch_size]
                xb = x[batch]
                yb = y[batch]
                h1 = _gelu(xb @ weights[0].T + biases[0])
                h2 = _gelu(h1 @ weights[1].T + biases[1])
                out = (h2 @ weights[2].T + biases[2]).reshape(-1)
                diff = (out - yb) / len(batch)
                grad_w3 = (diff[:, None] * h2).sum(axis=0, keepdims=True).astype(
                    np.float32
                )
                grad_b3 = np.asarray([diff.sum()], dtype=np.float32)
                d2 = _gelu_grad(h1 @ weights[1].T + biases[1]) * (
                    diff[:, None] @ weights[2]
                )
                grad_w2 = (d2.T @ h1).astype(np.float32)
                grad_b2 = d2.sum(axis=0).astype(np.float32)
                d1 = _gelu_grad(xb @ weights[0].T + biases[0]) * (
                    d2 @ weights[1]
                )
                grad_w1 = (d1.T @ xb).astype(np.float32)
                grad_b1 = d1.sum(axis=0).astype(np.float32)
                grads = [
                    grad_w1 + weight_decay * weights[0],
                    grad_w2 + weight_decay * weights[1],
                    grad_w3 + weight_decay * weights[2],
                    grad_b1,
                    grad_b2,
                    grad_b3,
                ]
                step += 1
                beta1, beta2 = 0.9, 0.999
                for index, (param, grad) in enumerate(zip(parameters, grads)):
                    moments[index] = beta1 * moments[index] + (1 - beta1) * grad
                    velocities[index] = (
                        beta2 * velocities[index] + (1 - beta2) * grad * grad
                    )
                    m_hat = moments[index] / (1 - beta1**step)
                    v_hat = velocities[index] / (1 - beta2**step)
                    param -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
            if val_indices.size:
                val_pred = cls(
                    FEATURE_NAMES, mean, std, weights, biases, target_offset
                ).predict_log(x_raw[val_indices])
                val_loss = float(np.mean((val_pred - y[val_indices]) ** 2))
                history.append(val_loss)
                if val_loss < best_val:
                    best_val = val_loss
                    best_weights = [item.copy() for item in weights]
                    best_biases = [item.copy() for item in biases]
        ranker = cls(
            FEATURE_NAMES,
            mean,
            std,
            best_weights,
            best_biases,
            target_offset,
        )
        info = {
            "train_samples": int(train_mask.sum()),
            "val_samples": int(val_mask.sum()),
            "best_val_mse": round(best_val, 6),
            "epochs": int(epochs),
        }
        return ranker, info


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    tanh_arg = np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)
    tanh_value = np.tanh(tanh_arg)
    sech_sq = 1.0 - tanh_value**2
    return 0.5 * (1.0 + tanh_value) + 0.5 * x * sech_sq * np.sqrt(
        2.0 / np.pi
    ) * (1.0 + 3 * 0.044715 * x**2)
