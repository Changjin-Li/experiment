"""Decoded-frame metrics for video rollout evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def psnr(gen: np.ndarray, real: np.ndarray) -> float:
    """Peak signal-to-noise ratio between two uint8 frames."""
    a = np.asarray(gen, dtype=np.float32)
    b = np.asarray(real, dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(255.0**2 / mse))


def ssim(gen: np.ndarray, real: np.ndarray) -> float:
    """Structural similarity (channel-wise mean, data range 255)."""
    from skimage.metrics import structural_similarity

    a = np.asarray(gen)
    b = np.asarray(real)
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


class LpipsMetric:
    """Reference LPIPS (AlexNet v0.1) over uint8 RGB frames."""

    def __init__(self, net: str = "alex", device: str = "cuda") -> None:
        import torch

        self.device = torch.device(device)
        self.torch = torch
        import lpips

        self.model = lpips.LPIPS(net=net).to(self.device).eval()

    def per_frame(
        self, gen: Sequence[np.ndarray], real: Sequence[np.ndarray]
    ) -> list[float]:
        if len(gen) != len(real):
            raise ValueError("gen and real must contain the same number of frames")
        torch = self.torch
        gen_tensor = (
            torch.stack(
                [
                    torch.from_numpy(np.asarray(frame, dtype=np.float32))
                    .permute(2, 0, 1)
                    .to(self.device)
                    for frame in gen
                ]
            )
            / 127.5
            - 1.0
        )
        real_tensor = (
            torch.stack(
                [
                    torch.from_numpy(np.asarray(frame, dtype=np.float32))
                    .permute(2, 0, 1)
                    .to(self.device)
                    for frame in real
                ]
            )
            / 127.5
            - 1.0
        )
        with torch.no_grad():
            scores = self.model(gen_tensor, real_tensor)
        return [float(value) for value in scores.reshape(-1).cpu()]
