"""Latent-space and pixel-space video metrics for rollout evaluations."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def rel_l2(gen: torch.Tensor, real: torch.Tensor) -> float:
    """Relative L2 error over all frames except the conditioning frame."""
    g = gen[:, :, 1:].float()
    r = real[:, :, 1:].float()
    return float(torch.linalg.vector_norm(g - r) / torch.linalg.vector_norm(r))


def cosine(gen: torch.Tensor, real: torch.Tensor) -> float:
    """Cosine similarity over all frames except the conditioning frame."""
    g = gen[:, :, 1:].float().flatten()
    r = real[:, :, 1:].float().flatten()
    return float(torch.dot(g, r) / (torch.linalg.vector_norm(g) * torch.linalg.vector_norm(r)))


def psnr(gen: np.ndarray, real: np.ndarray) -> float:
    """PSNR of two uint8 frames."""
    mse = float(np.mean((gen.astype(np.float32) - real.astype(np.float32)) ** 2))
    return float(10.0 * np.log10(255.0**2 / max(mse, 1e-8)))


def ssim(gen: np.ndarray, real: np.ndarray) -> float:
    """Structural similarity of two uint8 frames (skimage, imported lazily)."""
    from skimage.metrics import structural_similarity

    return float(
        structural_similarity(gen, real, channel_axis=2, data_range=255)
    )


def _frames_to_tensor(frames: Sequence[np.ndarray], device: torch.device) -> torch.Tensor:
    """Stack uint8 RGB frames and scale them to the [-1, 1] range LPIPS expects."""
    stacked = np.stack([np.asarray(frame, dtype=np.float32) for frame in frames], axis=0)
    tensor = torch.from_numpy(stacked).permute(0, 3, 1, 2).to(device)
    return tensor / 127.5 - 1.0


class LpipsMetric:
    """Reference LPIPS (AlexNet, v0.1) over uint8 RGB frames."""

    def __init__(self, net: str = "alex", device: str = "cuda") -> None:
        import lpips

        self.device = torch.device(device)
        self.model = lpips.LPIPS(net=net).to(self.device).eval()

    @torch.no_grad()
    def per_frame(
        self, gen: Sequence[np.ndarray], real: Sequence[np.ndarray]
    ) -> list[float]:
        """LPIPS for each pair of frames at its index."""
        if len(gen) != len(real):
            raise ValueError("gen and real must contain the same number of frames")
        gen_tensor = _frames_to_tensor(gen, self.device)
        real_tensor = _frames_to_tensor(real, self.device)
        scores = self.model(gen_tensor, real_tensor)
        return [float(value) for value in scores.reshape(-1).cpu()]


def temporal_difference(frames: Sequence[np.ndarray]) -> float:
    """Mean absolute difference between consecutive frames."""
    arrays = [np.asarray(frame, dtype=np.float32) for frame in frames]
    if len(arrays) < 2:
        return 0.0
    return float(
        np.mean(
            [
                np.abs(arrays[index + 1] - arrays[index]).mean()
                for index in range(len(arrays) - 1)
            ]
        )
    )


def warp_error(frames: Sequence[np.ndarray]) -> float:
    """Photometric residual after warping a frame by the flow to the previous one.

    No ground-truth flow is available, so Farneback flow is used and the residual
    is read as a temporal-consistency proxy: lower means the clip moves coherently
    instead of flickering.
    """
    import cv2

    arrays = [np.asarray(frame, dtype=np.uint8) for frame in frames]
    residuals = []
    for index in range(len(arrays) - 1):
        previous = cv2.cvtColor(arrays[index], cv2.COLOR_RGB2GRAY)
        current = cv2.cvtColor(arrays[index + 1], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        height, width = previous.shape
        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
        warped = cv2.remap(
            arrays[index + 1],
            (grid_x + flow[..., 0]).astype(np.float32),
            (grid_y + flow[..., 1]).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        residuals.append(float(np.abs(warped.astype(np.float32) - arrays[index]).mean()))
    return float(np.mean(residuals)) if residuals else 0.0
