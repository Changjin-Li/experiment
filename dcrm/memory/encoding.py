"""Frozen VAE encoding for memory clip prototypes.

The VAE is loaded only when visual prototypes are enabled; geometry-only memory
construction does not import torch.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dcrm.paths import SIMWAM_ASSETS, SIMWAM_ROOT, SIMWAM_SRC


def _prepare_imports() -> None:
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", SIMWAM_ASSETS)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    if SIMWAM_SRC not in sys.path:
        sys.path.insert(0, SIMWAM_SRC)


def build_vae(device: str = "cuda"):
    """Load the frozen Wan2.2 VAE used by SimWAM clip encoding."""
    _prepare_imports()
    import torch
    from omegaconf import OmegaConf
    from simwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs

    cfg = OmegaConf.load(f"{SIMWAM_ROOT}/configs/model/simwam_navsim.yaml")
    _, _, vae_config, _ = _resolve_configs(
        model_id=cfg.model_id,
        tokenizer_model_id=cfg.tokenizer_model_id,
        redirect_common_files=True,
    )
    vae_config.download_if_necessary()
    vae = _load_registered_model(
        vae_config.path,
        "wan_video_vae",
        torch_dtype=torch.bfloat16,
        device=device,
    )
    return vae.eval()


def _preprocess(path: str, size: tuple[int, int]):
    import cv2
    import torch

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (int(size[1]), int(size[0])), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    return (tensor - 0.5) / 0.5


def _preprocess_many(paths: list[str], size: tuple[int, int], workers: int = 1):
    if workers <= 1 or len(paths) <= 1:
        return [_preprocess(path, size) for path in paths]
    with ThreadPoolExecutor(max_workers=min(int(workers), len(paths))) as pool:
        return list(pool.map(lambda path: _preprocess(path, size), paths))


def appearance_vector(latents: np.ndarray) -> np.ndarray:
    """Compact channel mean/std signature of the first latent frame."""
    array = np.asarray(latents, dtype=np.float32)
    first = array[:, 0]
    return np.concatenate(
        [first.mean(axis=(1, 2)), first.std(axis=(1, 2))]
    ).astype(np.float32)


def encode_clip(
    vae,
    paths: list[str],
    size: tuple[int, int] = (384, 672),
    device: str = "cuda",
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode one clip to ``[C, T, h, w]`` latents and a compact appearance vector."""
    import torch

    tensors = _preprocess_many(paths, size, workers=workers)
    video = torch.stack(tensors, dim=1)
    with torch.no_grad():
        latent = vae.encode(
            [video.to(device=device, dtype=torch.bfloat16)], device=str(device)
        )[0].float()
    latents = latent.cpu().numpy().astype(np.float16)
    return latents, appearance_vector(latents)
