"""Frozen VAE encoding for memory clip prototypes.

The VAE is loaded only when visual prototypes are enabled; geometry-only memory
construction does not import torch.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from memwam.paths import SIMWAM_ASSETS, SIMWAM_ROOT, SIMWAM_SRC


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
    from simwam.models.wan22.helpers.loader import (
        _load_registered_model,
        _resolve_configs,
    )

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
    image = cv2.resize(
        image, (int(size[1]), int(size[0])), interpolation=cv2.INTER_AREA
    )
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
    return np.concatenate([first.mean(axis=(1, 2)), first.std(axis=(1, 2))]).astype(
        np.float32
    )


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


def encode_clips_batch(
    vae,
    clips_paths: list[list[str]],
    size: tuple[int, int] = (384, 672),
    device: str = "cuda",
    workers: int = 32,
    batch_size: int = 16,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Encode multiple clips in batches with one shared frame-decode pool."""
    import torch

    results = []
    for offset in range(0, len(clips_paths), max(int(batch_size), 1)):
        batch = clips_paths[offset : offset + max(int(batch_size), 1)]
        flat = [path for paths in batch for path in paths]
        tensors = _preprocess_many(flat, size, workers=workers)
        videos = []
        cursor = 0
        for paths in batch:
            count = len(paths)
            video = torch.stack(tensors[cursor : cursor + count], dim=1)
            videos.append(video.to(device=device, dtype=torch.bfloat16))
            cursor += count
        with torch.no_grad():
            latents = vae.encode(videos, device=str(device))
        for latent in latents:
            array = latent.float().cpu().numpy().astype(np.float16)
            results.append((array, appearance_vector(array)))
    return results


def fusion_cache_name(clip_key: str, config) -> str:
    """Deterministic cache filename for a fused multi-visit memory prototype."""
    structure_bands = int(getattr(config, "structure_bands", 4))
    structure_weight = float(getattr(config, "structure_weight", 0.9))
    band_decay = float(getattr(config, "structure_band_decay", 1.0))
    variance_tau = float(getattr(config, "structure_variance_tau", 4.0))
    consistency_tau = float(getattr(config, "structure_consistency_tau", 4.0))
    signature = (
        f"bands{structure_bands}_weight{structure_weight:.3f}_decay{band_decay:.3f}"
        f"_var{variance_tau:.3f}_cons{consistency_tau:.3f}"
    ).replace(".", "p")
    return os.path.splitext(os.path.basename(clip_key))[0] + f"_fused_{signature}.npz"
