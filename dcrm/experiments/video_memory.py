"""Frozen VAE clip encoding shared by the video-memory scripts."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from dcrm.paths import SIMWAM_ASSETS, SIMWAM_ROOT, SIMWAM_SRC


def _prepare_imports() -> None:
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", SIMWAM_ASSETS)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    if SIMWAM_SRC not in sys.path:
        sys.path.insert(0, SIMWAM_SRC)


def build_vae(device: str = "cuda"):
    """Load only the frozen Wan2.2 VAE.

    The full SimWAM runtime also instantiates the 5B video DiT, which does not
    fit into a small container. Prototype and clip encoding need the VAE only,
    so this skips the DiT entirely.
    """
    _prepare_imports()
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


def preprocess(path: str, size: tuple[int, int]) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    tensor = transforms.functional.to_tensor(image)
    tensor = transforms.functional.resize(
        tensor,
        list(size),
        interpolation=transforms.functional.InterpolationMode.BILINEAR,
        antialias=True,
    )
    return transforms.functional.normalize(tensor, [0.5] * 3, [0.5] * 3)


def preprocess_many(items, size: tuple[int, int], workers: int = 8):
    """Decode frames in parallel; the shared filesystem has long per-file latency."""
    if workers <= 1 or len(items) <= 1:
        return [preprocess(item["path"], size) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(lambda item: preprocess(item["path"], size), items))


@torch.no_grad()
def encode_clip(model, items, size: tuple[int, int], workers: int = 8):
    """Encode a clip with ``model.vae`` or with a bare VAE module."""
    vae = getattr(model, "vae", model)
    device = next(vae.parameters()).device
    tensors = preprocess_many(items, size, workers)
    video = torch.stack(tensors, dim=1).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    latents = vae.encode([video[0]], device=str(device))
    z = latents[0, :, 0]
    z = torch.nn.functional.adaptive_avg_pool2d(z.unsqueeze(0), (16, 32))[0]
    scene_token = z.permute(1, 2, 0).reshape(-1, z.shape[0]).float().cpu().numpy()
    return latents[0].float().cpu().numpy().astype(np.float16), scene_token.astype(np.float32)


def save_npz(path: str, latents: np.ndarray, scene_token: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, latents=latents, scene_token=scene_token)
