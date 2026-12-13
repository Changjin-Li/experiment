"""Frozen VAE clip encoding shared by the dataset scripts."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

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
    fit into a small container. Clip encoding needs the VAE only, so this skips
    the DiT entirely.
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
    """Decode one frame to a normalised ``[3, H, W]`` float tensor.

    OpenCV is used instead of PIL because it releases the GIL during decoding and
    resizing; with PIL the encoder was pinned to a single core no matter how many
    decode threads were configured.
    """
    import cv2

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (int(size[1]), int(size[0])), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    return (tensor - 0.5) / 0.5


def preprocess_many(items, size: tuple[int, int], workers: int = 8):
    """Decode frames in parallel; the shared filesystem has long per-file latency."""
    if workers <= 1 or len(items) <= 1:
        return [preprocess(item["path"], size) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(lambda item: preprocess(item["path"], size), items))


def _split_scene_token(clip_latents: torch.Tensor) -> np.ndarray:
    z = clip_latents[:, 0]
    z = torch.nn.functional.adaptive_avg_pool2d(z.unsqueeze(0), (16, 32))[0]
    return z.permute(1, 2, 0).reshape(-1, z.shape[0]).float().cpu().numpy()


@torch.no_grad()
def encode_clips(model, clips, size: tuple[int, int], workers: int = 8):
    """Encode several clips with one VAE call and one parallel decode pass.

    Decoding dominates the wall clock on the shared filesystem, so the frames of
    all clips are decoded in a single pool and the VAE then runs on the stacked
    clips.  Returns one ``(latents, scene_token)`` pair per input clip, with
    ``latents`` shaped ``[C, T, h, w]``.
    """
    vae = getattr(model, "vae", model)
    device = next(vae.parameters()).device
    flat = [item for clip in clips for item in clip]
    tensors = preprocess_many(flat, size, workers)
    videos, offset = [], 0
    for clip in clips:
        videos.append(torch.stack(tensors[offset : offset + len(clip)], dim=1))
        offset += len(clip)
    latents = vae.encode(
        [video.to(device=device, dtype=torch.bfloat16) for video in videos],
        device=str(device),
    )
    results = []
    for index in range(len(videos)):
        clip_latents = latents[index].float()
        results.append(
            (
                clip_latents.cpu().numpy().astype(np.float16),
                _split_scene_token(clip_latents).astype(np.float32),
            )
        )
    return results


def save_npz(path: str, latents: np.ndarray, scene_token: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, latents=latents, scene_token=scene_token)
