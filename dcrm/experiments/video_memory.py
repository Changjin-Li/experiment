"""Frozen VAE clip encoding shared by the video-memory scripts."""

from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from dcrm.paths import SIMWAM_ASSETS, SIMWAM_ROOT, SIMWAM_SRC


def build_model(device: str = "cuda"):
    """Load the frozen SimWAM VAE on ``device`` with the DiT kept on CPU."""
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", SIMWAM_ASSETS)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    if SIMWAM_SRC not in __import__("sys").path:
        __import__("sys").path.insert(0, SIMWAM_SRC)

    from omegaconf import OmegaConf
    from simwam.runtime import create_simwam

    cfg = OmegaConf.load(f"{SIMWAM_ROOT}/configs/model/simwam_navsim.yaml")
    OmegaConf.set_struct(cfg, False)
    cfg.proprio_dim = 8
    cfg.video_dit_config.use_gradient_checkpointing = False
    cfg.action_dit_config.use_gradient_checkpointing = False
    model = create_simwam(
        model_id=cfg.model_id,
        tokenizer_model_id=cfg.tokenizer_model_id,
        video_dit_config=cfg.video_dit_config,
        action_dit_config=cfg.action_dit_config,
        tokenizer_max_len=128,
        load_text_encoder=False,
        proprio_dim=8,
        action_dit_pretrained_path=None,
        skip_dit_load_from_pretrain=True,
        video_scheduler=cfg.video_scheduler,
        action_scheduler=cfg.action_scheduler,
        loss=cfg.loss,
        mot_checkpoint_mixed_attn=False,
        mot_attention_mask_mode="isolated",
        redirect_common_files=True,
        model_dtype=torch.bfloat16,
        device="cpu",
    )
    model.vae.to(device).eval()
    return model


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


@torch.no_grad()
def encode_clip(model, items, size: tuple[int, int]):
    tensors = [preprocess(item["path"], size) for item in items]
    video = torch.stack(tensors, dim=1).unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
    latents = model.vae.encode([video[0]], device="cuda")
    z = latents[0, :, 0]
    z = torch.nn.functional.adaptive_avg_pool2d(z.unsqueeze(0), (16, 32))[0]
    scene_token = z.permute(1, 2, 0).reshape(-1, z.shape[0]).float().cpu().numpy()
    return latents[0].float().cpu().numpy().astype(np.float16), scene_token.astype(np.float32)


def save_npz(path: str, latents: np.ndarray, scene_token: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, latents=latents, scene_token=scene_token)
