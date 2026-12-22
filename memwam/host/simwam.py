"""Frozen SimWAM host.

Loads the released checkpoint with the 5B video DiT skipped
(``skip_dit_load_from_pretrain=True``) and only the VAE fetched from
ModelScope. The text context is the cached T5 prompt embedding built by the
official precompute script; :func:`load_cached_context` raises a clear error
when the cache is missing.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image
from torchvision import transforms

from ..paths import SIMWAM_ASSETS, SIMWAM_CHECKPOINT, SIMWAM_ROOT

DEFAULT_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Based on the past 2 seconds videos, predict and generate the next 4 seconds of "
    "realistic driving continuation, Maintain temporal consistency, stable camera "
    "perspective, natural motion flow without jitter or artifacts, clear details, and "
    "realistic physics. "
)


def cached_context_path(
    prompt: str,
    cache_dir: str = "",
    context_len: int = 256,
    text_encoder_id: str = "wan22ti2v5b",
) -> str:
    """Path of the official prompt embedding produced by the precompute script."""
    cache_dir = (
        cache_dir
        or os.environ.get("NAVSIM_TEXT_EMBED_CACHE", "")
        or os.path.join(SIMWAM_ASSETS, "text_embeds", "navsim")
    )
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return os.path.join(cache_dir, f"{hashed}.t5_len{context_len}.{text_encoder_id}.pt")


def load_cached_context(
    prompt: str,
    *,
    cache_dir: str = "",
    context_len: int = 256,
    device: str = "cuda",
):
    """Load the cached T5 context instead of re-loading the 11 GB text encoder."""
    import torch

    path = cached_context_path(prompt, cache_dir, context_len)
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            "missing prompt cache: "
            f"{path}; run third_party/SimWAM/scripts/precompute_navsim_text_embeds.py"
        )
    payload = torch.load(path, map_location="cpu")
    context = payload["context"].to(device=device, dtype=torch.bfloat16)
    mask = payload["mask"].bool().to(device)
    context[~mask] = 0
    return context, torch.ones_like(mask)


@dataclass
class SimWAMHostConfig:
    repo_root: str = SIMWAM_ROOT
    checkpoint: str = SIMWAM_CHECKPOINT
    asset_root: str = SIMWAM_ASSETS
    video_size: tuple = (384, 672)
    context_len: int = 256
    text_dim: int = 4096
    device: str = "cuda"
    load_text_encoder: bool = False
    prompt: Optional[str] = None
    mot_attention_mask_mode: str = "isolated"
    grad_checkpoint: bool = False


class SimWAMHost:
    def __init__(self, cfg: Optional[SimWAMHostConfig] = None) -> None:
        self.cfg = cfg or SimWAMHostConfig()
        self._model = None
        self._torch = None

    def load(self) -> "SimWAMHost":
        import torch
        from omegaconf import OmegaConf

        os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", self.cfg.asset_root)
        os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        if self.cfg.repo_root not in sys.path:
            sys.path.insert(0, f"{self.cfg.repo_root}/src")

        from simwam.runtime import create_simwam

        cfg = OmegaConf.load(f"{self.cfg.repo_root}/configs/model/simwam_navsim.yaml")
        OmegaConf.set_struct(cfg, False)
        cfg.proprio_dim = 8
        cfg.video_dit_config.use_gradient_checkpointing = bool(self.cfg.grad_checkpoint)
        cfg.action_dit_config.use_gradient_checkpointing = bool(
            self.cfg.grad_checkpoint
        )

        model = create_simwam(
            model_id=cfg.model_id,
            tokenizer_model_id=cfg.tokenizer_model_id,
            video_dit_config=cfg.video_dit_config,
            action_dit_config=cfg.action_dit_config,
            tokenizer_max_len=self.cfg.context_len,
            load_text_encoder=self.cfg.load_text_encoder,
            proprio_dim=8,
            action_dit_pretrained_path=None,
            skip_dit_load_from_pretrain=True,
            video_scheduler=cfg.video_scheduler,
            action_scheduler=cfg.action_scheduler,
            loss=cfg.loss,
            mot_checkpoint_mixed_attn=False,
            mot_attention_mask_mode=self.cfg.mot_attention_mask_mode,
            redirect_common_files=True,
            model_dtype=torch.bfloat16,
            device=self.cfg.device,
        )
        # Load the checkpoint straight to the device: a CPU copy needs another
        # full model worth of host memory, which small containers do not have.
        payload = torch.load(self.cfg.checkpoint, map_location=self.cfg.device)
        report = model.mot.load_state_dict(payload["mot"], strict=False)
        # The proprio encoder lives outside the MoT experts. Without loading it the
        # ego-state/command conditioning would be a fresh random linear layer per
        # process, which silently changes every sampled trajectory.
        loaded_extra = []
        if "proprio_encoder" in payload:
            if model.proprio_encoder is None:
                raise ValueError(
                    "checkpoint has `proprio_encoder` but the model has none"
                )
            proprio_report = model.proprio_encoder.load_state_dict(
                payload["proprio_encoder"], strict=False
            )
            if proprio_report.missing_keys:
                raise ValueError(
                    f"proprio_encoder missing keys: {proprio_report.missing_keys}"
                )
            loaded_extra.append("proprio_encoder")
        print(
            "[SimWAMHost] checkpoint loaded: "
            f"missing={len(report.missing_keys)} unexpected={len(report.unexpected_keys)} "
            f"extra={loaded_extra}"
        )
        del payload
        self._model = model.eval()
        self._torch = torch
        if self.cfg.load_text_encoder:
            if not self.cfg.prompt:
                raise ValueError("load_text_encoder=True requires cfg.prompt")
            with torch.no_grad():
                emb, _ = model.encode_prompt(self.cfg.prompt)
            self._context = emb[0].to(device=self.cfg.device, dtype=torch.bfloat16)
            self._context_mask = torch.ones(
                (self._context.shape[0],), device=self.cfg.device, dtype=torch.bool
            )
            # The text encoder is only needed once; free it before video rollout.
            model.text_encoder = None
            model.tokenizer = None
            torch.cuda.empty_cache()
        else:
            self._context = torch.zeros(
                (self.cfg.context_len, self.cfg.text_dim),
                device=self.cfg.device,
                dtype=torch.bfloat16,
            )
            self._context_mask = torch.ones(
                (self.cfg.context_len,), device=self.cfg.device, dtype=torch.bool
            )
        return self

    def _preprocess(self, image_path: str):
        torch = self._torch
        image = np.asarray(Image.open(image_path).convert("RGB"))
        tensor = transforms.functional.to_tensor(Image.fromarray(image))
        tensor = transforms.functional.resize(
            tensor,
            list(self.cfg.video_size),
            interpolation=transforms.functional.InterpolationMode.BILINEAR,
            antialias=True,
        )
        tensor = transforms.functional.normalize(tensor, [0.5] * 3, [0.5] * 3)
        return tensor.unsqueeze(0).contiguous().to(self.cfg.device, torch.bfloat16)
