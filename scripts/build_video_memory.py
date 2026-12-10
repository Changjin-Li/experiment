"""Build a video memory bank and real-future reference clips with the frozen VAE.

Sources: 9-frame real clips ``[t, t+1, ..., t+8]`` encoded to latents, plus a pooled
scene token for retrieval.  Queries: one frame per log whose real future is encoded
at two strides (1 = 0.9 s at 10 Hz, 5 = 4 s) so the rollout can be compared in the
model's own latent space.

The DiT is kept on CPU: the 3D VAE encoder needs the whole GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dcrm.paths import (
    SIMWAM_ASSETS,
    SIMWAM_ROOT,
    SIMWAM_SRC,
    VIDEO_MEMORY_DIR,
    clip_index_path,
)

sys.path.insert(0, SIMWAM_SRC)

from omegaconf import OmegaConf

INDEX = clip_index_path("mini")
OUT = VIDEO_MEMORY_DIR
REPO = SIMWAM_ROOT
ASSETS = SIMWAM_ASSETS


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_model(device: str = "cuda"):
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", ASSETS)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    if SIMWAM_SRC not in sys.path:
        sys.path.insert(0, SIMWAM_SRC)
    from simwam.runtime import create_simwam

    cfg = OmegaConf.load(f"{REPO}/configs/model/simwam_navsim.yaml")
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
    tensor = transforms.functional.normalize(tensor, [0.5] * 3, [0.5] * 3)
    return tensor


@torch.no_grad()
def encode_clip(model, items, size: tuple[int, int]):
    tensors = [preprocess(item["path"], size) for item in items]
    video = torch.stack(tensors, dim=1).unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
    latents = model.vae.encode([video[0]], device="cuda")  # [1,48,3,h,w]
    z = latents[0, :, 0]
    z = torch.nn.functional.adaptive_avg_pool2d(z.unsqueeze(0), (16, 32))[0]
    scene_token = z.permute(1, 2, 0).reshape(-1, z.shape[0]).float().cpu().numpy()
    return latents[0].float().cpu().numpy().astype(np.float16), scene_token.astype(np.float32)


def save_npz(path: str, latents: np.ndarray, scene_token: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, latents=latents, scene_token=scene_token)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-log", type=int, default=8)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-queries", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    size = (args.height, args.width)

    with open(INDEX) as f:
        index = json.load(f)

    source_positions = {}
    for log_name, frames in index.items():
        n = len(frames)
        lo, hi = 20, n - 12
        if hi <= lo:
            continue
        picks = np.linspace(lo, hi - 1, args.per_log).round().astype(int)
        source_positions[log_name] = sorted(set(int(x) for x in picks))

    query_positions = {}
    if not args.no_queries:
        for log_name, frames in index.items():
            n = len(frames)
            if n < 60:
                continue
            blocked = source_positions.get(log_name, [])
            best = None
            for p in range(40, n - 51):
                if all(abs(p - q) > 20 for q in blocked):
                    if best is None or abs(p - n // 2) < abs(best - n // 2):
                        best = p
            if best is not None:
                query_positions[log_name] = best

    log(f"sources={sum(len(v) for v in source_positions.values())} queries={len(query_positions)}")
    model = build_model("cuda")
    log("vae ready")

    sources, queries = [], []
    start = time.time()
    for log_name, positions in source_positions.items():
        frames = index[log_name]
        for p in positions:
            clip = frames[p : p + 9]
            if len(clip) < 9:
                continue
            latents, scene_token = encode_clip(model, clip, size)
            token = clip[0]["token"]
            rel = f"{log_name}/{token}.npz"
            save_npz(os.path.join(args.out, rel), latents, scene_token)
            sources.append(
                {
                    "log": log_name,
                    "record_index": int(clip[0]["i"]),
                    "token": token,
                    "path": rel,
                    "cmd": clip[0]["cmd"],
                    "ego": clip[0]["ego"],
                }
            )
    log(f"sources done: {len(sources)} in {time.time() - start:.1f}s")

    start = time.time()
    for log_name, p in query_positions.items():
        frames = index[log_name]
        for stride in (1, 5):
            idxs = [p + k * stride for k in range(9)]
            if idxs[-1] >= len(frames):
                continue
            clip = [frames[i] for i in idxs]
            latents, scene_token = encode_clip(model, clip, size)
            token = frames[p]["token"]
            rel = f"real_future/{log_name}_{token}_s{stride}.npz"
            save_npz(os.path.join(args.out, rel), latents, scene_token)
            queries.append(
                {
                    "log": log_name,
                    "record_index": int(frames[p]["i"]),
                    "token": token,
                    "stride": stride,
                    "path": rel,
                    "cmd": frames[p]["cmd"],
                    "ego": frames[p]["ego"],
                    "frame_path": frames[p]["path"],
                }
            )
    log(f"queries done: {len(queries)} in {time.time() - start:.1f}s")

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"sources": sources, "queries": queries}, f, indent=1)
    log(f"manifest -> {os.path.join(args.out, 'manifest.json')}")


if __name__ == "__main__":
    main()
