"""Extract frozen SimWAM first-frame visual tokens for memflow records.

For each record the frozen video expert processes the clean first-frame latent
(plus text/proprio context) and produces scene tokens aligned with the world
model's own visual representation. Tokens are spatially pooled to a 4x4 grid
and stored as a float16 memmap for lightweight planning conditioning.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.paths import SIMWAM_CHECKPOINT
from memwam.memflow.data import load_records

FRAME_SIZE = (672, 384)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def pad_vector(values, size: int) -> np.ndarray:
    array = np.asarray(
        [0.0 if value is None else float(value) for value in (values or [])],
        dtype=np.float32,
    ).reshape(-1)
    if array.size == size:
        return array
    output = np.zeros(int(size), dtype=np.float32)
    count = min(int(size), array.size)
    output[:count] = array[:count]
    return output


def video_tokens_first_frame(
    model,
    first_latent: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
) -> torch.Tensor:
    """Run the frozen video expert on a single frame and return final tokens."""
    ve = model.video_expert
    mot = model.mot
    fuse_flag = bool(getattr(ve, "fuse_vae_embedding_in_latents", False))
    timestep = torch.zeros(
        (first_latent.shape[0],),
        dtype=first_latent.dtype,
        device=first_latent.device,
    )
    pre = ve.pre_dit(
        x=first_latent,
        timestep=timestep,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    tokens = pre["tokens"]
    seq_len = int(tokens.shape[1])
    mask = ve.build_video_to_video_mask(
        seq_len, int(pre["meta"]["tokens_per_frame"]), tokens.device
    )
    for layer_idx in range(mot.num_layers):
        block = ve.blocks[layer_idx]
        q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = (
            mot._build_expert_attention_io(
                ve, block, tokens, pre["freqs"], pre["t_mod"]
            )
        )
        mixed = mot._mixed_attention(
            q_cat=q, k_cat=k, v_cat=v, attention_mask=mask
        )
        tokens = mot._apply_post_with_optional_checkpoint(
            block=block,
            residual_x=residual_x,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            use_gradient_checkpointing=False,
            mixed_slice=mixed,
            context_payload={"context": pre["context"], "mask": pre["context_mask"]},
        )
    return tokens


def pool_tokens(
    tokens: torch.Tensor,
    tokens_per_frame: int,
    grid_height: int,
    grid_width: int,
    pool_height: int,
    pool_width: int,
) -> torch.Tensor:
    batch, seq_len, dim = tokens.shape
    frames = max(seq_len // int(tokens_per_frame), 1)
    grid = tokens.reshape(batch, frames, grid_height, grid_width, dim)
    grid = grid.permute(0, 1, 4, 2, 3).reshape(
        batch * frames, dim, grid_height, grid_width
    )
    pooled = torch.nn.functional.adaptive_avg_pool2d(
        grid, (pool_height, pool_width)
    )
    pooled = pooled.reshape(batch, frames, dim, pool_height, pool_width)
    pooled = pooled.permute(0, 1, 3, 4, 2).reshape(
        batch, frames * pool_height * pool_width, dim
    )
    return pooled


def read_frame(path: str) -> np.ndarray:
    import cv2

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, FRAME_SIZE, interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("trainval", "navtest"), required=True)
    parser.add_argument("--records", default="")
    parser.add_argument("--packed-cache", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pool_h", type=int, default=4)
    parser.add_argument("--pool_w", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name in ("records", "packed_cache", "out"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    if args.split == "trainval":
        packed_cache = args.packed_cache or "/tmp/memflow_packed"
        records = load_records(args.records or "outputs/memflow/joint_trainval.json")
        target_latents = np.load(
            os.path.join(packed_cache, "target_latents.npy"), mmap_mode="r"
        )
        proprio_array = np.load(
            os.path.join(packed_cache, "proprio.npy"), mmap_mode="r"
        )
        # Align packed rows with the record file order.
        rows = np.asarray(
            [int(record.get("packed_index", index)) for index, record in enumerate(records)],
            dtype=np.int64,
        )
        if int(args.limit) > 0:
            rows = rows[: int(args.limit)]
            records = records[: int(args.limit)]
    else:
        records = load_records(
            args.records or "outputs/memflow/navtest_records.json"
        )
        if int(args.limit) > 0:
            records = records[: int(args.limit)]
        rows = None
    device = torch.device(args.device)
    host = SimWAMHost(
        SimWAMHostConfig(
            checkpoint=SIMWAM_CHECKPOINT, load_text_encoder=False
        )
    ).load()
    simwam = host._model
    text_context, text_mask = load_cached_context(DEFAULT_PROMPT, device=str(device))
    text_context = text_context[None]
    text_mask = text_mask[None]
    count = len(records)
    dim = int(simwam.video_expert.hidden_dim)
    out = np.lib.format.open_memmap(
        args.out,
        mode="w+",
        dtype=np.float16,
        shape=(count, int(args.pool_h) * int(args.pool_w), dim),
    )
    started = time.time()
    batch_size = max(int(args.batch_size), 1)
    for offset in range(0, count, batch_size):
        batch_records = records[offset : offset + batch_size]
        batch_tokens = len(batch_records)
        if rows is None:
            paths = [record["paths"][0] for record in batch_records]
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(16, len(paths))
            ) as pool:
                images = list(pool.map(read_frame, paths))
            image_tensor = torch.stack(
                [
                    torch.from_numpy(image).permute(2, 0, 1).float() / 127.5 - 1.0
                    for image in images
                ],
                dim=0,
            ).to(device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                first_latent = simwam.vae.single_encode(
                    image_tensor.unsqueeze(2), device=str(device)
                ).to(device=device, dtype=torch.bfloat16)
            if first_latent.ndim == 4:
                first_latent = first_latent.unsqueeze(0)
            prop = np.stack(
                [
                    pad_vector(record.get("proprio"), 8)
                    for record in batch_records
                ],
                axis=0,
            )
        else:
            row_ids = rows[offset : offset + batch_tokens]
            first_latent = (
                torch.from_numpy(
                    np.array(
                        target_latents[row_ids, :, 0:1, :, :], dtype=np.float32
                    )
                )
                .to(device=device, dtype=torch.bfloat16)
            )
            prop = np.array(proprio_array[row_ids], dtype=np.float32)
        proper_tensor = torch.from_numpy(prop).to(device=device, dtype=torch.bfloat16)
        context_b, mask_b = simwam._append_proprio_to_context(
            text_context.expand(batch_tokens, -1, -1),
            text_mask.expand(batch_tokens, -1),
            proper_tensor,
        )
        with torch.no_grad():
            with torch.autocast(
                device_type="cuda" if str(device).startswith("cuda") else "cpu",
                dtype=torch.bfloat16,
                enabled=str(device).startswith("cuda"),
            ):
                tokens = video_tokens_first_frame(
                    simwam, first_latent, context_b, mask_b
                )
                patch = getattr(simwam.video_expert, "patch_size", (1, 2, 2))
                grid_height = int(first_latent.shape[-2]) // int(patch[-2])
                grid_width = int(first_latent.shape[-1]) // int(patch[-1])
                tokens_per_frame = grid_height * grid_width
                pooled = pool_tokens(
                    tokens.float(),
                    tokens_per_frame,
                    grid_height,
                    grid_width,
                    int(args.pool_h),
                    int(args.pool_w),
                )
        out[offset : offset + batch_tokens] = (
            pooled.float().cpu().numpy().astype(np.float16)
        )
        if (offset // batch_size + 1) % 20 == 0 or offset + batch_tokens >= count:
            out.flush()
            elapsed = time.time() - started
            rate = (offset + batch_tokens) / max(elapsed, 1e-9)
            log(
                f"wrote {offset + batch_tokens}/{count} elapsed={elapsed:.0f}s "
                f"rate={rate:.2f}/s"
            )
    out.flush()
    log(f"done wrote {args.out}")


if __name__ == "__main__":
    main()
