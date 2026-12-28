"""Train the dynamic memory prefix adapter through the frozen SimWAM action expert."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.host import (
    DEFAULT_PROMPT,
    SimWAMHost,
    SimWAMHostConfig,
    load_cached_context,
)
from memwam.memflow.data import load_packed_records
from memwam.memflow.dynamic_memory_prefix import DynamicMemoryPrefixEncoder
from memwam.memflow.evaluate import load_records, read_frame
from memwam.paths import SIMWAM_CHECKPOINT


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def load_batch_images(paths: list[str], device: torch.device) -> torch.Tensor:
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(32, len(paths))
    ) as pool:
        images = list(pool.map(read_frame, paths))
    tensor = torch.stack(
        [
            torch.from_numpy(image).permute(2, 0, 1).float() / 127.5 - 1.0
            for image in images
        ],
        dim=0,
    )
    return tensor.to(device=device, dtype=torch.bfloat16)


def build_model_conditioning(
    simwam,
    first_latent: torch.Tensor,
    base_context: torch.Tensor,
    base_mask: torch.Tensor,
):
    fuse_flag = bool(
        getattr(simwam.video_expert, "fuse_vae_embedding_in_latents", False)
    )
    with torch.no_grad():
        batch = first_latent.shape[0]
        timestep_video = torch.zeros(
            (batch,), dtype=first_latent.dtype, device=first_latent.device
        )
        video_pre = simwam.video_expert.pre_dit(
            x=first_latent,
            timestep=timestep_video,
            context=base_context,
            context_mask=base_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = simwam._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=8,
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_kv_cache = simwam.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )
    return video_kv_cache, attention_mask, video_seq_len


def predict_action_with_grad(
    simwam,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    video_kv_cache,
    attention_mask: torch.Tensor,
    video_seq_len: int,
) -> torch.Tensor:
    action_pre = simwam.action_expert.pre_dit(
        action_tokens=latents_action,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
    )
    action_tokens = simwam.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"],
        action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload={
            "context": action_pre["context"],
            "mask": action_pre["context_mask"],
        },
        video_kv_cache=video_kv_cache,
        attention_mask=attention_mask,
        video_seq_len=video_seq_len,
    )
    return simwam.action_expert.post_dit(action_tokens, action_pre)


def action_flow_loss(
    simwam,
    adapter: DynamicMemoryPrefixEncoder,
    batch_rows: np.ndarray,
    arrays: dict[str, np.ndarray],
    base_context: torch.Tensor,
    base_mask: torch.Tensor,
    first_latent: torch.Tensor,
    video_kv_cache,
    attention_mask,
    video_seq_len: int,
    train: bool = True,
):
    device = first_latent.device
    slice_ = lambda key: torch.from_numpy(
        arrays[key][batch_rows].astype(np.float32)
    ).to(device)
    query_context = slice_("query_context")
    query_history = slice_("query_history")
    query_anchor = slice_("query_anchor")
    cand_context = slice_("cand_context")
    cand_history = slice_("cand_history")
    cand_residual = slice_("cand_residual")
    cand_scores = slice_("cand_scores")
    cand_valid = torch.from_numpy(arrays["cand_valid"][batch_rows]).to(device)
    target = slice_("query_target")
    tokens, token_mask = adapter(
        query_context,
        query_history,
        query_anchor,
        cand_context,
        cand_history,
        cand_residual,
        cand_scores,
        cand_valid,
    )
    context = torch.cat([base_context, tokens.to(dtype=base_context.dtype)], dim=1)
    context_mask = torch.cat([base_mask, token_mask], dim=1)
    batch = target.shape[0]
    noise = torch.randn_like(target)
    sigma = torch.rand((batch,), device=device) * 0.9 + 0.1
    sigma_view = sigma.view(batch, 1, 1)
    noisy = (1.0 - sigma_view) * target + sigma_view * noise
    timestep = (
        sigma * float(simwam.train_action_scheduler.num_train_timesteps)
    ).to(dtype=torch.bfloat16)
    pred = predict_action_with_grad(
        simwam,
        noisy.to(dtype=torch.bfloat16),
        timestep,
        context,
        context_mask,
        video_kv_cache,
        attention_mask,
        video_seq_len,
    )
    if simwam.action_prediction_type == "sample":
        pred = simwam._action_x_to_v(
            pred, noisy.to(dtype=torch.bfloat16), timestep
        )
    target_v = noise - target
    loss = F.mse_loss(pred.float(), target_v)
    return loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--records", default="outputs/memflow/joint_trainval.json")
    parser.add_argument("--packed_cache", default="/tmp/memflow_packed")
    parser.add_argument("--clip_index", default="outputs/clip_index_trainval.json")
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument("--simwam_checkpoint", default="")
    parser.add_argument("--out", default="outputs/memflow/dynamic_memory_prefix")
    parser.add_argument("--init_from", default="")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit_batches", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=10)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "records",
        "packed_cache",
        "clip_index",
        "candidates",
        "val_mask",
        "simwam_checkpoint",
        "out",
        "init_from",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, resolve(value))
    if not args.simwam_checkpoint:
        args.simwam_checkpoint = SIMWAM_CHECKPOINT
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    device = torch.device(args.device)
    with np.load(args.candidates, allow_pickle=True) as payload:
        arrays = {
            key: np.asarray(payload[key])
            for key in (
                "query_context",
                "query_history",
                "query_anchor",
                "query_target",
                "cand_context",
                "cand_history",
                "cand_residual",
                "cand_scores",
                "cand_valid",
            )
        }
        candidate_tokens = (
            [str(t) for t in payload["tokens"].tolist()]
            if "tokens" in payload.files
            else None
        )
    records = load_records(args.records)
    with open(args.clip_index, "r", encoding="utf-8") as handle:
        clip_index = json.load(handle)
    token_path = {}
    for entries in clip_index.values():
        for entry in entries:
            token = str(entry.get("token", ""))
            path = str(entry.get("path", ""))
            if token and path and token not in token_path:
                token_path[token] = path
    packed_records = load_packed_records(args.packed_cache)
    packed_tokens = [str(record["token"]) for record in packed_records]
    packed_index = {token: index for index, token in enumerate(packed_tokens)}
    proprio_all = np.asarray(
        np.load(os.path.join(args.packed_cache, "proprio.npy"), mmap_mode="r"),
        dtype=np.float32,
    )
    val_mask = np.load(args.val_mask).astype(bool)
    val_token_set = {
        token for token, is_val in zip(packed_tokens, val_mask) if bool(is_val)
    }
    if candidate_tokens is None:
        candidate_tokens = packed_tokens
    token_to_row = {token: index for index, token in enumerate(candidate_tokens)}
    items = []
    for record in records:
        token = str(record.get("token", ""))
        row = token_to_row.get(token)
        packed_row = packed_index.get(token)
        if row is None or packed_row is None:
            continue
        path = token_path.get(token)
        if not path or not os.path.isfile(path):
            continue
        items.append((record, row, packed_row, path))
    log(f"records={len(records)} matched={len(items)}")
    context_dim = int(arrays["query_context"].shape[1])
    history_dim = int(arrays["query_history"].shape[1])
    candidate_count = int(arrays["cand_context"].shape[1])
    host = SimWAMHost(
        SimWAMHostConfig(checkpoint=args.simwam_checkpoint, load_text_encoder=False)
    ).load()
    simwam = host._model
    simwam.eval()
    for parameter in simwam.parameters():
        parameter.requires_grad_(False)
    text_context, text_mask = load_cached_context(DEFAULT_PROMPT, device=str(device))
    adapter = DynamicMemoryPrefixEncoder(
        context_dim=context_dim,
        history_dim=history_dim,
        candidate_count=candidate_count,
        output_dim=int(text_context.shape[-1]),
    ).to(device)
    if args.init_from:
        payload = torch.load(args.init_from, map_location=device, weights_only=False)
        adapter.load_state_dict(payload["state_dict"], strict=False)
        log(f"initialized adapter from {args.init_from}")
    optimizer = torch.optim.AdamW(
        [p for p in adapter.parameters() if p.requires_grad],
        lr=float(args.lr),
        weight_decay=1e-4,
    )
    log(f"adapter params={sum(p.numel() for p in adapter.parameters()) / 1e6:.3f}M")

    def run_split(split_items, train: bool):
        adapter.train(train)
        indices = np.arange(len(split_items))
        if train:
            rng = np.random.default_rng(int(args.seed) + epoch)
            rng.shuffle(indices)
        losses = []
        for offset in range(0, len(indices), int(args.batch_size)):
            batch_items = [split_items[i] for i in indices[offset : offset + int(args.batch_size)]]
            batch_records = [item[0] for item in batch_items]
            batch_rows = np.asarray([item[1] for item in batch_items], dtype=np.int64)
            batch_packed = np.asarray([item[2] for item in batch_items], dtype=np.int64)
            batch_paths = [item[3] for item in batch_items]
            images = load_batch_images(batch_paths, device)
            with torch.no_grad():
                first_latent = simwam.vae.single_encode(
                    images.unsqueeze(2), device=str(device)
                ).to(device=device, dtype=torch.bfloat16)
                if first_latent.ndim == 4:
                    first_latent = first_latent.unsqueeze(0)
                batch = len(batch_records)
                base_context = text_context.to(device=device, dtype=torch.bfloat16)
                base_context = base_context.unsqueeze(0).expand(batch, -1, -1)
                base_mask = text_mask.to(device=device, dtype=torch.bool)
                base_mask = base_mask.unsqueeze(0).expand(batch, -1)
                proprios = torch.from_numpy(
                    proprio_all[batch_packed].astype(np.float32)
                ).to(device=device, dtype=torch.bfloat16)
                base_context, base_mask = simwam._append_proprio_to_context(
                    context=base_context,
                    context_mask=base_mask,
                    proprio=proprios,
                )
                video_kv_cache, attention_mask, video_seq_len = build_model_conditioning(
                    simwam, first_latent, base_context, base_mask
                )
            if train:
                optimizer.zero_grad(set_to_none=True)
            with (
                torch.enable_grad()
                if train
                else torch.no_grad()
            ):
                loss = action_flow_loss(
                    simwam,
                    adapter,
                    batch_rows,
                    arrays,
                    base_context,
                    base_mask,
                    first_latent,
                    video_kv_cache,
                    attention_mask,
                    video_seq_len,
                    train=train,
                )
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
            losses.append(float(loss.detach()))
            step_number = offset // int(args.batch_size) + 1
            if train and (
                step_number % int(args.log_every) == 0
                or int(args.log_every) <= 0
            ):
                log(f"epoch={epoch} step={step_number} loss={np.mean(losses):.5f}")
            if int(args.limit_batches) > 0 and step_number >= int(args.limit_batches):
                break
        return float(np.mean(losses)) if losses else float("nan")

    train_items = [item for item in items if str(item[0]["token"]) not in val_token_set]
    val_items = [item for item in items if str(item[0]["token"]) in val_token_set]
    log(f"train_items={len(train_items)} val_items={len(val_items)}")
    best_val = float("inf")
    for epoch in range(1, int(args.epochs) + 1):
        started = time.time()
        train_loss = run_split(train_items, train=True)
        val_loss = run_split(val_items, train=False)
        log(
            f"epoch={epoch}/{args.epochs} train_loss={train_loss:.5f} "
            f"val_loss={val_loss:.5f} elapsed={time.time() - started:.0f}s"
        )
        adapter.save(os.path.join(args.out, "adapter_last.pt"))
        if val_loss < best_val:
            best_val = val_loss
            adapter.save(os.path.join(args.out, "adapter_best.pt"))
    save_json(
        os.path.join(args.out, "summary.json"),
        {
            "train_items": len(train_items),
            "val_items": len(val_items),
            "best_val_flow_loss": best_val,
            "adapter_config": adapter.config(),
        },
        config=vars(args),
    )
    log("done")


if __name__ == "__main__":
    main()
