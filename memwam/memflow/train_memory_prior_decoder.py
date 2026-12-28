"""Train an attention-based decoder that reads discrete prototype memory."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.injection.action_memory import (
    denormalize_action_poses,
    normalize_action_poses,
)
from memwam.memflow.build_structured_history_prior import history_anchor, metrics_physical
from memwam.memflow.data import load_packed_records


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def normalize_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def build_candidates(
    query_context: np.ndarray,
    query_history: np.ndarray,
    query_logs: list[str] | None,
    proto_context: np.ndarray,
    proto_history: np.ndarray,
    proto_logs: list[str],
    proto_residual: np.ndarray,
    alpha: float,
    top_m: int,
    device: torch.device,
    chunk: int = 1024,
):
    qc = torch.from_numpy(normalize_rows(query_context.astype(np.float32))).to(device)
    bc = torch.from_numpy(normalize_rows(proto_context.astype(np.float32))).to(device)
    qh = torch.from_numpy(
        normalize_rows(query_history.astype(np.float32))
    ).to(device)
    bh = torch.from_numpy(normalize_rows(proto_history.astype(np.float32))).to(
        device
    )
    proto_count = len(proto_context)
    n = len(query_context)
    m = min(int(top_m), proto_count)
    cand_idx = np.zeros((n, m), dtype=np.int64)
    cand_scores = np.zeros((n, m), dtype=np.float32)
    cand_valid = np.ones((n, m), dtype=bool)
    for offset in range(0, n, chunk):
        end = min(offset + chunk, n)
        sim = qc[offset:end] @ bc.T
        if alpha > 0.0:
            sim = sim + float(alpha) * (qh[offset:end] @ bh.T)
        if query_logs is not None:
            for row in range(offset, end):
                log_name = query_logs[row]
                for col, proto_log in enumerate(proto_logs):
                    if proto_log == log_name:
                        sim[row - offset, col] = -1e9
        values, indices = sim.topk(m, dim=1)
        idx_cpu = indices.cpu().numpy()
        score_cpu = values.cpu().numpy()
        valid_cpu = score_cpu > -1e8
        # Fill fully masked rows with first prototype to keep shapes valid.
        empty = ~valid_cpu.any(axis=1)
        if np.any(empty):
            idx_cpu[empty] = np.arange(m)
            valid_cpu[empty] = False
        cand_idx[offset:end] = idx_cpu
        cand_scores[offset:end] = score_cpu
        cand_valid[offset:end] = valid_cpu
    cand_residual = proto_residual[cand_idx]
    return cand_idx, cand_scores, cand_valid, cand_residual


class MemoryPriorDecoder(nn.Module):
    def __init__(
        self,
        context_dim: int,
        history_dim: int,
        horizon: int = 8,
        action_dim: int = 3,
        d_model: int = 128,
        heads: int = 4,
        layers: int = 2,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        traj_dim = self.horizon * self.action_dim
        self.query_in = nn.Linear(context_dim + history_dim + traj_dim, d_model)
        self.cand_in = nn.Linear(
            context_dim + history_dim + traj_dim + 1, d_model
        )
        self.query_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cand_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, traj_dim),
        )

    def forward(
        self,
        query_context,
        query_history,
        query_anchor,
        cand_context,
        cand_history,
        cand_scores,
        cand_residual,
        cand_valid,
    ):
        batch, m = cand_context.shape[:2]
        q_in = torch.cat(
            [
                query_context,
                query_history,
                query_anchor.reshape(batch, -1),
            ],
            dim=-1,
        )
        q_token = self.query_in(q_in).unsqueeze(1) + self.query_type
        c_in = torch.cat(
            [
                cand_context,
                cand_history,
                cand_residual.reshape(batch, m, -1),
                cand_scores.unsqueeze(-1),
            ],
            dim=-1,
        )
        c_tokens = self.cand_in(c_in) + self.cand_type
        tokens = torch.cat([q_token, c_tokens], dim=1)
        key_mask = torch.cat(
            [
                torch.zeros(
                    (batch, 1), dtype=torch.bool, device=cand_valid.device
                ),
                ~cand_valid,
            ],
            dim=1,
        )
        encoded = self.encoder(tokens, src_key_padding_mask=key_mask)
        residual = self.head(self.norm(encoded[:, 0])).reshape(
            batch, self.horizon, self.action_dim
        )
        return query_anchor + residual


def run_model(model, arrays, indices, device, batch_size=512):
    outputs = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(indices), batch_size):
            batch_idx = indices[offset : offset + batch_size]
            batch = {
                key: torch.from_numpy(arrays[key][batch_idx]).to(device)
                for key in (
                    "query_context",
                    "query_history",
                    "query_anchor",
                    "cand_context",
                    "cand_history",
                    "cand_scores",
                    "cand_residual",
                    "cand_valid",
                )
            }
            pred = model(
                batch["query_context"],
                batch["query_history"],
                batch["query_anchor"],
                batch["cand_context"],
                batch["cand_history"],
                batch["cand_scores"],
                batch["cand_residual"],
                batch["cand_valid"],
            )
            outputs.append(pred.cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--packed_cache", default="/tmp/memflow_packed")
    parser.add_argument(
        "--context_embeddings",
        default="outputs/memflow/pattern_memory_mvp/context_emb_trainval.npy",
    )
    parser.add_argument(
        "--history_features",
        default="outputs/memflow/history_tokens_trainval.npz",
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument(
        "--prototype_memory",
        default="outputs/memflow/discrete_action_memory/prototype_memory_k64.npz",
    )
    parser.add_argument(
        "--navtest_context", default="outputs/memflow/pattern_memory_mvp/context_navtest.npz"
    )
    parser.add_argument(
        "--navtest_history",
        default="outputs/memflow/history_tokens_navtest.npz",
    )
    parser.add_argument("--out", default="outputs/memflow/memory_prior_decoder")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--top_m", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "packed_cache",
        "context_embeddings",
        "history_features",
        "val_mask",
        "prototype_memory",
        "navtest_context",
        "navtest_history",
        "out",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, resolve(value))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    records = load_packed_records(args.packed_cache)
    tokens = [str(r["token"]) for r in records]
    logs = [str(r["log"]) for r in records]
    log_to_index = {token: log for token, log in zip(tokens, logs)}
    target_norm = np.asarray(
        np.load(os.path.join(args.packed_cache, "action_target.npy"), mmap_mode="r"),
        dtype=np.float32,
    )
    context_emb = np.load(args.context_embeddings).astype(np.float32)
    val_mask = np.load(args.val_mask).astype(bool)
    train_rows = np.flatnonzero(~val_mask)
    val_rows = np.flatnonzero(val_mask)
    hist_payload = np.load(args.history_features, allow_pickle=True)
    hist_tokens = [str(t) for t in hist_payload["tokens"].tolist()]
    hist_values = np.asarray(hist_payload["history_features"], dtype=np.float32)
    hist_map = {token: index for index, token in enumerate(hist_tokens)}
    history = hist_values[
        np.asarray([hist_map[token] for token in tokens])
    ]
    hist_mean = history[train_rows].mean(axis=0)
    hist_std = np.maximum(history[train_rows].std(axis=0), 1e-4)
    history_desc = ((history - hist_mean) / hist_std).astype(np.float32)
    anchor_physical = history_anchor(history, accel_decay=0.8, yaw_decay=0.8)
    anchor_norm = normalize_action_poses(anchor_physical).astype(np.float32)
    proto = np.load(args.prototype_memory, allow_pickle=True)
    proto_rows = np.asarray(proto["prototype_rows"], dtype=np.int64)
    proto_context = np.asarray(proto["prototype_context"], dtype=np.float32)
    proto_history = np.asarray(proto["prototype_history"], dtype=np.float32)
    proto_residual = np.asarray(
        proto["prototype_residual_norm"], dtype=np.float32
    )
    proto_logs = [logs[row] for row in proto_rows]
    cand_idx, cand_scores, cand_valid, cand_residual = build_candidates(
        context_emb,
        history_desc,
        logs,
        proto_context,
        proto_history,
        proto_logs,
        proto_residual,
        float(args.alpha),
        int(args.top_m),
        device,
    )
    cand_context = proto_context[cand_idx]
    cand_history = proto_history[cand_idx]
    arrays = {
        "query_context": context_emb.astype(np.float32),
        "query_history": history_desc.astype(np.float32),
        "query_anchor": anchor_norm.astype(np.float32),
        "query_target": target_norm.astype(np.float32),
        "cand_context": cand_context.astype(np.float32),
        "cand_history": cand_history.astype(np.float32),
        "cand_scores": cand_scores.astype(np.float32),
        "cand_residual": cand_residual.astype(np.float32),
        "cand_valid": cand_valid,
        "cand_indices": cand_idx,
    }
    np.savez(
        os.path.join(args.out, "trainval_candidates.npz"),
        **{key: value for key, value in arrays.items()},
    )
    context_dim = context_emb.shape[1]
    history_dim = history_desc.shape[1]
    model = MemoryPriorDecoder(
        context_dim=context_dim,
        history_dim=history_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    train_indices = train_rows
    val_indices = val_rows
    best_ade = float("inf")
    best_state = None
    # Physical weights for loss: x scale, y scale, yaw scale.
    scale = torch.tensor(
        [66.74 / 2.0, 42.0 / 2.0, 3.53 / 2.0], device=device, dtype=torch.float32
    )
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        order = np.random.default_rng(int(args.seed) + epoch).permutation(train_indices)
        losses = []
        for offset in range(0, len(order), int(args.batch_size)):
            batch_idx = order[offset : offset + int(args.batch_size)]
            batch = {
                key: torch.from_numpy(arrays[key][batch_idx]).to(device)
                for key in (
                    "query_context",
                    "query_history",
                    "query_anchor",
                    "query_target",
                    "cand_context",
                    "cand_history",
                    "cand_scores",
                    "cand_residual",
                    "cand_valid",
                )
            }
            pred = model(
                batch["query_context"],
                batch["query_history"],
                batch["query_anchor"],
                batch["cand_context"],
                batch["cand_history"],
                batch["cand_scores"],
                batch["cand_residual"],
                batch["cand_valid"],
            )
            diff = (pred - batch["query_target"]) * scale
            loss = F.mse_loss(diff[..., :2], torch.zeros_like(diff[..., :2]))
            loss = loss + 0.1 * F.mse_loss(
                diff[..., 2], torch.zeros_like(diff[..., 2])
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        pred_val = run_model(model, arrays, val_indices, device)
        metrics = metrics_physical(pred_val, target_norm[val_indices])
        log(
            f"epoch={epoch} loss={float(np.mean(losses)):.4f} "
            f"val ADE={metrics['ade']:.4f} FDE={metrics['fde']:.4f}"
        )
        if metrics["ade"] < best_ade:
            best_ade = metrics["ade"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    val_pred = run_model(model, arrays, val_indices, device)
    val_metrics = metrics_physical(val_pred, target_norm[val_indices])
    log(
        f"best val ADE={val_metrics['ade']:.4f} FDE={val_metrics['fde']:.4f} "
        f"heading={val_metrics['heading_mae']:.4f}"
    )
    # Save navtest predictions.
    nav_ctx = np.load(args.navtest_context, allow_pickle=True)
    nav_tokens = [str(t) for t in nav_ctx["tokens"].tolist()]
    nav_context = np.asarray(nav_ctx["embeddings"], dtype=np.float32)
    nav_hist_payload = np.load(args.navtest_history, allow_pickle=True)
    nav_hist_tokens = [str(t) for t in nav_hist_payload["tokens"].tolist()]
    nav_hist_values = np.asarray(
        nav_hist_payload["history_features"], dtype=np.float32
    )
    nav_hist_map = {token: index for index, token in enumerate(nav_hist_tokens)}
    nav_history = np.zeros((len(nav_tokens), hist_values.shape[1]), dtype=np.float32)
    for row, token in enumerate(nav_tokens):
        src = nav_hist_map.get(token)
        if src is not None:
            nav_history[row] = nav_hist_values[src]
    nav_anchor_norm = normalize_action_poses(
        history_anchor(nav_history, accel_decay=0.8, yaw_decay=0.8)
    ).astype(np.float32)
    nav_history_desc = ((nav_history - hist_mean) / hist_std).astype(np.float32)
    nav_idx, nav_scores, nav_valid, nav_residual = build_candidates(
        nav_context,
        nav_history_desc,
        None,
        proto_context,
        proto_history,
        proto_logs,
        proto_residual,
        float(args.alpha),
        int(args.top_m),
        device,
    )
    nav_arrays = {
        "query_context": nav_context,
        "query_history": nav_history_desc,
        "query_anchor": nav_anchor_norm,
        "query_target": nav_anchor_norm,
        "cand_context": proto_context[nav_idx].astype(np.float32),
        "cand_history": proto_history[nav_idx].astype(np.float32),
        "cand_scores": nav_scores.astype(np.float32),
        "cand_residual": nav_residual.astype(np.float32),
        "cand_valid": nav_valid,
    }
    nav_pred = run_model(
        model, nav_arrays, np.arange(len(nav_tokens)), device
    )
    np.savez(
        os.path.join(args.out, "navtest_candidates.npz"),
        tokens=np.asarray(nav_tokens),
        query_context=nav_arrays["query_context"].astype(np.float32),
        query_history=nav_arrays["query_history"].astype(np.float32),
        query_anchor=nav_arrays["query_anchor"].astype(np.float32),
        cand_context=nav_arrays["cand_context"].astype(np.float32),
        cand_history=nav_arrays["cand_history"].astype(np.float32),
        cand_residual=nav_arrays["cand_residual"].astype(np.float32),
        cand_scores=nav_arrays["cand_scores"].astype(np.float32),
        cand_valid=nav_arrays["cand_valid"],
    )
    # Query-conditioned reliability from candidate similarity margin.
    nav_confidence = np.exp(
        (nav_scores[:, 0] - nav_scores[:, 1]) / 0.1
    ) / (1.0 + np.exp((nav_scores[:, 0] - nav_scores[:, 1]) / 0.1))
    np.savez(
        os.path.join(args.out, "navtest_decoder_prior.npz"),
        tokens=np.asarray(nav_tokens),
        prior_norm=nav_pred.astype(np.float32),
        prior_weights=np.clip(
            0.2 + 0.8 * nav_confidence[:, None], 0.1, 1.0
        ).astype(np.float32),
        confidence=nav_confidence.astype(np.float32),
        anchor_norm=nav_anchor_norm,
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "context_dim": context_dim,
                "history_dim": history_dim,
                "alpha": float(args.alpha),
                "top_m": int(args.top_m),
                "prototype_memory": args.prototype_memory,
            },
            "val_metrics": val_metrics,
        },
        os.path.join(args.out, "decoder.pt"),
    )
    summary = {
        "alpha": float(args.alpha),
        "top_m": int(args.top_m),
        "val_metrics": val_metrics,
        "best_epoch": None,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_navtest": len(nav_tokens),
        "nav_confidence_mean": float(nav_confidence.mean()),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log("done")


if __name__ == "__main__":
    main()
