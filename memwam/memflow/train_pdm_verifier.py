"""Train the downstream-PDM proposal verifier on labeled trainval proposals."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.data import load_packed_records
from memwam.memflow.pdm_verifier import PDMVerifier
from memwam.memflow.route_planner_data import split_planner_records


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


GATE_MARGINS = (0.0, 0.02, 0.05, 0.1)


class VerifierFeatureDataset(Dataset):
    def __init__(
        self,
        features_path: str,
        subset_mask: np.ndarray | None = None,
        context_base_dim: int = 0,
        visual_array: np.ndarray | None = None,
        bev_array: np.ndarray | None = None,
        world_array: np.ndarray | None = None,
        slot_mask: np.ndarray | None = None,
        history_array: np.ndarray | None = None,
    ):
        with np.load(features_path, allow_pickle=True) as payload:
            tokens = [str(t) for t in payload["tokens"].tolist()]
            self.tokens = tokens
            self.slot_features = payload["slot_features"]
            self.slot_valid = payload["slot_valid"]
            context = payload["context"]
            if int(context_base_dim) > 0:
                context = context[:, : int(context_base_dim)]
            self.context = context
            self.targets = payload["targets"]
        self.indices = (
            np.flatnonzero(subset_mask)
            if subset_mask is not None
            else np.arange(len(self.tokens))
        )
        self.visual_array = visual_array
        self.bev_array = bev_array
        self.world_array = world_array
        self.slot_mask = slot_mask
        self.history_array = history_array

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        row = int(self.indices[index])
        target = np.array(self.targets[row], dtype=np.float32)
        valid = np.array(self.slot_valid[row], dtype=bool) & np.isfinite(
            target[:, 0]
        )
        if self.slot_mask is not None:
            valid &= self.slot_mask
        context = np.array(self.context[row], dtype=np.float32)
        if self.history_array is not None:
            context = np.concatenate([context, self.history_array[index]])
        item = {
            "slot_features": torch.from_numpy(
                np.array(self.slot_features[row], dtype=np.float32)
            ),
            "context": torch.from_numpy(context),
            "slot_valid": torch.from_numpy(valid),
            "targets": torch.from_numpy(target),
        }
        if self.visual_array is not None:
            item["visual_tokens"] = torch.from_numpy(
                np.array(self.visual_array[index], dtype=np.float16)
            )
        if self.bev_array is not None:
            item["route_bev"] = torch.from_numpy(
                np.array(self.bev_array[index], dtype=np.float16)
            )
        if self.world_array is not None:
            item["world_tokens"] = torch.from_numpy(
                np.array(self.world_array[index], dtype=np.float16)
            )
        return item


def load_scene_arrays(
    tokens: list[str],
    rows: np.ndarray,
    *,
    use_visual: bool,
    use_route_bev: bool,
    use_world: bool,
    visual_path: str,
    route_bev_path: str,
    world_path: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    visual = None
    bev = None
    world = None
    if use_visual:
        if not visual_path:
            raise ValueError("--visual_tokens required when use_visual=1")
        records = load_packed_records("/tmp/memflow_packed")
        row_map = {str(r["token"]): i for i, r in enumerate(records)}
        mem = np.load(visual_path, mmap_mode="r")
        source_rows = np.asarray([row_map[tokens[int(r)]] for r in rows])
        visual = np.empty(
            (len(rows), int(mem.shape[1]), int(mem.shape[2])), dtype=np.float16
        )
        for offset in range(0, len(rows), 256):
            chunk = source_rows[offset : offset + 256]
            visual[offset : offset + len(chunk)] = np.asarray(
                mem[chunk], dtype=np.float16
            )
        log(
            f"loaded visual tokens {visual.shape} memory={visual.nbytes / 1e9:.2f}GB"
        )
    if use_route_bev:
        if not route_bev_path:
            raise ValueError("--route_bev required when use_route_bev=1")
        with np.load(route_bev_path, allow_pickle=True) as payload:
            bev_tokens = [str(t) for t in payload["tokens"].tolist()]
            bev_index = {t: i for i, t in enumerate(bev_tokens)}
            bev_array = np.asarray(payload["route_bev"], dtype=np.float16)
        source_rows = np.asarray([bev_index[tokens[int(r)]] for r in rows])
        bev = bev_array[source_rows]
        log(f"loaded route bev {bev.shape} memory={bev.nbytes / 1e9:.2f}GB")
    if use_world:
        if not world_path:
            raise ValueError("--world_tokens required when use_world=1")
        token_file = world_path.replace(".npy", "_tokens.npy")
        if os.path.isfile(token_file):
            world_tokens = [
                str(t) for t in np.load(token_file, allow_pickle=True).tolist()
            ]
            world_map = {t: i for i, t in enumerate(world_tokens)}
            source_rows = np.asarray([world_map[tokens[int(r)]] for r in rows])
        else:
            source_rows = rows
        mem = np.load(world_path, mmap_mode="r")
        world = np.empty((len(rows),) + tuple(mem.shape[1:]), dtype=np.float16)
        for offset in range(0, len(rows), 64):
            chunk = source_rows[offset : offset + 64]
            world[offset : offset + len(chunk)] = np.asarray(
                mem[chunk], dtype=np.float16
            )
        log(f"loaded world tokens {world.shape} memory={world.nbytes / 1e9:.2f}GB")
    return visual, bev, world


def verifier_loss(
    pred,
    targets,
    valid,
    ranking_tau: float = 0.05,
    pairwise_weight: float = 0.0,
    pairwise_scale: float = 0.05,
    advantage_weight: float = 0.0,
    structure_weight: float = 0.0,
    safety_weight: float = 0.0,
    safety_pos_weight: float = 8.0,
):
    mask = valid & torch.isfinite(targets[:, :, 0])
    mask_float = mask.float()
    reg = (
        F.smooth_l1_loss(
            pred[:, :, 0], targets[:, :, 0].nan_to_num(0.0), beta=0.05, reduction="none"
        )
        * mask_float
    ).sum() / mask_float.sum().clamp_min(1.0)
    if safety_weight > 0.0:
        binary_cols = [1, 2, 4, 5]
        ep_pred = pred[:, :, 3]
        ep_target = targets[:, :, 3].nan_to_num(0.0)
        aux = (
            F.smooth_l1_loss(ep_pred, ep_target, beta=0.05, reduction="none")
            * mask_float
        ).sum() / mask_float.sum().clamp_min(1.0)
    else:
        aux_pred = pred[:, :, 1:]
        aux_target = targets[:, :, 1:].nan_to_num(0.0)
        aux = (
            F.smooth_l1_loss(aux_pred, aux_target, beta=0.05, reduction="none")
            .mean(dim=-1)
            * mask_float
        ).sum() / mask_float.sum().clamp_min(1.0)
    logits = (pred[:, :, 0] / ranking_tau).masked_fill(~mask, -1e4)
    target_logits = (
        targets[:, :, 0].nan_to_num(0.0) / ranking_tau
    ).masked_fill(~mask, -1e4)
    target_distribution = torch.softmax(target_logits, dim=-1).detach()
    ranking = -(
        target_distribution * torch.log_softmax(logits, dim=-1)
    ).sum(dim=-1).mean()
    advantages = torch.zeros((), device=pred.device)
    if advantage_weight > 0.0:
        base_valid = mask[:, -1]
        base_pred = pred[:, -1:, 0]
        base_target = targets[:, -1:, 0]
        adv_mask = mask[:, :-1] & base_valid[:, None]
        adv_pred = pred[:, :-1, 0] - base_pred
        adv_target = targets[:, :-1, 0] - base_target
        advantages = (
            F.smooth_l1_loss(
                adv_pred,
                adv_target.nan_to_num(0.0),
                beta=0.05,
                reduction="none",
            )
            * adv_mask.float()
        ).sum() / adv_mask.float().sum().clamp_min(1.0)
    pairwise = torch.zeros((), device=pred.device)
    if pairwise_weight > 0.0:
        p = pred[:, :, 0]
        t = targets[:, :, 0]
        diff_t = t[:, :, None] - t[:, None, :]
        pair_mask = (
            mask[:, :, None]
            & mask[:, None, :]
            & torch.isfinite(diff_t)
            & (diff_t > 1e-6)
        )
        logits_pair = p[:, :, None] - p[:, None, :]
        pair_loss = F.softplus(-logits_pair / max(pairwise_scale, 1e-4))
        weight = (
            diff_t.detach().nan_to_num(0.0) / max(pairwise_scale, 1e-4)
        ).clamp(max=5.0)
        pairwise = (pair_loss * weight * pair_mask.float()).sum() / pair_mask.float().sum().clamp_min(1.0)
    structure = torch.zeros((), device=pred.device)
    safety = torch.zeros((), device=pred.device)
    if safety_weight > 0.0:
        binary_cols = [1, 2, 4, 5]
        safe_logits = pred[:, :, binary_cols]
        safe_targets = targets[:, :, binary_cols].nan_to_num(1.0).clamp(0.0, 1.0)
        fail_target = 1.0 - safe_targets
        weight_pos = torch.tensor(
            float(safety_pos_weight), device=pred.device, dtype=pred.dtype
        )
        bce = F.binary_cross_entropy_with_logits(
            -safe_logits, fail_target, reduction="none", pos_weight=weight_pos
        )
        safety = (bce.mean(dim=-1) * mask_float).sum() / mask_float.sum().clamp_min(1.0)
    if structure_weight > 0.0:
        if safety_weight > 0.0:
            nc = torch.sigmoid(pred[:, :, 1])
            dac = torch.sigmoid(pred[:, :, 2])
            ttc = torch.sigmoid(pred[:, :, 4])
            comfort = torch.sigmoid(pred[:, :, 5])
        else:
            nc = pred[:, :, 1].clamp(0.0, 1.0)
            dac = pred[:, :, 2].clamp(0.0, 1.0)
            ttc = pred[:, :, 4].clamp(0.0, 1.0)
            comfort = pred[:, :, 5].clamp(0.0, 1.0)
        ep = pred[:, :, 3].clamp(0.0, 1.0)
        structured = nc * dac * (5.0 * ep + 5.0 * ttc + 2.0 * comfort) / 12.0
        structure = (
            F.smooth_l1_loss(
                structured,
                targets[:, :, 0].nan_to_num(0.0),
                beta=0.05,
                reduction="none",
            )
            * mask_float
        ).sum() / mask_float.sum().clamp_min(1.0)
    total = (
        reg
        + 0.3 * aux
        + 0.5 * ranking
        + float(advantage_weight) * advantages
        + float(pairwise_weight) * pairwise
        + float(structure_weight) * structure
        + float(safety_weight) * safety
    )
    return total, {
        "loss": float(total.detach()),
        "reg": float(reg.detach()),
        "aux": float(aux.detach()),
        "ranking": float(ranking.detach()),
        "adv": float(advantages.detach()),
        "pair": float(pairwise.detach()),
        "struct": float(structure.detach()),
        "safety": float(safety.detach()),
    }


def model_forward(model, batch, device):
    slot_features = batch["slot_features"].to(device)
    context = batch["context"].to(device)
    valid = batch["slot_valid"].to(device)
    visual = batch.get("visual_tokens")
    if visual is not None:
        visual = visual.to(device)
    route_bev = batch.get("route_bev")
    if route_bev is not None:
        route_bev = route_bev.to(device)
    world = batch.get("world_tokens")
    if world is not None:
        world = world.to(device)
    pred = model(slot_features, context, valid, visual, route_bev, world)
    return pred, valid, batch["targets"].to(device)


def evaluate(model, loader, device, ranking_tau, loss_kwargs=None):
    loss_kwargs = dict(loss_kwargs or {})
    model.eval()
    totals: dict[str, float] = {}
    selected_pdms = []
    base_pdms = []
    oracle_pdms = []
    gate_values = []
    with torch.no_grad():
        for batch in loader:
            pred, valid, targets = model_forward(model, batch, device)
            loss, metrics = verifier_loss(
                pred, targets, valid, ranking_tau, **loss_kwargs
            )
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + v
            pdms = targets[:, :, 0]
            mask = valid & torch.isfinite(pdms)
            scores = pred[:, :, 0].masked_fill(~mask, -1e9)
            best = scores.argmax(dim=-1)
            sel = pdms.gather(1, best[:, None]).squeeze(1)
            base = pdms[:, -1]
            oracle = pdms.masked_fill(~mask, -1e9).max(dim=-1).values
            has_base = torch.isfinite(base)
            selected_pdms.append(sel[has_base].cpu().numpy())
            base_pdms.append(base[has_base].cpu().numpy())
            oracle_pdms.append(oracle[has_base].cpu().numpy())
            base_score = pred[:, -1, 0]
            for margin in GATE_MARGINS:
                gate = torch.where(
                    pred[:, :, 0].masked_fill(~mask, -1e9).max(dim=-1).values
                    > base_score + margin,
                    sel,
                    base,
                )
                gate_values.append(
                    (margin, gate[has_base].cpu().numpy())
                )
    model.train()
    sel = np.concatenate(selected_pdms) if selected_pdms else np.zeros(0)
    base = np.concatenate(base_pdms) if base_pdms else np.zeros(0)
    oracle = np.concatenate(oracle_pdms) if oracle_pdms else np.zeros(0)
    count = max(len(loader), 1)
    output = {k: v / count for k, v in totals.items()}
    output["selected_pdms"] = float(sel.mean()) if sel.size else 0.0
    output["baseline_pdms"] = float(base.mean()) if base.size else 0.0
    output["oracle_pdms"] = float(oracle.mean()) if oracle.size else 0.0
    if sel.size:
        delta = sel - base
        output["delta"] = float(delta.mean())
        output["wins"] = float((delta > 1e-9).mean())
        output["losses"] = float((delta < -1e-9).mean())
    for margin in GATE_MARGINS:
        values = [
            array
            for gate_margin, array in gate_values
            if gate_margin == margin and array.size
        ]
        merged = np.concatenate(values) if values else np.zeros(0)
        output[f"gate_{int(round(margin * 100)):02d}"] = (
            float(merged.mean()) if merged.size else 0.0
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--features", default="outputs/memflow/verifier_features_trainval.npz"
    )
    parser.add_argument("--out", default="outputs/memflow/pdm_verifier")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val_fraction", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--decoder_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ranking_tau", type=float, default=0.05)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--visual_tokens", default="")
    parser.add_argument("--route_bev", default="")
    parser.add_argument("--use_visual", type=int, default=0)
    parser.add_argument("--use_route_bev", type=int, default=0)
    parser.add_argument("--use_tavs", type=int, default=0)
    parser.add_argument("--use_world", type=int, default=0)
    parser.add_argument("--world_tokens", default="")
    parser.add_argument("--history_tokens", default="")
    parser.add_argument("--context_base_dim", type=int, default=0)
    parser.add_argument("--visual_token_dropout", type=float, default=0.15)
    parser.add_argument("--allowed_labels", default="")
    parser.add_argument("--pairwise_weight", type=float, default=0.0)
    parser.add_argument("--pairwise_scale", type=float, default=0.05)
    parser.add_argument("--advantage_weight", type=float, default=0.0)
    parser.add_argument("--structure_weight", type=float, default=0.0)
    parser.add_argument("--safety_weight", type=float, default=0.0)
    parser.add_argument("--safety_pos_weight", type=float, default=8.0)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "features",
        "out",
        "visual_tokens",
        "route_bev",
        "world_tokens",
        "history_tokens",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.join(REPO_ROOT, value))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    torch.set_num_threads(max(int(args.num_threads), 1))
    device = torch.device(args.device)
    payload = np.load(args.features, allow_pickle=True)
    tokens = [str(t) for t in payload["tokens"].tolist()]
    slot_features = payload["slot_features"]
    slot_dim = int(slot_features.shape[2])
    slot_count = int(slot_features.shape[1])
    records = load_packed_records("/tmp/memflow_packed")
    _, val_records = split_planner_records(records, float(args.val_fraction), int(args.seed))
    val_tokens = {str(r["token"]) for r in val_records}
    token_set = np.asarray([t in val_tokens for t in tokens], dtype=bool)
    has_label = np.isfinite(payload["targets"][:, :, 0]).any(axis=1)
    train_mask = (~token_set) & has_label
    val_mask = token_set & has_label
    train_rows = np.flatnonzero(train_mask)
    val_rows = np.flatnonzero(val_mask)
    train_visual, train_bev, train_world = load_scene_arrays(
        tokens,
        train_rows,
        use_visual=bool(args.use_visual),
        use_route_bev=bool(args.use_route_bev),
        use_world=bool(args.use_world),
        visual_path=args.visual_tokens,
        route_bev_path=args.route_bev,
        world_path=args.world_tokens,
    )
    val_visual, val_bev, val_world = load_scene_arrays(
        tokens,
        val_rows,
        use_visual=bool(args.use_visual),
        use_route_bev=bool(args.use_route_bev),
        use_world=bool(args.use_world),
        visual_path=args.visual_tokens,
        route_bev_path=args.route_bev,
        world_path=args.world_tokens,
    )
    def load_history_array(rows):
        if not args.history_tokens:
            return None
        payload = np.load(args.history_tokens, allow_pickle=True)
        history_tokens = [str(t) for t in payload["tokens"].tolist()]
        history_index = {t: i for i, t in enumerate(history_tokens)}
        values = np.asarray(payload["history_features"], dtype=np.float32)
        output = np.zeros((len(rows), values.shape[1]), dtype=np.float32)
        matched = 0
        for position, row in enumerate(rows):
            source = history_index.get(tokens[int(row)])
            if source is not None:
                output[position] = values[source]
                matched += 1
        log(f"loaded history {output.shape} matched={matched}/{len(rows)}")
        return output

    train_history = load_history_array(train_rows)
    val_history = load_history_array(val_rows)
    slot_mask = None
    if args.allowed_labels:
        allowed = {
            int(value)
            for value in str(args.allowed_labels).split(",")
            if value.strip()
        }
        slot_labels = np.asarray(payload["slot_labels"], dtype=np.int64)
        slot_mask = np.asarray(
            [int(label) in allowed for label in slot_labels], dtype=bool
        )
        log(f"allowed labels={sorted(allowed)} slot_mask={slot_mask.tolist()}")
    train_dataset = VerifierFeatureDataset(
        args.features,
        train_mask,
        int(args.context_base_dim),
        train_visual,
        train_bev,
        train_world,
        slot_mask,
        train_history,
    )
    val_dataset = VerifierFeatureDataset(
        args.features,
        val_mask,
        int(args.context_base_dim),
        val_visual,
        val_bev,
        val_world,
        slot_mask,
        val_history,
    )
    context_dim = int(train_dataset.context.shape[1])
    if train_history is not None:
        context_dim += int(train_history.shape[1])
    log(
        f"features={len(tokens)} train={len(train_dataset)} val={len(val_dataset)} "
        f"slot_dim={slot_dim} context_dim={context_dim} slots={slot_count} "
        f"use_visual={bool(args.use_visual)} use_route_bev={bool(args.use_route_bev)}"
    )
    loader_kwargs = {"num_workers": 0, "pin_memory": False}
    train_loader = DataLoader(
        train_dataset,
        batch_size=max(int(args.batch_size), 1),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(int(args.batch_size), 1),
        shuffle=False,
        **loader_kwargs,
    )
    visual_dim = int(train_visual.shape[2]) if train_visual is not None else 3072
    visual_tokens = int(train_visual.shape[1]) if train_visual is not None else 42
    bev_channels = int(train_bev.shape[1]) if train_bev is not None else 8
    bev_size = int(train_bev.shape[2]) if train_bev is not None else 32
    model = PDMVerifier(
        slot_dim=slot_dim,
        context_dim=context_dim,
        slot_count=slot_count,
        d_model=int(args.d_model),
        heads=int(args.heads),
        layers=int(args.layers),
        dropout=float(args.dropout),
        use_visual=bool(args.use_visual),
        visual_dim=visual_dim,
        visual_tokens=visual_tokens,
        use_route_bev=bool(args.use_route_bev),
        route_bev_channels=bev_channels,
        route_bev_size=bev_size,
        decoder_layers=int(args.decoder_layers),
        visual_token_dropout=float(args.visual_token_dropout),
        use_tavs=bool(args.use_tavs),
        use_world=bool(args.use_world),
    ).to(device)
    log(f"model params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    steps_per_epoch = max(
        math.ceil(len(train_dataset) / max(int(args.batch_size), 1)), 1
    )
    total_steps = max(int(args.epochs) * steps_per_epoch, 1)
    warmup_steps = max(int(args.warmup_steps), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(
            max(total_steps - warmup_steps, 1)
        )
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_score = -1e9
    history = []
    started = time.time()
    loss_kwargs = {
        "pairwise_weight": float(args.pairwise_weight),
        "pairwise_scale": float(args.pairwise_scale),
        "advantage_weight": float(args.advantage_weight),
        "structure_weight": float(args.structure_weight),
        "safety_weight": float(args.safety_weight),
        "safety_pos_weight": float(args.safety_pos_weight),
    }
    for epoch in range(int(args.epochs)):
        model.train()
        running: dict[str, float] = {}
        batches = 0
        for batch in train_loader:
            pred, valid, targets = model_forward(model, batch, device)
            loss, metrics = verifier_loss(
                pred, targets, valid, float(args.ranking_tau), **loss_kwargs
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value
            batches += 1
        val_metrics = evaluate(
            model, val_loader, device, float(args.ranking_tau), loss_kwargs
        )
        entry = {
            "epoch": epoch + 1,
            "train": {k: v / max(batches, 1) for k, v in running.items()},
            "val": val_metrics,
        }
        history.append(entry)
        log(
            f"epoch={epoch + 1}/{args.epochs} loss={entry['train']['loss']:.4f} "
            f"val_sel={val_metrics['selected_pdms']:.4f} "
            f"val_base={val_metrics['baseline_pdms']:.4f} "
            f"val_oracle={val_metrics['oracle_pdms']:.4f} "
            f"delta={val_metrics.get('delta', 0.0):.4f} "
            f"gate02={val_metrics.get('gate_02', 0.0):.4f} "
            f"gate05={val_metrics.get('gate_05', 0.0):.4f} "
            f"elapsed={time.time() - started:.0f}s"
        )
        if val_metrics["gate_02"] > best_score:
            best_score = val_metrics["gate_02"]
            torch.save(
                {
                    "model_class": "pdm_verifier",
                    "config": model.config(),
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                },
                os.path.join(args.out, "checkpoint_best.pt"),
            )
        torch.save(
            {
                "model_class": "pdm_verifier",
                "config": model.config(),
                "state_dict": model.state_dict(),
                "args": vars(args),
                "epoch": epoch + 1,
                "history": history,
            },
            os.path.join(args.out, "checkpoint_last.pt"),
        )
    save_json(
        os.path.join(args.out, "summary.json"),
        {
            "best_selected_pdms": best_score,
            "history": history,
            "elapsed": time.time() - started,
        },
        config=vars(args),
    )
    log(f"done best_val_score={best_score:.4f}")


if __name__ == "__main__":
    main()
