"""Train the safety-constrained low-dimensional action residual policy."""

from __future__ import annotations

import argparse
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

from memwam.experiments.config import apply_defaults
from memwam.experiments.provenance import save_json
from memwam.memflow.action_utils import denormalize_action_poses
from memwam.memflow.data import load_packed_records
from memwam.memflow.action.safe_action_policy import (
    SafeActionPolicy,
    build_policy_features,
    build_policy_targets,
    extrapolate_policy_pose_torch,
    load_bev_risk_features,
    safe_action_policy_loss,
    select_beta_indices,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def parse_betas(text: str) -> tuple[float, ...]:
    values = tuple(float(item) for item in str(text).split(",") if item.strip())
    if not values or values[0] != 0.0:
        raise ValueError("candidate_betas must start with 0.0")
    return values


def load_policy_dataset(args) -> dict[str, object]:
    records = load_packed_records(args.packed_cache)
    packed_tokens = [str(record["token"]) for record in records]
    packed_logs = [str(record["log"]) for record in records]
    baseline_payload = np.load(args.baseline, allow_pickle=True)
    baseline_tokens = [
        str(token) for token in baseline_payload["tokens"].tolist()
    ]
    baseline_map = {token: index for index, token in enumerate(baseline_tokens)}
    baseline_norm = np.asarray(
        baseline_payload["baseline_norm"], dtype=np.float32
    )

    label_payload = np.load(args.pdm_labels, allow_pickle=True)
    label_tokens = [str(token) for token in label_payload["tokens"].tolist()]
    label_map = {token: index for index, token in enumerate(label_tokens)}
    slot_labels = [int(value) for value in label_payload["slot_labels"].tolist()]
    base_column = slot_labels.index(-1)
    candidate_columns = tuple(
        slot_labels.index(-2 - index)
        for index in range(len(parse_betas(args.candidate_betas)) - 1)
    )

    matched_rows = []
    baseline_rows = []
    label_rows = []
    for packed_index, token in enumerate(packed_tokens):
        if token not in baseline_map or token not in label_map:
            continue
        label_row = label_map[token]
        required_columns = (base_column,) + candidate_columns
        if not all(
            np.isfinite(
                float(
                    label_payload["pdms"][label_row, column]
                )
            )
            for column in required_columns
        ):
            continue
        matched_rows.append(packed_index)
        baseline_rows.append(baseline_map[token])
        label_rows.append(label_row)
    matched_rows_array = np.asarray(matched_rows, dtype=np.int64)
    baseline_rows_array = np.asarray(baseline_rows, dtype=np.int64)
    label_rows_array = np.asarray(label_rows, dtype=np.int64)
    log(
        f"matched trainval rows={len(matched_rows_array)} "
        f"missing baseline={len(packed_tokens) - len(matched_rows_array)}"
    )

    packed_dir = os.path.abspath(args.packed_cache)
    proprio = np.asarray(
        np.load(os.path.join(packed_dir, "proprio.npy"), mmap_mode="r")
    )[matched_rows_array].astype(np.float32)
    context = np.asarray(
        np.load(os.path.join(packed_dir, "context.npy"), mmap_mode="r")
    )[matched_rows_array].astype(np.float32)
    quality = np.asarray(
        np.load(os.path.join(packed_dir, "action_quality.npy"), mmap_mode="r")
    )[matched_rows_array].astype(np.float32)
    prior_weights = np.asarray(
        np.load(
            os.path.join(packed_dir, "action_prior_weights.npy"), mmap_mode="r"
        )
    )[matched_rows_array].astype(np.float32)
    target_norm = np.asarray(
        np.load(os.path.join(packed_dir, "action_target.npy"), mmap_mode="r")
    )[matched_rows_array].astype(np.float32)
    candidate_payload = np.load(args.candidates, allow_pickle=True)
    query_history = np.asarray(
        candidate_payload["query_history"], dtype=np.float32
    )[matched_rows_array]
    base_norm = baseline_norm[baseline_rows_array].astype(np.float32)
    features = build_policy_features(
        proprio,
        context,
        quality,
        base_norm,
        query_history,
    )
    base_phys = denormalize_action_poses(base_norm).astype(np.float32)
    target_phys = denormalize_action_poses(target_norm).astype(np.float32)

    label_arrays = {
        key: np.asarray(label_payload[key], dtype=np.float32)[label_rows_array]
        for key in ("pdms", "nc", "dac", "ep", "ttc", "comfort")
    }
    targets = build_policy_targets(
        label_arrays,
        base_col=base_column,
        candidate_cols=candidate_columns,
    )
    utility_target = targets["utility"]
    unsafe_target = targets["unsafe"]
    sample_weight = np.ones(len(matched_rows_array), dtype=np.float32)
    hard = np.any(unsafe_target[:, 1:] > 0.5, axis=1) | np.any(
        utility_target[:, 1:] < -0.05, axis=1
    )
    sample_weight[hard] = 3.0
    log(
        f"hard-negative rows={int(hard.sum())} "
        f"unsafe candidate rate={float(unsafe_target[:, 1:].mean()):.4f}"
    )

    val_mask = np.load(args.val_mask).astype(bool)
    val_flags = val_mask[matched_rows_array]
    matched_tokens = [packed_tokens[index] for index in matched_rows_array]
    bev_risk = load_bev_risk_features(args.bev_risk, matched_tokens)
    log(
        f"train rows={int((~val_flags).sum())} "
        f"val rows={int(val_flags.sum())} "
        f"bev_risk={bev_risk.shape}"
    )
    return {
        "tokens": matched_tokens,
        "logs": [packed_logs[index] for index in matched_rows_array],
        "features": features,
        "bev_risk": bev_risk,
        "base_norm": base_norm,
        "base_phys": base_phys,
        "target_phys": target_phys,
        "utility_target": utility_target,
        "unsafe_target": unsafe_target,
        "sample_weight": sample_weight,
        "pdms": label_arrays["pdms"],
        "nc": label_arrays["nc"],
        "dac": label_arrays["dac"],
        "ep": label_arrays["ep"],
        "ttc": label_arrays["ttc"],
        "comfort": label_arrays["comfort"],
        "base_column": base_column,
        "candidate_columns": candidate_columns,
        "val_flags": val_flags,
    }


def candidate_pose_tensor(
    base_phys: torch.Tensor, betas: torch.Tensor
) -> torch.Tensor:
    poses = []
    for index in range(int(betas.numel())):
        beta = torch.full(
            (base_phys.shape[0],),
            float(betas[index]),
            device=base_phys.device,
            dtype=base_phys.dtype,
        )
        poses.append(extrapolate_policy_pose_torch(base_phys, beta))
    return torch.stack(poses, dim=1)


def evaluate_cached_selection(
    data: dict[str, object],
    rows: np.ndarray,
    chosen: np.ndarray,
    betas: np.ndarray,
) -> dict[str, float]:
    base_column = int(data["base_column"])
    candidate_columns = data["candidate_columns"]
    columns = [base_column] + list(candidate_columns)
    selected_columns = np.asarray(
        [columns[int(index)] for index in chosen], dtype=np.int64
    )
    result = {}
    base_pdms = data["pdms"][rows, base_column]
    new_pdms = data["pdms"][rows, selected_columns]
    delta = new_pdms - base_pdms
    result["pdms_delta"] = float(np.mean(delta))
    result["pdms_se"] = (
        float(np.std(delta, ddof=1) / np.sqrt(len(delta)))
        if len(delta) > 1
        else 0.0
    )
    result["pdms_wins"] = int((delta > 1e-9).sum())
    result["pdms_losses"] = int((delta < -1e-9).sum())
    result["applied"] = int((chosen != 0).sum())
    for key in ("nc", "dac", "ep", "ttc"):
        differences = data[key][rows, selected_columns] - data[key][rows, base_column]
        result[f"{key}_delta"] = float(np.mean(differences))
        result[f"{key}_degrade"] = int((differences < -1e-9).sum())
    result["base_pdms"] = float(np.mean(base_pdms))
    result["new_pdms"] = float(np.mean(new_pdms))
    del betas
    return result


def run_epoch(
    model: SafeActionPolicy,
    arrays: dict[str, torch.Tensor],
    rows: np.ndarray,
    args,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    betas: torch.Tensor,
    epoch: int,
) -> dict[str, float]:
    model.train(optimizer is not None)
    indices = np.arange(len(rows))
    if optimizer is not None:
        rng = np.random.default_rng(int(args.seed) + int(epoch))
        rng.shuffle(indices)
    totals: dict[str, float] = {}
    count = 0
    steps = 0
    batch_size = int(args.batch_size)
    for offset in range(0, len(indices), batch_size):
        row_batch = rows[indices[offset : offset + batch_size]]
        if len(row_batch) == 0:
            continue
        index = torch.from_numpy(row_batch.astype(np.int64)).to(device)
        features = arrays["features"][index]
        bev_risk = arrays["bev_risk"][index]
        base_phys = arrays["base_phys"][index]
        target_phys = arrays["target_phys"][index]
        utility_target = arrays["utility_target"][index]
        unsafe_target = arrays["unsafe_target"][index]
        sample_weight = arrays["sample_weight"][index]
        candidate_phys = candidate_pose_tensor(base_phys, betas)
        with torch.set_grad_enabled(optimizer is not None):
            outputs = model(features, bev_risk=bev_risk)
            loss, metrics = safe_action_policy_loss(
                outputs,
                target_utility=utility_target,
                target_unsafe=unsafe_target,
                sample_weight=sample_weight,
                base_phys=base_phys,
                target_phys=target_phys,
                candidate_phys=candidate_phys,
                utility_weight=float(args.utility_weight),
                risk_weight=float(args.risk_weight),
                lateral_weight=float(args.lateral_weight),
                positive_weight=float(args.positive_weight),
            )
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(args.grad_clip)
            )
            optimizer.step()
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value)
        count += 1
        steps += 1
        if optimizer is not None and (
            steps % int(args.log_every) == 0 or int(args.log_every) <= 0
        ):
            log(
                f"step={steps} loss={totals['loss'] / count:.5f} "
                f"utility={totals.get('utility_loss', 0.0) / count:.5f} "
                f"risk={totals.get('risk_loss', 0.0) / count:.5f}"
            )
        if int(args.limit_batches) > 0 and steps >= int(args.limit_batches):
            break
    return {name: value / max(count, 1) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--packed_cache", default="outputs/memflow/packed_cache")
    parser.add_argument(
        "--pdm_labels", default="outputs/memflow/pdm_labels_trainval_v3.npz"
    )
    parser.add_argument(
        "--baseline",
        default="outputs/injection/action_refiner/trainval_baseline_norm.npz",
    )
    parser.add_argument(
        "--candidates",
        default="outputs/memflow/memory_prior_decoder/trainval_candidates.npz",
    )
    parser.add_argument(
        "--val_mask", default="outputs/memflow/pattern_memory_mvp/val_mask.npy"
    )
    parser.add_argument("--out", default="outputs/memflow/safe_action_policy")
    parser.add_argument(
        "--bev_risk",
        default="outputs/memflow/safe_action_policy/bev_risk_trainval.npz",
    )
    parser.add_argument("--candidate_betas", default="0.0,0.15,0.30,0.50")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--bev_hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_lateral", type=float, default=0.08)
    parser.add_argument("--max_yaw", type=float, default=0.012)
    parser.add_argument("--utility_weight", type=float, default=1.0)
    parser.add_argument("--risk_weight", type=float, default=1.0)
    parser.add_argument("--lateral_weight", type=float, default=0.05)
    parser.add_argument("--positive_weight", type=float, default=5.0)
    parser.add_argument("--risk_select_weight", type=float, default=1.0)
    parser.add_argument("--select_margin", type=float, default=0.0)
    parser.add_argument("--select_max_risk", type=float, default=1.0)
    parser.add_argument("--max_beta", type=float, default=0.30)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit_batches", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=20)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "packed_cache",
        "pdm_labels",
        "baseline",
        "candidates",
        "val_mask",
        "out",
        "bev_risk",
    ):
        setattr(args, name, resolve(getattr(args, name)))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    started = time.time()
    betas_tuple = parse_betas(args.candidate_betas)
    data = load_policy_dataset(args)
    val_flags = np.asarray(data["val_flags"], dtype=bool)
    train_rows = np.flatnonzero(~val_flags)
    val_rows = np.flatnonzero(val_flags)
    device_arrays = {
        key: torch.from_numpy(
            np.ascontiguousarray(data[key], dtype=np.float32)
        ).to(device)
        for key in (
            "features",
            "bev_risk",
            "base_phys",
            "target_phys",
            "utility_target",
            "unsafe_target",
            "sample_weight",
        )
    }
    betas = torch.tensor(betas_tuple, device=device, dtype=torch.float32)
    model = SafeActionPolicy(
        input_dim=int(device_arrays["features"].shape[1]),
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
        candidate_betas=betas_tuple,
        max_lateral=float(args.max_lateral),
        max_yaw=float(args.max_yaw),
        bev_dim=int(device_arrays["bev_risk"].shape[-1]),
        bev_hidden=int(args.bev_hidden),
    ).to(device)
    log(f"model params={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )
    history = []
    best_delta = -float("inf")
    best_epoch = 0
    best_val: dict[str, float] = {}
    best_path = os.path.join(args.out, "checkpoint_best.pt")
    for epoch in range(1, int(args.epochs) + 1):
        epoch_started = time.time()
        train_metrics = run_epoch(
            model,
            device_arrays,
            train_rows,
            args,
            device,
            optimizer,
            betas,
            epoch,
        )
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_index = torch.from_numpy(val_rows.astype(np.int64)).to(device)
            outputs = model(
                device_arrays["features"][val_index],
                bev_risk=device_arrays["bev_risk"][val_index],
            )
            utility = outputs["utility"].cpu().numpy()
            risk_logits = outputs["risk_logits"].cpu().numpy()
        chosen = select_beta_indices(
            utility,
            risk_logits,
            np.asarray(betas_tuple, dtype=np.float32),
            risk_weight=float(args.risk_select_weight),
            margin=float(args.select_margin),
            max_risk=float(args.select_max_risk),
            max_beta=float(args.max_beta),
        )
        val_metrics = evaluate_cached_selection(
            data,
            val_rows,
            chosen,
            np.asarray(betas_tuple, dtype=np.float32),
        )
        history.append(
            {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        )
        log(
            f"epoch={epoch}/{args.epochs} "
            f"loss={train_metrics.get('loss', 0):.5f} "
            f"val_pdms_delta={val_metrics['pdms_delta']:+.5f} "
            f"wins={val_metrics['pdms_wins']} losses={val_metrics['pdms_losses']} "
            f"ttc_deg={val_metrics['ttc_degrade']} dac_deg={val_metrics['dac_degrade']} "
            f"applied={val_metrics['applied']}/{len(val_rows)} "
            f"elapsed={time.time() - epoch_started:.1f}s"
        )
        if val_metrics["pdms_delta"] > best_delta:
            best_delta = val_metrics["pdms_delta"]
            best_epoch = epoch
            best_val = dict(val_metrics)
            torch.save(
                {
                    "model_config": model.config_dict(),
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": best_val,
                },
                best_path,
            )
        if int(args.limit_batches) > 0:
            break
    summary = {
        "best_epoch": best_epoch,
        "best_val": best_val,
        "best_val_pdms_delta": best_delta,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "model_config": model.config_dict(),
        "params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "elapsed": round(time.time() - started, 1),
    }
    save_json(os.path.join(args.out, "summary.json"), summary, config=vars(args))
    log(
        f"done best_epoch={best_epoch} "
        f"val_pdms_delta={best_delta:+.5f} "
        f"wins={best_val.get('pdms_wins', 0)} "
        f"losses={best_val.get('pdms_losses', 0)}"
    )


if __name__ == "__main__":
    main()
