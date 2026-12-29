"""Train PRISM-Route: memory-conditioned safe-action router with PDM labels."""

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
from memwam.memflow.action.memory_dataset import reorder_rows
from memwam.memflow.action.prism_route import agent_safety_features
from memwam.memflow.action.safe_action_policy import (
    SafeActionPolicy,
    build_policy_features,
    build_policy_targets,
    extrapolate_policy_pose_torch,
    load_bev_risk_features,
    safe_action_policy_loss,
    select_beta_indices,
)
from memwam.memflow.action_utils import denormalize_action_poses
from memwam.memflow.data import load_packed_records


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


def load_agent_features(path: str, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
    payload = np.load(path, allow_pickle=True)
    names = [str(token) for token in payload["tokens"].tolist()]
    rows = reorder_rows(names, tokens)
    features = np.asarray(
        payload["agent_features"][rows], dtype=np.float32
    )
    mask = np.asarray(payload["agent_mask"][rows], dtype=bool)
    return features, mask


def load_memory_features(path: str, tokens: list[str]) -> np.ndarray:
    payload = np.load(path, allow_pickle=True)
    names = [str(token) for token in payload["tokens"].tolist()]
    rows = reorder_rows(names, tokens)
    return np.asarray(payload["features"][rows], dtype=np.float32)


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


def build_candidate_agent_risk(
    base_phys: torch.Tensor,
    agent_features: torch.Tensor,
    agent_mask: torch.Tensor,
    betas: torch.Tensor,
) -> torch.Tensor:
    candidates = candidate_pose_tensor(base_phys, betas)
    outputs = []
    for index in range(int(betas.numel())):
        outputs.append(
            agent_safety_features(
                candidates[:, index], agent_features, agent_mask
            )
        )
    return torch.stack(outputs, dim=1)


def load_router_dataset(args) -> dict:
    records = load_packed_records(args.packed_cache)
    packed_tokens = [str(record["token"]) for record in records]
    baseline_payload = np.load(args.baseline, allow_pickle=True)
    baseline_tokens = [
        str(token) for token in baseline_payload["tokens"].tolist()
    ]
    baseline_map = {
        token: index for index, token in enumerate(baseline_tokens)
    }
    baseline_norm = np.asarray(
        baseline_payload["baseline_norm"], dtype=np.float32
    )
    label_payload = np.load(args.pdm_labels, allow_pickle=True)
    label_tokens = [str(token) for token in label_payload["tokens"].tolist()]
    label_map = {token: index for index, token in enumerate(label_tokens)}
    slot_labels = [
        int(value) for value in label_payload["slot_labels"].tolist()
    ]
    base_column = slot_labels.index(-1)
    betas_tuple = parse_betas(args.candidate_betas)
    candidate_columns = tuple(
        slot_labels.index(-2 - index)
        for index in range(len(betas_tuple) - 1)
    )
    matched_rows = []
    baseline_rows = []
    label_rows = []
    matched_tokens = []
    for packed_index, token in enumerate(packed_tokens):
        if token not in baseline_map or token not in label_map:
            continue
        label_row = label_map[token]
        required = (base_column,) + candidate_columns
        if not all(
            np.isfinite(
                float(label_payload["pdms"][label_row, column])
            )
            for column in required
        ):
            continue
        matched_rows.append(packed_index)
        baseline_rows.append(baseline_map[token])
        label_rows.append(label_row)
        matched_tokens.append(token)
    matched_rows_array = np.asarray(matched_rows, dtype=np.int64)
    baseline_rows_array = np.asarray(baseline_rows, dtype=np.int64)
    label_rows_array = np.asarray(label_rows, dtype=np.int64)
    packed_dir = os.path.abspath(args.packed_cache)
    proprio = np.asarray(
        np.load(os.path.join(packed_dir, "proprio.npy"), mmap_mode="r")
    )[matched_rows_array].astype(np.float32)
    context = np.asarray(
        np.load(os.path.join(packed_dir, "context.npy"), mmap_mode="r")
    )[matched_rows_array].astype(np.float32)
    quality = np.asarray(
        np.load(
            os.path.join(packed_dir, "action_quality.npy"), mmap_mode="r"
        )
    )[matched_rows_array].astype(np.float32)
    target_norm = np.asarray(
        np.load(os.path.join(packed_dir, "action_target.npy"), mmap_mode="r")
    )[matched_rows_array].astype(np.float32)
    candidate_payload = np.load(args.candidates, allow_pickle=True)
    if "tokens" in candidate_payload.files:
        candidate_tokens = [
            str(token) for token in candidate_payload["tokens"].tolist()
        ]
        candidate_rows = reorder_rows(candidate_tokens, packed_tokens)
        query_history = np.asarray(
            candidate_payload["query_history"], dtype=np.float32
        )[candidate_rows[matched_rows_array]]
    else:
        query_history = np.asarray(
            candidate_payload["query_history"], dtype=np.float32
        )[matched_rows_array]
    base_norm = baseline_norm[baseline_rows_array].astype(np.float32)
    policy_features = build_policy_features(
        proprio, context, quality, base_norm, query_history
    )
    base_phys = denormalize_action_poses(base_norm).astype(np.float32)
    target_phys = denormalize_action_poses(target_norm).astype(np.float32)
    label_arrays = {
        key: np.asarray(label_payload[key], dtype=np.float32)[
            label_rows_array
        ]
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
    val_mask = np.load(args.val_mask).astype(bool)
    val_flags = val_mask[matched_rows_array]
    bev_risk = load_bev_risk_features(args.bev_risk, matched_tokens)
    memory_features = load_memory_features(
        args.memory_features, matched_tokens
    )
    agent_features, agent_mask = load_agent_features(
        args.agent_tokens, matched_tokens
    )
    log(
        f"matched={len(matched_rows_array)} "
        f"policy_dim={policy_features.shape[1]} "
        f"memory_dim={memory_features.shape[1]} "
        f"bev_dim={bev_risk.shape[-1]}"
    )
    return {
        "tokens": matched_tokens,
        "policy_features": policy_features,
        "memory_features": memory_features,
        "bev_risk": bev_risk,
        "agent_features": agent_features,
        "agent_mask": agent_mask,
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
        "betas": betas_tuple,
    }


def evaluate_cached_selection(
    data: dict,
    rows: np.ndarray,
    chosen: np.ndarray,
) -> dict[str, float]:
    base_column = int(data["base_column"])
    columns = [base_column] + list(data["candidate_columns"])
    selected = np.asarray(
        [columns[int(index)] for index in chosen], dtype=np.int64
    )
    base_pdms = data["pdms"][rows, base_column]
    new_pdms = data["pdms"][rows, selected]
    delta = new_pdms - base_pdms
    result = {
        "pdms_delta": float(np.mean(delta)),
        "pdms_se": float(np.std(delta, ddof=1) / np.sqrt(len(delta)))
        if len(delta) > 1
        else 0.0,
        "pdms_wins": int((delta > 1e-9).sum()),
        "pdms_losses": int((delta < -1e-9).sum()),
        "applied": int((chosen != 0).sum()),
        "base_pdms": float(np.mean(base_pdms)),
        "new_pdms": float(np.mean(new_pdms)),
    }
    for key in ("nc", "dac", "ep", "ttc"):
        differences = (
            data[key][rows, selected] - data[key][rows, base_column]
        )
        result[f"{key}_delta"] = float(np.mean(differences))
        result[f"{key}_degrade"] = int((differences < -1e-9).sum())
    return result


def grid_evaluate(
    data: dict,
    rows: np.ndarray,
    utility: np.ndarray,
    risk_logits: np.ndarray,
    betas: np.ndarray,
    args,
) -> tuple[dict, dict | None]:
    risk_weights = [
        float(item)
        for item in str(args.grid_risk_weights).split(",")
        if item.strip()
    ]
    margins = [
        float(item)
        for item in str(args.grid_margins).split(",")
        if item.strip()
    ]
    max_risks = [
        float(item)
        for item in str(args.grid_max_risks).split(",")
        if item.strip()
    ]
    max_betas = [
        float(item)
        for item in str(args.grid_max_betas).split(",")
        if item.strip()
    ]
    best = None
    default_metrics = None
    for risk_weight in risk_weights:
        for margin in margins:
            for max_risk in max_risks:
                for max_beta in max_betas:
                    chosen = select_beta_indices(
                        utility,
                        risk_logits,
                        betas,
                        risk_weight=risk_weight,
                        margin=margin,
                        max_risk=max_risk,
                        max_beta=max_beta,
                    )
                    metrics = evaluate_cached_selection(
                        data, rows, chosen
                    )
                    if default_metrics is None and (
                        abs(risk_weight - 0.01) < 1e-9
                        and abs(margin - 0.01) < 1e-9
                        and abs(max_risk - 0.1) < 1e-9
                        and abs(max_beta - 0.3) < 1e-9
                    ):
                        default_metrics = dict(metrics)
                    if int(metrics["applied"]) < int(args.min_applied):
                        continue
                    if (
                        metrics["nc_degrade"] > int(args.max_safety_losses)
                        or metrics["dac_degrade"] > int(args.max_safety_losses)
                        or metrics["ttc_degrade"] > int(args.max_safety_losses)
                    ):
                        continue
                    candidate = {
                        **metrics,
                        "risk_select_weight": risk_weight,
                        "select_margin": margin,
                        "select_max_risk": max_risk,
                        "max_beta": max_beta,
                    }
                    if best is None or candidate["pdms_delta"] > best["pdms_delta"]:
                        best = candidate
    return default_metrics or {}, best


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
                lateral_weight=0.0,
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
        if optimizer is not None and int(args.log_every) > 0 and (
            steps % int(args.log_every) == 0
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
    parser.add_argument(
        "--packed_cache", default="outputs/memflow/packed_cache"
    )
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
    parser.add_argument(
        "--bev_risk",
        default="outputs/memflow/safe_action_policy/bev_risk_trainval.npz",
    )
    parser.add_argument(
        "--memory_features",
        default="outputs/memflow/prism_flow/memory_features_trainval.npz",
    )
    parser.add_argument(
        "--agent_tokens",
        default="outputs/memflow/himeflow/agent_trainval.npz",
    )
    parser.add_argument("--out", default="outputs/memflow/prism_route")
    parser.add_argument("--use_memory", type=int, default=1)
    parser.add_argument("--use_agent_risk", type=int, default=1)
    parser.add_argument("--memory_scale", type=float, default=1.0)
    parser.add_argument("--candidate_betas", default="0.0,0.15,0.30,0.50")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--bev_hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--utility_weight", type=float, default=1.0)
    parser.add_argument("--risk_weight", type=float, default=1.0)
    parser.add_argument("--positive_weight", type=float, default=5.0)
    parser.add_argument(
        "--grid_risk_weights",
        default="0.005,0.01,0.02,0.05,0.1,0.2,0.5,1.0",
    )
    parser.add_argument(
        "--grid_margins", default="0.0,0.005,0.01,0.02"
    )
    parser.add_argument(
        "--grid_max_risks", default="0.02,0.05,0.1,0.2,0.5,1.0"
    )
    parser.add_argument("--grid_max_betas", default="0.15,0.30")
    parser.add_argument("--min_applied", type=int, default=20)
    parser.add_argument("--max_safety_losses", type=int, default=0)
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
        "bev_risk",
        "memory_features",
        "agent_tokens",
        "out",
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
    data = load_router_dataset(args)
    val_flags = np.asarray(data["val_flags"], dtype=bool)
    train_rows = np.flatnonzero(~val_flags)
    val_rows = np.flatnonzero(val_flags)
    memory_mean = None
    memory_std = None
    if bool(int(args.use_memory)):
        raw_memory = data["memory_features"]
        memory_mean = raw_memory[train_rows].mean(axis=0).astype(np.float32)
        memory_std = (
            raw_memory[train_rows].std(axis=0).astype(np.float32)
            + 1e-4
        )
        normalized_memory = (
            (raw_memory - memory_mean[None, :]) / memory_std[None, :]
        ).astype(np.float32)
        features = np.concatenate(
            [
                data["policy_features"],
                normalized_memory * float(args.memory_scale),
            ],
            axis=-1,
        ).astype(np.float32)
    else:
        features = np.asarray(data["policy_features"], dtype=np.float32)
    base_phys_tensor = torch.from_numpy(data["base_phys"]).to(device)
    betas = torch.tensor(
        data["betas"], device=device, dtype=torch.float32
    )
    bev_risk_tensor = torch.from_numpy(data["bev_risk"]).to(device)
    agent_features = torch.from_numpy(data["agent_features"]).to(device)
    agent_mask = torch.from_numpy(data["agent_mask"]).to(device)
    if bool(int(args.use_agent_risk)):
        agent_risk = build_candidate_agent_risk(
            base_phys_tensor, agent_features, agent_mask, betas
        )
        risk_features = torch.cat(
            [bev_risk_tensor, agent_risk], dim=-1
        )
    else:
        risk_features = bev_risk_tensor
    device_arrays = {
        "features": torch.from_numpy(features).to(device),
        "bev_risk": risk_features,
        "base_phys": base_phys_tensor,
        "target_phys": torch.from_numpy(data["target_phys"]).to(device),
        "utility_target": torch.from_numpy(
            data["utility_target"]
        ).to(device),
        "unsafe_target": torch.from_numpy(
            data["unsafe_target"]
        ).to(device),
        "sample_weight": torch.from_numpy(data["sample_weight"]).to(device),
    }
    model = SafeActionPolicy(
        input_dim=int(features.shape[1]),
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
        candidate_betas=data["betas"],
        max_lateral=0.08,
        max_yaw=0.012,
        bev_dim=int(risk_features.shape[-1]),
        bev_hidden=int(args.bev_hidden),
    ).to(device)
    log(
        f"train={len(train_rows)} val={len(val_rows)} "
        f"features={features.shape[1]} risk={risk_features.shape[-1]} "
        f"params={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs), 1)
    )
    history = []
    best_epoch = 0
    best_val: dict | None = None
    best_path = os.path.join(args.out, "checkpoint_best.pt")
    betas_np = np.asarray(data["betas"], dtype=np.float32)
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
            train_index = torch.from_numpy(
                train_rows[: min(len(train_rows), 4096)].astype(np.int64)
            ).to(device)
            train_outputs = model(
                device_arrays["features"][train_index],
                bev_risk=device_arrays["bev_risk"][train_index],
            )
        default_metrics, best_grid = grid_evaluate(
            data, val_rows, utility, risk_logits, betas_np, args
        )
        train_chosen = select_beta_indices(
            train_outputs["utility"].cpu().numpy(),
            train_outputs["risk_logits"].cpu().numpy(),
            betas_np,
            risk_weight=0.01,
            margin=0.01,
            max_risk=0.1,
            max_beta=0.3,
        )
        train_metrics["applied_fraction"] = float(
            (train_chosen != 0).mean()
        )
        entry = {
            "epoch": epoch,
            "train": train_metrics,
            "val_default": default_metrics,
            "val_best_grid": best_grid,
            "elapsed": round(time.time() - epoch_started, 1),
        }
        history.append(entry)
        if best_grid is not None:
            log(
                f"epoch={epoch}/{args.epochs} "
                f"loss={train_metrics.get('loss', 0):.5f} "
                f"val_best_delta={best_grid['pdms_delta']:+.5f} "
                f"wins={best_grid['pdms_wins']} "
                f"losses={best_grid['pdms_losses']} "
                f"applied={best_grid['applied']}/{len(val_rows)} "
                f"risk_w={best_grid['risk_select_weight']} "
                f"margin={best_grid['select_margin']} "
                f"max_risk={best_grid['select_max_risk']} "
                f"max_beta={best_grid['max_beta']} "
                f"elapsed={time.time() - epoch_started:.1f}s"
            )
            if best_val is None or best_grid["pdms_delta"] > best_val["pdms_delta"]:
                best_epoch = epoch
                best_val = dict(best_grid)
                torch.save(
                    {
                        "model_config": model.config_dict(),
                        "state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_metrics": best_val,
                        "selection": {
                            "risk_select_weight": best_grid[
                                "risk_select_weight"
                            ],
                            "select_margin": best_grid["select_margin"],
                            "select_max_risk": best_grid["select_max_risk"],
                            "max_beta": best_grid["max_beta"],
                        },
                        "memory_mean": memory_mean,
                        "memory_std": memory_std,
                        "use_memory": int(args.use_memory),
                        "use_agent_risk": int(args.use_agent_risk),
                        "memory_scale": float(args.memory_scale),
                        "candidate_betas": list(data["betas"]),
                        "prism_config": vars(args),
                    },
                    best_path,
                )
        else:
            log(
                f"epoch={epoch}/{args.epochs} "
                f"loss={train_metrics.get('loss', 0):.5f} "
                f"no_feasible_grid applied_default="
                f"{default_metrics.get('applied', 0)} "
                f"delta_default={default_metrics.get('pdms_delta', 0):+.5f}"
            )
        if int(args.limit_batches) > 0:
            break
    summary = {
        "best_epoch": best_epoch,
        "best_val": best_val,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "model_config": model.config_dict(),
        "params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "elapsed": round(time.time() - started, 1),
        "use_memory": int(args.use_memory),
        "use_agent_risk": int(args.use_agent_risk),
        "memory_scale": float(args.memory_scale),
    }
    save_json(
        os.path.join(args.out, "summary.json"),
        summary,
        config=vars(args),
    )
    best_delta = 0.0 if best_val is None else float(best_val["pdms_delta"])
    log(f"done best_epoch={best_epoch} best_val_delta={best_delta:+.5f}")


if __name__ == "__main__":
    main()
