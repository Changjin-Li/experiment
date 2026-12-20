"""Launch joint policy-memory FlowGRPO continuation from the A2 checkpoint.

Warm-starts a new LoRA run from the read-only A2 safety-gate weights.  The
memory refiner and geometric guard are applied to rollout actions before the
A2 risk-sensitive PDM reward, so the policy is optimized with memory correction
inside the rollout/reward loop.  Outputs go to a fresh directory.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.experiments.config import apply_defaults
from memwam.paths import (
    NAVSIM_DATA_ROOT,
    NAVSIM_METRIC_CACHE,
    SIMWAM_ASSETS,
    SIMWAM_CHECKPOINT,
    SIMWAM_ROOT,
)
from memwam.rl.run_grpo import (
    build_overrides,
    configure_environment,
    ensure_metric_cache_index,
    log,
)
from memwam.rl.safety_reward import SafetyConstrainedPDMReward
from memwam_test.joint_memory_rl.memory_reward import MemoryConditionedPDMReward


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--simwam-root", default=SIMWAM_ROOT)
    parser.add_argument("--assets", default=SIMWAM_ASSETS)
    parser.add_argument("--metric-cache", default=NAVSIM_METRIC_CACHE)
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument(
        "--filter", default="outputs/dcrm_test/rl_data/hard_subset_filter.yaml"
    )
    parser.add_argument(
        "--out", default="outputs/memwam_test/rl_runs/joint_memory_rl"
    )
    parser.add_argument(
        "--safety-log",
        default="outputs/memwam_test/rl_runs/joint_memory_rl/safety_lagrangian.csv",
    )
    parser.add_argument(
        "--memory-log",
        default="outputs/memwam_test/rl_runs/joint_memory_rl/joint_memory.csv",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--lr-warmup-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--save-every", type=int, default=1500)
    parser.add_argument("--eval-every", type=int, default=1500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--kl-beta", type=float, default=20.0)
    parser.add_argument("--reward-name", default="pdm")
    parser.add_argument("--reward-progress-weight", type=float, default=5.0)
    parser.add_argument("--reward-ttc-weight", type=float, default=5.0)
    parser.add_argument("--reward-comfortable-weight", type=float, default=2.0)
    parser.add_argument("--eval-enabled", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--resume", default="")
    parser.add_argument("--submetric-adv", type=int, default=0)
    parser.add_argument("--submetric-nc-weight", type=float, default=1.5)
    parser.add_argument("--submetric-dac-weight", type=float, default=1.0)
    parser.add_argument("--submetric-ep-weight", type=float, default=0.25)
    parser.add_argument("--submetric-ttc-weight", type=float, default=0.75)
    parser.add_argument("--submetric-comfort-weight", type=float, default=0.25)
    parser.add_argument("--nc-cost-weight", type=float, default=1.0)
    parser.add_argument("--dac-cost-weight", type=float, default=1.0)
    parser.add_argument("--ttc-cost-weight", type=float, default=1.0)
    parser.add_argument("--comfort-cost-weight", type=float, default=0.0)
    parser.add_argument("--lambda-init", type=float, default=1.5)
    parser.add_argument("--lambda-lr", type=float, default=0.25)
    parser.add_argument("--lambda-max", type=float, default=1.5)
    parser.add_argument("--cost-reduction", type=float, default=0.15)
    parser.add_argument("--ema-beta", type=float, default=0.98)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--shaping", default="multiplicative")
    parser.add_argument(
        "--memory-features",
        default="outputs/memwam_test/joint_memory_rl/rl_memory_features.npz",
    )
    parser.add_argument(
        "--memory-refiner-dir",
        default="outputs/memwam_test/memory_policy_gate/a2_refiner",
    )
    parser.add_argument("--memory-blend", type=float, default=0.75)
    parser.add_argument("--memory-logvar-gate", type=int, default=1)
    parser.add_argument("--memory-logvar-gate-scale", type=float, default=0.5)
    parser.add_argument("--memory-max-abs-dy", type=float, default=0.075)
    parser.add_argument("--memory-min-path-delta", type=float, default=-0.1)
    parser.add_argument("--memory-use-guard", type=int, default=1)
    parser.add_argument("--memory-log-every", type=int, default=10)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    for name in (
        "data_root",
        "simwam_root",
        "assets",
        "metric_cache",
        "checkpoint",
        "filter",
        "out",
        "memory_features",
        "memory_refiner_dir",
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    if not os.path.isfile(args.filter):
        raise FileNotFoundError(f"hard subset filter not found: {args.filter}")
    if not os.path.isfile(args.memory_features):
        raise FileNotFoundError(
            f"RL memory feature cache not found: {args.memory_features}"
        )
    if not os.path.isdir(args.memory_refiner_dir):
        raise FileNotFoundError(
            f"memory refiner directory not found: {args.memory_refiner_dir}"
        )
    if os.path.abspath(args.out) == os.path.abspath(
        os.path.dirname(os.path.dirname(os.path.abspath(args.checkpoint)))
    ):
        raise ValueError("refusing to write into the warm-start checkpoint run")
    if not args.safety_log:
        args.safety_log = os.path.join(args.out, "safety_lagrangian.csv")
    if not args.memory_log:
        args.memory_log = os.path.join(args.out, "joint_memory.csv")
    configure_environment(
        data_root=args.data_root,
        simwam_root=args.simwam_root,
        assets_root=args.assets,
        metric_cache=args.metric_cache,
    )

    from hydra import compose, initialize_config_dir

    import simwam.runtime_grpo as runtime_grpo
    from simwam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    os.makedirs(args.out, exist_ok=True)
    args.metric_cache_effective = ensure_metric_cache_index(
        args.metric_cache, args.out
    )
    overrides = build_overrides(args)
    log(f"composing joint memory-conditioned SimWAM GRPO out={args.out}")
    with initialize_config_dir(
        config_dir=os.path.join(args.simwam_root, "configs"),
        version_base="1.3",
    ):
        cfg = compose(config_name="train_grpo", overrides=overrides)
    original_instantiate = runtime_grpo.instantiate_reward

    def wrapped_instantiate(grpo_cfg, train_dataset=None):
        base_reward = original_instantiate(grpo_cfg, train_dataset=train_dataset)
        safety_reward = SafetyConstrainedPDMReward(
            base_reward,
            nc_weight=float(args.nc_cost_weight),
            dac_weight=float(args.dac_cost_weight),
            ttc_weight=float(args.ttc_cost_weight),
            comfort_weight=float(args.comfort_cost_weight),
            lambda_init=float(args.lambda_init),
            lambda_lr=float(args.lambda_lr),
            lambda_max=float(args.lambda_max),
            cost_reduction=float(args.cost_reduction),
            ema_beta=float(args.ema_beta),
            warmup_batches=int(args.warmup_batches),
            shaping=str(args.shaping),
            log_path=args.safety_log,
        )
        return MemoryConditionedPDMReward(
            safety_reward,
            memory_features_path=args.memory_features,
            refiner_dir=args.memory_refiner_dir,
            blend=float(args.memory_blend),
            logvar_gate=bool(args.memory_logvar_gate),
            logvar_gate_scale=float(args.memory_logvar_gate_scale),
            max_abs_dy=float(args.memory_max_abs_dy),
            min_path_delta=float(args.memory_min_path_delta),
            use_guard=bool(args.memory_use_guard),
            log_path=args.memory_log,
            log_every=int(args.memory_log_every),
        )

    runtime_grpo.instantiate_reward = wrapped_instantiate
    runtime_grpo.run_grpo_training(cfg)


if __name__ == "__main__":
    main()
