"""Launch action-expert FlowGRPO with the memory token adapter enabled."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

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
from memwam.injection.memory_token_adapter.adapter import (
    MemoryTokenAdapter,
    attach_memory_adapter,
    load_memory_bank,
)


def build_adapter(args, model) -> MemoryTokenAdapter:
    adapter = MemoryTokenAdapter(
        hidden_dim=int(model.action_expert.hidden_dim),
        num_layers=len(model.action_expert.blocks),
        feature_dim=int(args.adapter_feature_dim),
        num_tokens=int(args.adapter_tokens),
        prior_max_horizon=int(args.adapter_prior_horizon),
        encoder_hidden=int(args.adapter_encoder_hidden),
        encoder_blocks=int(args.adapter_encoder_blocks),
        token_blocks=int(args.adapter_token_blocks),
        attn_heads=int(args.adapter_attn_heads),
        attn_head_dim=int(args.adapter_attn_head_dim),
        dropout=float(args.adapter_dropout),
        max_residual=float(args.adapter_max_residual),
    )
    device = next(model.action_expert.parameters()).device
    adapter = adapter.to(device=device)
    if args.refiner_stats and os.path.isfile(args.refiner_stats):
        payload = torch.load(args.refiner_stats, map_location="cpu")
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else {}
        if "feature_mean" in state and "feature_std" in state:
            adapter.set_feature_normalization(
                state["feature_mean"], state["feature_std"]
            )
            log(f"memory adapter feature stats loaded from {args.refiner_stats}")
    adapter.feature_mean.data = adapter.feature_mean.data.float()
    adapter.feature_std.data = adapter.feature_std.data.float()
    for parameter in adapter.parameters():
        parameter.requires_grad_(True)
    return adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--data-root", default=NAVSIM_DATA_ROOT)
    parser.add_argument("--simwam-root", default=SIMWAM_ROOT)
    parser.add_argument("--assets", default=SIMWAM_ASSETS)
    parser.add_argument("--metric-cache", default=NAVSIM_METRIC_CACHE)
    parser.add_argument("--checkpoint", default=SIMWAM_CHECKPOINT)
    parser.add_argument(
        "--filter", default="outputs/memwam/rl_data/hard_subset_filter.yaml"
    )
    parser.add_argument(
        "--out", default="outputs/memwam/memory_token_adapter/rl_runs/smoke"
    )
    parser.add_argument("--safety-log", default="")
    parser.add_argument("--memory-features", default="")
    parser.add_argument("--refiner-stats", default="")
    parser.add_argument("--adapter-feature-dim", type=int, default=7055)
    parser.add_argument("--adapter-tokens", type=int, default=16)
    parser.add_argument("--adapter-prior-horizon", type=int, default=8)
    parser.add_argument("--adapter-encoder-hidden", type=int, default=1024)
    parser.add_argument("--adapter-encoder-blocks", type=int, default=3)
    parser.add_argument("--adapter-token-blocks", type=int, default=3)
    parser.add_argument("--adapter-attn-heads", type=int, default=16)
    parser.add_argument("--adapter-attn-head-dim", type=int, default=64)
    parser.add_argument("--adapter-dropout", type=float, default=0.0)
    parser.add_argument("--adapter-max-residual", type=float, default=0.0005)
    parser.add_argument("--memory-residual-penalty-weight", type=float, default=1.0)
    parser.add_argument("--freeze-lora-adapter-only", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lr-warmup-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=1)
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
    parser.add_argument("--comfort-cost-weight", type=float, default=0.25)
    parser.add_argument("--lambda-init", type=float, default=0.0)
    parser.add_argument("--lambda-lr", type=float, default=0.25)
    parser.add_argument("--lambda-max", type=float, default=1.5)
    parser.add_argument("--cost-reduction", type=float, default=0.15)
    parser.add_argument("--ema-beta", type=float, default=0.98)
    parser.add_argument("--warmup-batches", type=int, default=100)
    parser.add_argument("--shaping", default="multiplicative")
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
    ):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    for name in ("memory_features", "refiner_stats"):
        value = getattr(args, name)
        if value and not os.path.isabs(value):
            setattr(args, name, os.path.abspath(value))
    if not os.path.isfile(args.filter):
        raise FileNotFoundError(f"hard subset filter not found: {args.filter}")
    if not args.memory_features or not os.path.isfile(args.memory_features):
        raise FileNotFoundError(
            f"memory feature cache not found: {args.memory_features}"
        )
    if not args.safety_log:
        args.safety_log = os.path.join(args.out, "safety_lagrangian.csv")
    configure_environment(
        data_root=args.data_root,
        simwam_root=args.simwam_root,
        assets_root=args.assets,
        metric_cache=args.metric_cache,
    )

    from hydra import compose, initialize_config_dir

    import simwam.runtime_grpo as runtime_grpo
    from simwam.models.wan22.simwam_grpo import SimWAMGRPO
    from simwam.utils.config_resolvers import register_default_resolvers
    from memwam.injection.memory_token_adapter.trainer import MemoryAdapterGRPOTrainer

    register_default_resolvers()
    os.makedirs(args.out, exist_ok=True)
    args.metric_cache_effective = ensure_metric_cache_index(args.metric_cache, args.out)
    memory_bank = load_memory_bank(args.memory_features)
    with open(
        os.path.join(args.out, "adapter_args.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(vars(args), handle, indent=1)
    overrides = build_overrides(args)
    log(
        f"composing memory-adapter SimWAM GRPO out={args.out} "
        f"memory_tokens={len(memory_bank['tokens'])}"
    )
    with initialize_config_dir(
        config_dir=os.path.join(args.simwam_root, "configs"),
        version_base="1.3",
    ):
        cfg = compose(config_name="train_grpo", overrides=overrides)

    original_configure = SimWAMGRPO.configure_grpo

    def configure_grpo_with_memory(self, grpo_cfg):
        original_configure(self, grpo_cfg)
        self._memory_freeze_lora_only = bool(args.freeze_lora_adapter_only)
        self._memory_residual_penalty_weight = float(
            args.memory_residual_penalty_weight
        )
        adapter = build_adapter(args, self)
        runtime = attach_memory_adapter(
            self,
            adapter,
            memory_bank,
            enable_training_hooks=True,
            enable_eval_hooks=False,
        )
        lora_params = sum(
            parameter.numel()
            for name, parameter in self.action_expert.named_parameters()
            if parameter.requires_grad and "lora_memory_adapter" not in name
        )
        adapter_params = sum(parameter.numel() for parameter in adapter.parameters())
        log(
            "memory adapter attached: "
            f"adapter_params={adapter_params} lora_params={lora_params} "
            f"adapter_dtype={next(adapter.parameters()).dtype} "
            f"freeze_lora={bool(args.freeze_lora_adapter_only)} "
            f"residual_bound={float(args.adapter_max_residual)} "
            f"residual_penalty_weight={float(args.memory_residual_penalty_weight)} "
            f"bank_tokens={len(runtime.memory_bank['tokens'])}"
        )

    SimWAMGRPO.configure_grpo = configure_grpo_with_memory
    original_instantiate = runtime_grpo.instantiate_reward

    def wrapped_instantiate(grpo_cfg, train_dataset=None):
        base_reward = original_instantiate(grpo_cfg, train_dataset=train_dataset)
        return SafetyConstrainedPDMReward(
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

    runtime_grpo.instantiate_reward = wrapped_instantiate
    runtime_grpo.SimWAMGRPOTrainer = MemoryAdapterGRPOTrainer
    runtime_grpo.run_grpo_training(cfg)


if __name__ == "__main__":
    main()
