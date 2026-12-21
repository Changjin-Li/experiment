"""GRPO trainer variant that feeds scene tokens to the memory adapter."""

from __future__ import annotations

from simwam.trainer_grpo import SimWAMGRPOTrainer


class MemoryAdapterGRPOTrainer(SimWAMGRPOTrainer):
    """Train only the memory adapter and optionally penalize its residual."""

    def _apply_train_mode(self, model):
        if bool(getattr(model, "_memory_freeze_lora_only", False)):
            model.eval()
            model.requires_grad_(False)
            enabled = 0
            for name, parameter in model.named_parameters():
                if "lora_memory_adapter" in name:
                    parameter.requires_grad_(True)
                    enabled += 1
            if enabled == 0:
                raise RuntimeError(
                    "freeze_lora mode selected zero memory adapter parameters"
                )
            return
        super()._apply_train_mode(model)

    def _batch_condition_inputs(self, batch):
        result = super()._batch_condition_inputs(batch)
        tokens = result[5]
        model = self.accelerator.unwrap_model(self.model)
        runtime = getattr(model, "_memory_adapter_runtime", None)
        if runtime is not None:
            runtime.set_pending_tokens(tokens)
        return result

    def _policy_loss(self, model, rollout):
        unwrapped = self.accelerator.unwrap_model(self.model)
        adapter = getattr(
            getattr(unwrapped, "action_expert", None), "lora_memory_adapter", None
        )
        if adapter is not None and hasattr(adapter, "reset_residual_stats"):
            adapter.reset_residual_stats()
        total, metrics = super()._policy_loss(model, rollout)
        if adapter is not None and hasattr(adapter, "residual_penalty"):
            penalty = adapter.residual_penalty()
            weight = float(getattr(unwrapped, "_memory_residual_penalty_weight", 0.0))
            if penalty is not None:
                if weight > 0.0:
                    total = total + weight * penalty
                metrics["memory_residual_l2"] = penalty.detach()
                metrics["memory_residual_weighted"] = (weight * penalty).detach()
            adapter.reset_residual_stats()
        return total, metrics
