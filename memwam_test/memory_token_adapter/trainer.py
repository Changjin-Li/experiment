"""GRPO trainer variant that feeds scene tokens to the memory adapter."""

from __future__ import annotations

from simwam.trainer_grpo import SimWAMGRPOTrainer


class MemoryAdapterGRPOTrainer(SimWAMGRPOTrainer):
    """Store per-batch tokens so the model condition includes memory features."""

    def _batch_condition_inputs(self, batch):
        result = super()._batch_condition_inputs(batch)
        tokens = result[5]
        model = self.accelerator.unwrap_model(self.model)
        runtime = getattr(model, "_memory_adapter_runtime", None)
        if runtime is not None:
            runtime.set_pending_tokens(tokens)
        return result
