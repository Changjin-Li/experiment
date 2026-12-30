"""Retrieval-grounded action hypothesis encoding for memory conditioning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention
from .action_prior import (
    ActionPriorPrototypeMemory,
    ActionSceneKeyEncoder,
)
from .prototype_retrieval import PrototypeLogIndex
from memwam.memory.prototype.storage import load_action_prior_bank


class ActionPriorMemoryReader(nn.Module):
    """Retrieve local action modes and refine them into scene hypotheses.

    Retrieved prototypes are kept as separate hypotheses (no value averaging).
    Each hypothesis is refined by cross-attention to the scene tokens and emits
    both a candidate trajectory, a selection score and a token representation
    that conditions the action flow planner.
    """

    def __init__(
        self,
        *,
        key_encoder: ActionSceneKeyEncoder,
        bank_keys: torch.Tensor,
        mode_trajectories: torch.Tensor,
        mode_probs: torch.Tensor,
        log_index: PrototypeLogIndex,
        d_model: int = 128,
        heads: int = 4,
        dropout: float = 0.05,
        key_dim: int = 128,
        retrieval_top_m: int = 8,
        refinement_blocks: int = 2,
        action_horizon: int = 8,
        action_dim: int = 3,
        temperature: float = 0.075,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim)
        self.retrieval_top_m = int(retrieval_top_m)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.action_flat = self.action_horizon * self.action_dim
        self.log_index = log_index
        self.key_encoder = key_encoder
        for parameter in self.key_encoder.parameters():
            parameter.requires_grad_(False)
        self.key_encoder.eval()
        keys = F.normalize(bank_keys.float(), dim=-1)
        prototypes, num_modes = mode_probs.shape
        order = mode_probs.float().argsort(dim=-1, descending=True)
        prototype_index = torch.arange(prototypes)[:, None]
        sorted_modes = mode_trajectories.float()[
            prototype_index, order
        ]
        sorted_probs = mode_probs.float()[prototype_index, order]
        self.register_buffer("bank_keys", keys)
        self.register_buffer("bank_modes", sorted_modes)
        mode_log_probs = torch.log(sorted_probs.clamp_min(1e-8))
        mode_log_probs = mode_log_probs - torch.logsumexp(
            mode_log_probs, dim=-1, keepdim=True
        )
        self.register_buffer("bank_mode_log_probs", mode_log_probs)
        self.register_buffer(
            "temperature", torch.tensor(float(temperature))
        )
        self.mode_encoder = nn.Sequential(
            nn.LayerNorm(self.action_flat),
            nn.Linear(self.action_flat, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.prototype_projection = nn.Linear(self.key_dim, self.d_model)
        self.prior_projection = nn.Sequential(
            nn.Linear(3, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.d_model),
        )
        self.type_embedding = nn.Parameter(
            torch.randn(1, self.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    heads,
                    ffn_dim=2 * self.d_model,
                    dropout=dropout,
                )
                for _ in range(max(int(refinement_blocks), 1))
            ]
        )
        self.refine_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.action_flat),
        )
        nn.init.zeros_(self.refine_head[-1].weight)
        nn.init.zeros_(self.refine_head[-1].bias)
        self.score_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        self.summary_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.summary_attention = MultiHeadAttention(
            self.d_model, heads, dropout=dropout
        )
        self.prior_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.prior_attention = MultiHeadAttention(
            self.d_model, heads, dropout=dropout
        )
        self.prior_decoder = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.action_flat),
        )
        nn.init.zeros_(self.prior_decoder[-1].weight)
        nn.init.zeros_(self.prior_decoder[-1].bias)
        self.scene_projection = nn.Linear(
            key_encoder.d_model, self.d_model
        )
        self.scene_type_embedding = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.key_encoder.eval()
        return self

    def retrieve(
        self,
        keys: torch.Tensor,
        logs: list[str],
        *,
        top_m: int,
        memory_mode: str,
        shuffle_seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        prototypes = self.bank_keys.shape[0]
        logits = (
            F.normalize(keys.float(), dim=-1) @ self.bank_keys.T
        ) / self.temperature.float().clamp_min(0.01)
        count = min(int(top_m), prototypes)
        if memory_mode == "shuffled":
            generator = torch.Generator(device=keys.device)
            generator.manual_seed(int(shuffle_seed))
            indices = torch.randint(
                0,
                prototypes,
                (keys.shape[0], count),
                generator=generator,
                device=keys.device,
            )
            log_probs = torch.log_softmax(logits, dim=-1)
        else:
            allowed = self.log_index.allowed_mask(logs, keys.device)
            masked_logits = logits.masked_fill(~allowed, -1e9)
            log_probs = torch.log_softmax(masked_logits, dim=-1)
            indices = masked_logits.topk(count, dim=-1).indices
        return {
            "indices": indices,
            "prototype_log_probs": log_probs.gather(1, indices),
            "similarity": logits.gather(1, indices),
            "posterior": torch.softmax(logits, dim=-1),
        }

    def forward(
        self,
        *,
        route_bev: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        visual_features: torch.Tensor,
        logs: list[str],
        memory_mode: str = "on",
        shuffle_seed: int = 0,
        top_m: int | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            scene_tokens, scene_mask, pooled = (
                self.key_encoder.encode_tokens(
                    route_bev,
                    agent_features,
                    agent_mask,
                    proprio,
                    context,
                    visual_features,
                )
            )
            keys = F.normalize(
                self.key_encoder.key_mlp(pooled).float(), dim=-1
            )
        count = self.retrieval_top_m if top_m is None else int(top_m)
        retrieved = self.retrieve(
            keys,
            logs,
            top_m=count,
            memory_mode=memory_mode,
            shuffle_seed=shuffle_seed,
        )
        indices = retrieved["indices"]
        batch = keys.shape[0]
        prototype_log_probs = retrieved["prototype_log_probs"]
        similarity = retrieved["similarity"]
        selected_modes = self.bank_modes[indices]
        mode_log_probs = self.bank_mode_log_probs[indices]
        num_modes = selected_modes.shape[2]
        candidates_raw = selected_modes.reshape(
            batch,
            -1,
            self.action_horizon,
            self.action_dim,
        )
        count = candidates_raw.shape[1]
        mode_tokens = self.mode_encoder(
            candidates_raw.reshape(batch, count, self.action_flat)
        )
        prototype_tokens = self.prototype_projection(
            self.bank_keys[indices]
        )
        prototype_tokens = (
            prototype_tokens[:, :, None, :]
            .expand(-1, -1, num_modes, -1)
            .reshape(batch, count, self.d_model)
        )
        scalars = torch.stack(
            [
                prototype_log_probs[:, :, None]
                .expand(-1, -1, num_modes)
                .reshape(batch, count),
                mode_log_probs.reshape(batch, count),
                similarity[:, :, None]
                .expand(-1, -1, num_modes)
                .reshape(batch, count),
            ],
            dim=-1,
        )
        tokens = (
            mode_tokens
            + prototype_tokens
            + self.prior_projection(scalars)
            + self.type_embedding
        )
        for block in self.blocks:
            tokens = block(
                tokens,
                memory_tokens=scene_tokens,
                memory_mask=scene_mask,
            )
        delta = self.refine_head(tokens).reshape(
            batch, count, self.action_horizon, self.action_dim
        )
        candidates = candidates_raw + delta
        scores = self.score_head(tokens).squeeze(-1)
        scene_tokens_out = (
            self.scene_projection(scene_tokens)
            + self.scene_type_embedding
        )
        context_tokens = torch.cat(
            [tokens, scene_tokens_out], dim=1
        )
        context_mask = torch.cat(
            [
                torch.ones(
                    tokens.shape[:2],
                    device=tokens.device,
                    dtype=torch.bool,
                ),
                scene_mask.bool(),
            ],
            dim=1,
        )
        summary_query = self.summary_query.expand(batch, -1, -1)
        summary = self.summary_attention(
            summary_query, context_tokens, key_mask=context_mask
        ).squeeze(1)
        prior_query = self.prior_query.expand(batch, -1, -1)
        prior_token = self.prior_attention(
            prior_query, context_tokens, key_mask=context_mask
        ).squeeze(1)
        prior_delta = self.prior_decoder(prior_token).reshape(
            batch, self.action_horizon, self.action_dim
        )
        prior_trajectory = candidates_raw[:, 0] + prior_delta
        memory_tokens = torch.cat(
            [
                tokens,
                summary[:, None, :],
                prior_token[:, None, :],
                scene_tokens_out,
            ],
            dim=1,
        )
        memory_mask = torch.cat(
            [
                torch.ones(
                    (batch, count + 2),
                    device=tokens.device,
                    dtype=torch.bool,
                ),
                scene_mask.bool(),
            ],
            dim=1,
        )
        return {
            "memory_tokens": memory_tokens,
            "memory_token_mask": memory_mask,
            "candidates": candidates,
            "raw_candidates": candidates_raw,
            "prior_trajectory": prior_trajectory,
            "scores": scores,
            "retrieved_indices": indices,
            "prototype_log_probs": prototype_log_probs,
            "keys": keys,
        }


def build_action_prior_reader(
    memory_checkpoint: str,
    memory_bank: str,
    *,
    retrieval_top_m: int = 8,
    refinement_blocks: int = 2,
    heads: int = 4,
    dropout: float = 0.05,
    ap_config: dict | None = None,
    device: torch.device | str = "cpu",
) -> tuple[ActionPriorMemoryReader, dict]:
    """Restore the prototype key encoder and build the hypothesis reader."""
    payload = torch.load(
        memory_checkpoint, map_location="cpu", weights_only=False
    )
    saved = dict(payload["config"])
    dims = dict(saved["model"])
    overrides = dict(ap_config or {})
    prototype_model = ActionPriorPrototypeMemory(
        d_model=int(saved["d_model"]),
        heads=int(saved.get("heads", overrides.get("heads", heads))),
        dropout=float(
            saved.get("dropout", overrides.get("dropout", dropout))
        ),
        key_dim=int(saved["key_dim"]),
        num_blocks=int(
            saved.get(
                "num_blocks", overrides.get("num_blocks", 2)
            )
        ),
        num_prototypes=int(saved["num_prototypes"]),
        num_modes=int(saved["num_modes"]),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        visual_dim=int(dims.get("visual_dim", 7055)),
        route_in_channels=int(dims["route_in_channels"]),
        route_patch_size=int(dims["route_patch_size"]),
        agent_dim=int(dims["agent_dim"]),
        proprio_dim=int(dims["proprio_dim"]),
        context_dim=int(dims["context_dim"]),
        sinkhorn_iterations=int(
            overrides.get("sinkhorn_iterations", 3)
        ),
        temperature=float(
            saved.get(
                "temperature", overrides.get("temperature", 0.1)
            )
        ),
        bandwidth=float(
            saved.get("bandwidth", overrides.get("bandwidth", 0.12))
        ),
    )
    prototype_model.load_state_dict(payload["state_dict"], strict=True)
    bank = load_action_prior_bank(memory_bank)
    log_index = PrototypeLogIndex(
        bank["member_logs"],
        bank["member_proto"],
        bank["keys"].shape[0],
    )
    reader = ActionPriorMemoryReader(
        key_encoder=prototype_model.key_encoder,
        bank_keys=torch.from_numpy(bank["keys"]),
        mode_trajectories=torch.from_numpy(bank["mode_trajectories"]),
        mode_probs=torch.from_numpy(bank["mode_probs"]),
        log_index=log_index,
        d_model=int(overrides.get("d_model", saved["d_model"])),
        heads=int(overrides.get("heads", heads)),
        dropout=float(overrides.get("dropout", dropout)),
        key_dim=int(saved["key_dim"]),
        retrieval_top_m=int(retrieval_top_m),
        refinement_blocks=int(refinement_blocks),
        action_horizon=int(dims["action_horizon"]),
        action_dim=int(dims["action_dim"]),
        temperature=float(
            saved.get(
                "temperature", overrides.get("temperature", 0.075)
            )
        ),
    )
    return reader.to(device), saved
