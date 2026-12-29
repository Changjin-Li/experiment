"""PRISM-Flow: prototype-retrieved interaction scene memory flow.

The architecture addresses three failures diagnosed on the episodic-only
HiMeFlow branch:

* two-granularity memory: an episodic key-value memory for precise human
  motion primitives and a learned prototype motion bank for shift-robust
  pattern priors, fused by a reliability gate;
* prior-anchored rectified refinement in a normalized correction space with a
  bounded trust region, so refinement starts from the memory prior instead of
  pure noise;
* an evidence critic trained on query-relative retrieval and pattern-conflict
  statistics for calibrated rank-based deployment.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from memwam.memflow.action.himeflow import (
    AGENT_COUNT,
    AGENT_FEATURE_DIM,
    CONTROL_DIM,
    HORIZON,
    HiMeFlow,
    MemoryValueDecoder,
    decode_control_torch,
    decode_motion_values_torch,
    future_margin_torch,
    sinusoidal_time_embedding,
)

EVIDENCE_DIM = 18


class PrototypeMotionMemory(nn.Module):
    """Learned scene-to-motion pattern bank with sparse prototype retrieval."""

    def __init__(
        self,
        d_model: int = 384,
        prototype_count: int = 64,
        top_m: int = 8,
        temperature: float = 0.1,
        horizon: int = HORIZON,
        control_dim: int = CONTROL_DIM,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.prototype_count = int(prototype_count)
        self.top_m = int(top_m)
        self.temperature = float(temperature)
        self.horizon = int(horizon)
        self.control_dim = int(control_dim)
        self.prototype_keys = nn.Parameter(
            torch.randn(self.prototype_count, self.d_model) * 0.02
        )
        self.prototype_values = nn.Parameter(
            torch.zeros(
                self.prototype_count, self.horizon * self.control_dim
            )
        )

    def forward(
        self,
        query: torch.Tensor,
        base_control: torch.Tensor,
        initial_speed: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = int(query.shape[0])
        query_n = F.normalize(query, dim=-1)
        keys_n = F.normalize(self.prototype_keys, dim=-1)
        similarity = query_n @ keys_n.T
        similarity_mean = similarity.mean(dim=-1)
        similarity_std = similarity.std(dim=-1, unbiased=False).clamp_min(
            1e-6
        )
        logits = similarity / max(self.temperature, 1e-6)
        probabilities = torch.softmax(logits, dim=-1)
        k = min(self.top_m, self.prototype_count)
        top_logits, top_indices = logits.topk(k, dim=-1)
        top_weights = torch.softmax(top_logits, dim=-1)
        top_similarity = similarity.gather(1, top_indices)
        selected_values = self.prototype_values[top_indices].reshape(
            batch, k, self.horizon, self.control_dim
        )
        speed = initial_speed.reshape(batch, 1)
        selected_control = decode_motion_values_torch(
            selected_values, speed
        ).reshape(batch, k, self.horizon * self.control_dim)
        base = base_control.reshape(batch, 1, self.horizon * self.control_dim)
        selected_residual = selected_control - base
        prior_residual = (
            top_weights.unsqueeze(-1) * selected_residual
        ).sum(dim=1)
        tokens = torch.cat(
            [
                selected_residual,
                top_similarity.unsqueeze(-1),
                top_weights.unsqueeze(-1),
            ],
            dim=-1,
        )
        top1 = top_similarity[:, 0]
        weighted = (top_weights * top_similarity).sum(dim=-1)
        margin = (
            top_similarity[:, 0] - top_similarity[:, 1]
            if k > 1
            else torch.zeros_like(top1)
        )
        entropy = -(
            top_weights * torch.log(top_weights.clamp_min(1e-8))
        ).sum(dim=-1) / math.log(float(k))
        z_top1 = (top1 - similarity_mean) / similarity_std
        usage = probabilities.mean(dim=0)
        balance_loss = (
            usage
            * (
                usage.clamp_min(1e-8).log()
                - math.log(1.0 / float(self.prototype_count))
            )
        ).sum()
        value_mix = (
            probabilities.unsqueeze(-1) * self.prototype_values.unsqueeze(0)
        ).sum(dim=1)
        return {
            "prior_residual": prior_residual,
            "tokens": tokens,
            "probabilities": probabilities,
            "selected_indices": top_indices,
            "selected_values": selected_values,
            "value_mix": value_mix,
            "top1": top1,
            "weighted": weighted,
            "margin": margin,
            "entropy": entropy,
            "top1_weight": top_weights[:, 0],
            "z_top1": z_top1,
            "balance_loss": balance_loss,
        }

    @torch.no_grad()
    def initialize_from_bank(
        self, keys: torch.Tensor, values: torch.Tensor, iterations: int = 12
    ) -> None:
        """Cosine k-means warm start from the train episodic memory bank."""
        device = self.prototype_keys.device
        keys = F.normalize(keys.float().to(device), dim=-1)
        values = values.float().to(device)
        count = int(keys.shape[0])
        clusters = int(self.prototype_count)
        generator = torch.Generator(device=device)
        generator.manual_seed(0)
        centers = torch.empty(
            clusters, int(keys.shape[1]), device=device, dtype=keys.dtype
        )
        first = torch.randint(
            0, count, (1,), generator=generator, device=device
        )
        centers[0] = keys[first[0]]
        min_distance = torch.full(
            (count,), 2.0, device=device, dtype=keys.dtype
        )
        for index in range(1, clusters):
            distance = 1.0 - keys @ centers[index - 1]
            min_distance = torch.minimum(min_distance, distance)
            probability = min_distance.clamp_min(1e-8)
            probability = probability / probability.sum()
            pick = torch.multinomial(
                probability, 1, replacement=False, generator=generator
            )
            centers[index] = keys[pick[0]]
        for _ in range(int(iterations)):
            assignment = (keys @ centers.T).argmax(dim=-1)
            sums = torch.zeros_like(centers)
            counts = torch.zeros(clusters, device=device, dtype=keys.dtype)
            sums.index_add_(0, assignment, keys)
            counts.index_add_(
                0, assignment, torch.ones_like(assignment, dtype=keys.dtype)
            )
            valid = counts > 0
            centers = centers.clone()
            centers[valid] = sums[valid] / counts[valid, None]
            if bool((~valid).any()):
                random_rows = torch.randint(
                    0,
                    count,
                    (int((~valid).sum()),),
                    generator=generator,
                    device=device,
                )
                centers[~valid] = keys[random_rows]
            centers = F.normalize(centers, dim=-1)
        assignment = (keys @ centers.T).argmax(dim=-1)
        value_sums = torch.zeros(
            clusters, int(values.shape[1]), device=device, dtype=values.dtype
        )
        value_counts = torch.zeros(
            clusters, device=device, dtype=values.dtype
        )
        value_sums.index_add_(0, assignment, values)
        value_counts.index_add_(
            0, assignment, torch.ones_like(assignment, dtype=values.dtype)
        )
        mean_values = value_sums / value_counts.clamp_min(1.0)[:, None]
        empty = value_counts < 1.0
        if bool(empty.any()):
            mean_values[empty] = values.mean(dim=0)
        self.prototype_keys.copy_(centers)
        self.prototype_values.copy_(mean_values)


class PriorAnchoredRectifiedFlow(nn.Module):
    """Rectified flow over normalized corrections anchored at the memory prior."""

    def __init__(
        self,
        d_model: int = 384,
        heads: int = 6,
        layers: int = 4,
        mode_dim: int = 32,
        memory_dim: int = 18,
        time_dim: int = 32,
        dropout: float = 0.05,
        horizon: int = HORIZON,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.time_dim = int(time_dim)
        self.state_in = nn.Linear(CONTROL_DIM, self.d_model)
        self.prior_in = nn.Linear(CONTROL_DIM, self.d_model)
        self.memory_in = nn.Linear(memory_dim, self.d_model)
        self.mode_in = nn.Linear(mode_dim, self.d_model)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.horizon, self.d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(3, self.d_model) * 0.02
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(heads),
            dim_feedforward=2 * self.d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=int(layers), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.x0_head = nn.Linear(self.d_model, CONTROL_DIM)
        nn.init.zeros_(self.x0_head.weight)
        nn.init.zeros_(self.x0_head.bias)

    def forward(
        self,
        correction_state: torch.Tensor,
        timesteps: torch.Tensor,
        scene_tokens: torch.Tensor,
        memory_tokens: torch.Tensor,
        prior_residual: torch.Tensor,
        mode_token: torch.Tensor,
    ) -> torch.Tensor:
        correction_state = correction_state.reshape(
            len(correction_state), self.horizon, CONTROL_DIM
        )
        prior_residual = prior_residual.reshape(
            len(prior_residual), self.horizon, CONTROL_DIM
        )
        state_tokens = (
            self.state_in(correction_state)
            + self.prior_in(prior_residual)
            + self.pos_embedding
        )
        memory = self.memory_in(memory_tokens) + self.type_embedding[0]
        scene = scene_tokens + self.type_embedding[1]
        mode = (
            self.mode_in(mode_token) + self.type_embedding[2]
        )[:, None, :]
        time_hidden = (
            self.time_mlp(
                sinusoidal_time_embedding(timesteps, self.time_dim)
            )[:, None, :]
        )
        tokens = torch.cat([scene, memory, mode, state_tokens], dim=1)
        hidden = self.norm(self.encoder(tokens + time_hidden))
        return self.x0_head(hidden[:, -self.horizon :])


class EvidenceCritic(nn.Module):
    """Predict memory-prior gain, clearance and progress from causal evidence."""

    def __init__(
        self,
        evidence_dim: int = EVIDENCE_DIM,
        d_model: int = 384,
        hidden_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.evidence_encoder = nn.Sequential(
            nn.LayerNorm(evidence_dim),
            nn.Linear(evidence_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.scene_encoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.shared = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.gain_head = nn.Linear(hidden_dim, 1)
        self.clearance_head = nn.Linear(hidden_dim, 1)
        self.progress_head = nn.Linear(hidden_dim, 1)
        self.register_buffer(
            "feature_mean", torch.zeros(evidence_dim)
        )
        self.register_buffer(
            "feature_std", torch.ones(evidence_dim)
        )

    def forward(
        self,
        evidence_features: torch.Tensor,
        scene_summary: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        normalized = (
            evidence_features - self.feature_mean
        ) / self.feature_std.clamp_min(1e-6)
        hidden = self.shared(
            torch.cat(
                [
                    self.evidence_encoder(normalized),
                    self.scene_encoder(scene_summary),
                ],
                dim=-1,
            )
        )
        return {
            "gain": self.gain_head(hidden).squeeze(-1),
            "clearance": self.clearance_head(hidden).squeeze(-1),
            "progress": self.progress_head(hidden).squeeze(-1),
        }

    @torch.no_grad()
    def fit_normalizer(self, features: torch.Tensor) -> None:
        self.feature_mean.copy_(features.mean(dim=0))
        self.feature_std.copy_(
            features.std(dim=0, unbiased=False).clamp_min(1e-4)
        )


class PrismFlow(HiMeFlow):
    """Prototype-retrieved dual-granularity memory flow policy."""

    def __init__(
        self,
        d_model: int = 384,
        tokenizer_layers: int = 4,
        tokenizer_heads: int = 6,
        flow_layers: int = 4,
        flow_heads: int = 6,
        schema_count: int = 48,
        mode_dim: int = 32,
        dropout: float = 0.05,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        history_steps: int = 4,
        agent_dim: int = AGENT_FEATURE_DIM,
        agent_count: int = AGENT_COUNT,
        visual_dim: int = 7055,
        time_dim: int = 32,
        memory_decoder_dim: int = 128,
        memory_decoder_layers: int = 2,
        memory_decoder_heads: int = 4,
        prototype_count: int = 64,
        prototype_top_m: int = 8,
        prototype_temperature: float = 0.1,
        residual_scale: float = 0.03,
        correction_bound: float = 1.5,
        gate_hidden: int = 64,
        critic_hidden: int = 128,
    ) -> None:
        super().__init__(
            d_model=d_model,
            tokenizer_layers=tokenizer_layers,
            tokenizer_heads=tokenizer_heads,
            flow_layers=flow_layers,
            flow_heads=flow_heads,
            schema_count=schema_count,
            mode_dim=mode_dim,
            dropout=dropout,
            route_in_channels=route_in_channels,
            route_patch_size=route_patch_size,
            history_steps=history_steps,
            agent_dim=agent_dim,
            agent_count=agent_count,
            visual_dim=visual_dim,
            time_dim=time_dim,
            memory_decoder_dim=memory_decoder_dim,
            memory_decoder_layers=memory_decoder_layers,
            memory_decoder_heads=memory_decoder_heads,
        )
        self.prototype_count = int(prototype_count)
        self.prototype_top_m = int(prototype_top_m)
        self.prototype_temperature = float(prototype_temperature)
        self.residual_scale = float(residual_scale)
        self.correction_bound = float(correction_bound)
        self.gate_hidden = int(gate_hidden)
        self.critic_hidden = int(critic_hidden)
        self.prototype_memory = PrototypeMotionMemory(
            d_model=self.d_model,
            prototype_count=self.prototype_count,
            top_m=self.prototype_top_m,
            temperature=self.prototype_temperature,
        )
        self.prototype_value_decoder = MemoryValueDecoder(
            memory_dim=18,
            hidden_dim=int(memory_decoder_dim),
            heads=int(memory_decoder_heads),
            layers=int(memory_decoder_layers),
            dropout=dropout,
        )
        self.memory_gate = nn.Sequential(
            nn.LayerNorm(EVIDENCE_DIM),
            nn.Linear(EVIDENCE_DIM, self.gate_hidden),
            nn.GELU(),
            nn.Linear(self.gate_hidden, 1),
        )
        nn.init.zeros_(self.memory_gate[-1].weight)
        nn.init.constant_(self.memory_gate[-1].bias, -3.0)
        self.refinement_flow = PriorAnchoredRectifiedFlow(
            d_model=self.d_model,
            heads=flow_heads,
            layers=flow_layers,
            mode_dim=self.mode_dim,
            memory_dim=18,
            time_dim=time_dim,
            dropout=dropout,
        )
        self.critic = EvidenceCritic(
            evidence_dim=EVIDENCE_DIM,
            d_model=self.d_model,
            hidden_dim=self.critic_hidden,
            dropout=dropout,
        )

    def load_himeflow_weights(self, path: str, device: torch.device) -> int:
        """Initialize shared scene and episodic memory modules from HiMeFlow."""
        payload = torch.load(path, map_location=device, weights_only=False)
        source = payload["state_dict"]
        own = self.state_dict()
        copied = 0
        for key, value in source.items():
            if key in own and own[key].shape == value.shape:
                own[key].copy_(value)
                copied += 1
        self.load_state_dict(own)
        self.prototype_value_decoder.load_state_dict(
            self.memory_value_decoder.state_dict()
        )
        return copied

    def encode_memory(
        self,
        scene_output: dict[str, torch.Tensor],
        retrieval: dict[str, torch.Tensor],
        base_control: torch.Tensor,
        initial_speed: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Fuse episodic and prototype memories into prior and token context."""
        batch = int(base_control.shape[0])
        prototype = self.prototype_memory(
            scene_output["memory_query"], base_control, initial_speed
        )
        episodic_tokens = retrieval["memory_tokens"]
        episodic_prior = self.memory_prior(episodic_tokens).reshape(batch, -1)
        prototype_prior = self.prototype_value_decoder(
            prototype["tokens"]
        ).reshape(batch, -1)
        features = self._evidence_features(
            retrieval,
            prototype,
            episodic_prior,
            prototype_prior,
        )
        gate = torch.sigmoid(self.memory_gate(features))
        prior_residual = episodic_prior + gate * (
            prototype_prior - episodic_prior
        )
        combined_tokens = torch.cat(
            [episodic_tokens, prototype["tokens"]], dim=1
        )
        return {
            "episodic_prior": episodic_prior,
            "prototype_prior": prototype_prior,
            "prior_residual": prior_residual,
            "memory_gate": gate,
            "memory_tokens": combined_tokens,
            "episodic_tokens": episodic_tokens,
            "evidence_features": features,
            "prototype": prototype,
        }

    def _evidence_features(
        self,
        retrieval: dict[str, torch.Tensor],
        prototype: dict[str, torch.Tensor],
        episodic_prior: torch.Tensor,
        prototype_prior: torch.Tensor,
    ) -> torch.Tensor:
        scores = retrieval["scores"]
        weights = retrieval["weights"]
        top1 = scores[:, 0]
        weighted = (weights * scores).sum(dim=-1)
        margin = (
            scores[:, 0] - scores[:, 1]
            if scores.shape[1] > 1
            else torch.zeros_like(top1)
        )
        dispersion = torch.sqrt(
            (
                weights * (scores - weighted[:, None]).pow(2)
            ).sum(dim=-1)
            + 1e-8
        )
        retrieval_std = scores.std(dim=-1, unbiased=False)
        scale = max(float(self.residual_scale), 1e-6)
        prior_diff = (episodic_prior - prototype_prior).std(
            dim=-1, unbiased=False
        )
        episodic_std = episodic_prior.std(dim=-1, unbiased=False)
        prototype_std = prototype_prior.std(dim=-1, unbiased=False)
        return torch.stack(
            [
                top1,
                weighted,
                margin * 20.0,
                retrieval["entropy"],
                dispersion * 20.0,
                retrieval_std * 20.0,
                retrieval["z_top1"] / 5.0,
                retrieval["z_weighted"] / 5.0,
                retrieval["top1_weight"],
                prototype["top1"],
                prototype["weighted"],
                prototype["margin"] * 20.0,
                prototype["entropy"],
                prototype["top1_weight"],
                prototype["z_top1"] / 5.0,
                prior_diff / scale,
                episodic_std / scale,
                prototype_std / scale,
            ],
            dim=-1,
        )

    def critic_scores(
        self,
        scene_output: dict[str, torch.Tensor],
        memory_output: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return self.critic(
            memory_output["evidence_features"], scene_output["pooled"]
        )

    def config_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "tokenizer_layers": self.scene_tokenizer.encoder.num_layers,
            "tokenizer_heads": self.scene_tokenizer.encoder.layers[
                0
            ].self_attn.num_heads,
            "flow_layers": self.refinement_flow.encoder.num_layers,
            "flow_heads": self.refinement_flow.encoder.layers[
                0
            ].self_attn.num_heads,
            "schema_count": self.schema_memory.count,
            "mode_dim": self.mode_dim,
            "dropout": self.dropout,
            "route_in_channels": self.scene_tokenizer.route_encoder.patch_embed.in_channels,
            "route_patch_size": self.scene_tokenizer.route_encoder.patch_size,
            "history_steps": self.scene_tokenizer.ego_encoder.history_steps,
            "agent_dim": self.scene_tokenizer.agent_encoder.agent_in.in_features,
            "agent_count": self.scene_tokenizer.agent_count,
            "visual_dim": self.scene_tokenizer.visual_dim,
            "time_dim": self.refinement_flow.time_dim,
            "memory_decoder_dim": self.memory_value_decoder.hidden_dim,
            "memory_decoder_layers": self.memory_value_decoder.layers,
            "memory_decoder_heads": self.memory_value_decoder.heads,
            "prototype_count": self.prototype_count,
            "prototype_top_m": self.prototype_top_m,
            "prototype_temperature": self.prototype_temperature,
            "residual_scale": self.residual_scale,
            "correction_bound": self.correction_bound,
            "gate_hidden": self.gate_hidden,
            "critic_hidden": self.critic_hidden,
        }

    @classmethod
    def load(cls, path: str, device: torch.device) -> "PrismFlow":
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["model_config"])
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model


def memory_prior_step_loss(
    model: PrismFlow,
    scene_output: dict[str, torch.Tensor],
    memory_output: dict[str, torch.Tensor],
    base_control: torch.Tensor,
    target_residual: torch.Tensor,
    target_pose: torch.Tensor,
    target_motion: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    episodic_weight: float = 1.0,
    prototype_weight: float = 1.0,
    prior_weight: float = 2.0,
    assignment_weight: float = 0.2,
    motion_weight: float = 0.1,
    balance_weight: float = 0.02,
    physical_weight: float = 0.2,
    risk_weight: float = 0.02,
    assignment_temperature: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Train dual-granularity memory prior and prototype alignment."""
    batch = int(base_control.shape[0])
    target_flat = target_residual.reshape(batch, -1)
    episodic_loss = F.smooth_l1_loss(
        memory_output["episodic_prior"], target_flat, beta=0.05
    )
    prototype_loss = F.smooth_l1_loss(
        memory_output["prototype_prior"], target_flat, beta=0.05
    )
    prior_loss = F.smooth_l1_loss(
        memory_output["prior_residual"], target_flat, beta=0.05
    )
    prototype = memory_output["prototype"]
    prototype_values = model.prototype_memory.prototype_values.detach()
    value_distance = F.smooth_l1_loss(
        prototype_values.unsqueeze(0).expand(
            batch, -1, -1
        ),
        target_motion[:, None, :].expand(
            batch, prototype_values.shape[0], -1
        ),
        reduction="none",
        beta=0.05,
    ).mean(dim=-1)
    target_probability = torch.softmax(
        -value_distance / max(float(assignment_temperature), 1e-6),
        dim=-1,
    )
    assignment_loss = -(
        target_probability
        * torch.log(prototype["probabilities"].clamp_min(1e-8))
    ).sum(dim=-1).mean()
    motion_loss = F.smooth_l1_loss(
        prototype["value_mix"], target_motion, beta=0.05
    )
    prior_pose = decode_control_torch(
        base_control.reshape(batch, HORIZON, CONTROL_DIM)
        + memory_output["prior_residual"].reshape(
            batch, HORIZON, CONTROL_DIM
        )
    )
    physical_loss = F.smooth_l1_loss(prior_pose, target_pose, beta=0.5)
    risk = future_margin_torch(prior_pose, future_agents, future_mask)
    total = (
        float(episodic_weight) * episodic_loss
        + float(prototype_weight) * prototype_loss
        + float(prior_weight) * prior_loss
        + float(assignment_weight) * assignment_loss
        + float(motion_weight) * motion_loss
        + float(balance_weight) * prototype["balance_loss"]
        + float(physical_weight) * physical_loss
        + float(risk_weight) * risk["risk_loss"]
    )
    metrics = {
        "loss": float(total.detach()),
        "episodic_loss": float(episodic_loss.detach()),
        "prototype_loss": float(prototype_loss.detach()),
        "prior_loss": float(prior_loss.detach()),
        "assignment_loss": float(assignment_loss.detach()),
        "motion_loss": float(motion_loss.detach()),
        "balance_loss": float(prototype["balance_loss"].detach()),
        "physical_loss": float(physical_loss.detach()),
        "risk_loss": float(risk["risk_loss"].detach()),
        "memory_gate": float(memory_output["memory_gate"].mean().detach()),
    }
    return total, metrics


def refinement_step_loss(
    model: PrismFlow,
    scene_output: dict[str, torch.Tensor],
    memory_output: dict[str, torch.Tensor],
    base_control: torch.Tensor,
    target_residual: torch.Tensor,
    target_pose: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    memory_dropout: float = 0.05,
    flow_weight: float = 1.0,
    correction_weight: float = 0.5,
    physical_weight: float = 1.0,
    usage_weight: float = 0.1,
    risk_weight: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Train prior-anchored rectified refinement in normalized space."""
    batch = int(base_control.shape[0])
    device = base_control.device
    prior = memory_output["prior_residual"].reshape(
        batch, HORIZON, CONTROL_DIM
    ).detach()
    target = target_residual.reshape(batch, HORIZON, CONTROL_DIM)
    scale = max(float(model.residual_scale), 1e-6)
    bound = max(float(model.correction_bound), 1e-6)
    correction_target = (
        (target - prior) / scale
    ).clamp(-4.0, 4.0)
    timesteps = torch.rand(batch, device=device)
    noise = torch.randn_like(correction_target)
    state = (
        (1.0 - timesteps[:, None, None]) * correction_target
        + timesteps[:, None, None] * noise
    )
    memory_tokens = memory_output["memory_tokens"]
    if float(memory_dropout) > 0.0:
        keep = (
            torch.rand(batch, 1, 1, device=device) >= float(memory_dropout)
        ).float()
        memory_input = memory_tokens * keep
    else:
        memory_input = memory_tokens
    mode_token = model.encode_mode(prior)
    predicted = model.refinement_flow(
        state,
        timesteps,
        scene_output["tokens"],
        memory_input,
        prior,
        mode_token,
    )
    flow_loss = F.smooth_l1_loss(
        predicted, correction_target, beta=0.05
    )
    correction = scale * bound * torch.tanh(predicted / bound)
    final_residual = prior + correction
    correction_loss = F.smooth_l1_loss(
        correction, target - prior, beta=0.01
    )
    decoded = decode_control_torch(
        base_control.reshape(batch, HORIZON, CONTROL_DIM) + final_residual
    )
    physical_loss = F.smooth_l1_loss(decoded, target_pose, beta=0.5)
    risk = future_margin_torch(decoded, future_agents, future_mask)
    usage_loss = decoded.new_zeros(())
    if float(usage_weight) > 0.0:
        zero_memory = torch.zeros_like(memory_tokens)
        predicted_zero = model.refinement_flow(
            state,
            timesteps,
            scene_output["tokens"],
            zero_memory,
            prior,
            mode_token.detach(),
        )
        correction_zero = scale * bound * torch.tanh(
            predicted_zero / bound
        )
        error_real = (correction - target + prior).pow(2).mean(
            dim=(1, 2)
        )
        error_zero = (
            correction_zero.detach() - target + prior
        ).pow(2).mean(dim=(1, 2))
        usage_loss = F.relu(
            0.01 * scale + error_zero - error_real
        ).mean()
    total = (
        float(flow_weight) * flow_loss
        + float(correction_weight) * correction_loss
        + float(physical_weight) * physical_loss
        + float(usage_weight) * usage_loss
        + float(risk_weight) * risk["risk_loss"]
    )
    metrics = {
        "loss": float(total.detach()),
        "flow_loss": float(flow_loss.detach()),
        "correction_loss": float(correction_loss.detach()),
        "physical_loss": float(physical_loss.detach()),
        "usage_loss": float(usage_loss.detach()),
        "risk_loss": float(risk["risk_loss"].detach()),
        "correction_rms": float(
            (correction / scale).pow(2).mean().sqrt().detach()
        ),
    }
    return total, metrics


def sample_prism_correction(
    model: PrismFlow,
    scene_output: dict[str, torch.Tensor],
    memory_output: dict[str, torch.Tensor],
    base_control: torch.Tensor,
    *,
    steps: int = 4,
    init_t0: float = 0.5,
    noise: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Sample a bounded prior-anchored refinement correction."""
    batch = int(base_control.shape[0])
    device = base_control.device
    prior = memory_output["prior_residual"].reshape(
        batch, HORIZON, CONTROL_DIM
    )
    memory_tokens = memory_output["memory_tokens"]
    mode_token = model.encode_mode(prior)
    if noise is None:
        noise = torch.randn(
            batch, HORIZON, CONTROL_DIM, device=device
        )
    t0 = float(max(0.0, min(1.0, float(init_t0))))
    state = t0 * noise
    times = torch.linspace(
        t0, 0.0, max(int(steps), 0) + 1, device=device
    )
    for index in range(max(int(steps), 0)):
        current_time = times[index]
        next_time = times[index + 1]
        x0_pred = model.refinement_flow(
            state,
            current_time.expand(batch),
            scene_output["tokens"],
            memory_tokens,
            prior,
            mode_token,
        )
        if float(current_time) <= 1e-6:
            state = x0_pred
        else:
            ratio = next_time / current_time
            state = ratio * state + (1.0 - ratio) * x0_pred
    scale = max(float(model.residual_scale), 1e-6)
    bound = max(float(model.correction_bound), 1e-6)
    correction = scale * bound * torch.tanh(state / bound)
    residual = prior + correction
    decoded = decode_control_torch(
        base_control.reshape(batch, HORIZON, CONTROL_DIM) + residual
    )
    return {
        "correction": correction,
        "residual": residual,
        "prior_residual": prior,
        "decoded_pose": decoded,
        "memory_gate": memory_output["memory_gate"],
    }
