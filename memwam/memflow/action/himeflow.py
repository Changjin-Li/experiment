"""HiMeFlow: hierarchical interaction-memory flow for action initialization.

The model replaces the earlier pooled encoder and shallow residual generator
with four connected components:

* a multi-granularity causal scene tokenizer (route patches, ego history,
  geometry-biased dynamic agent attention and a frozen visual token);
* an interaction-schema codebook with vector quantization;
* a physics-grounded hierarchical control flow (coarse maneuver latent flow
  and fine control-primitive flow decoded by a differentiable kinematic model);
* differentiable episodic memory retrieval whose values are human control
  primitives, injected as conditioning tokens and flow initialization.

Future tracked-agent states are used only in the training objective as
counterfactual interaction margins, never as model inputs.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



AGENT_COUNT = 8
AGENT_FEATURE_DIM = 11
FUTURE_AGENT_COUNT = 4
FUTURE_AGENT_FEATURE_DIM = 6
HORIZON = 8
CONTROL_DIM = 2
CONTROL_SPEED_SCALE = 30.0
CONTROL_YAW_RATE_SCALE = 0.6
EGO_RADIUS = 1.0


def wrap_angle_numpy(values: np.ndarray) -> np.ndarray:
    return (values + np.pi) % (2.0 * np.pi) - np.pi


def inverse_control_numpy(
    physical_poses: np.ndarray, dt: float = 0.5
) -> np.ndarray:
    """Convert ego-frame physical poses into normalized speed/yaw-rate controls."""
    poses = np.asarray(physical_poses, dtype=np.float32)
    horizon = poses.shape[-2]
    controls = np.zeros((*poses.shape[:-2], horizon, CONTROL_DIM), dtype=np.float32)
    prev_xy = np.zeros((*poses.shape[:-2], 2), dtype=np.float32)
    prev_yaw = np.zeros(poses.shape[:-2], dtype=np.float32)
    yaw = poses[..., 2]
    xy = poses[..., :2]
    for index in range(horizon):
        delta = xy[..., index, :] - prev_xy
        speed = np.linalg.norm(delta, axis=-1) / float(dt)
        yaw_rate = wrap_angle_numpy(yaw[..., index] - prev_yaw) / float(dt)
        controls[..., index, 0] = speed / CONTROL_SPEED_SCALE
        controls[..., index, 1] = yaw_rate / CONTROL_YAW_RATE_SCALE
        prev_xy = xy[..., index, :]
        prev_yaw = yaw[..., index]
    return controls.astype(np.float32)


def encode_motion_values_numpy(
    control: np.ndarray, initial_speed: np.ndarray
) -> np.ndarray:
    """Encode normalized controls as speed-ratio and yaw-rate primitives."""
    control = np.asarray(control, dtype=np.float32)
    speed = control[..., 0] * CONTROL_SPEED_SCALE
    denominator = np.maximum(
        np.asarray(initial_speed, dtype=np.float32), 2.0
    )
    ratio = np.clip(
        speed / denominator[..., None], 0.0, 3.0
    )
    yaw = control[..., 1]
    return np.stack([ratio, yaw], axis=-1).astype(np.float32)


def decode_motion_values_torch(
    values: torch.Tensor, initial_speed: torch.Tensor
) -> torch.Tensor:
    """Adapt stored motion primitives to the query initial speed."""
    denominator = initial_speed.clamp_min(2.0)
    while denominator.dim() < values.dim() - 1:
        denominator = denominator.unsqueeze(1)
    speed = values[..., 0] * denominator / CONTROL_SPEED_SCALE
    yaw = values[..., 1]
    return torch.stack([speed, yaw], dim=-1)


def decode_control_torch(
    control: torch.Tensor, dt: float = 0.5
) -> torch.Tensor:
    """Differentiable kinematic integration of ``[speed, yaw_rate]`` controls."""
    speeds = torch.clamp(
        control[..., 0] * CONTROL_SPEED_SCALE, 0.0, 35.0
    )
    yaw_rates = torch.clamp(
        control[..., 1] * CONTROL_YAW_RATE_SCALE, -0.7, 0.7
    )
    batch, horizon = speeds.shape
    x = torch.zeros(batch, device=control.device, dtype=control.dtype)
    y = torch.zeros_like(x)
    yaw = torch.zeros_like(x)
    poses = []
    for index in range(horizon):
        yaw_mid = yaw + 0.5 * yaw_rates[:, index] * float(dt)
        x = x + speeds[:, index] * float(dt) * torch.cos(yaw_mid)
        y = y + speeds[:, index] * float(dt) * torch.sin(yaw_mid)
        yaw = yaw + yaw_rates[:, index] * float(dt)
        poses.append(torch.stack([x, y, yaw], dim=-1))
    return torch.stack(poses, dim=1)


def future_margin_torch(
    decoded_physical: torch.Tensor,
    future_agents: torch.Tensor,
    future_mask: torch.Tensor,
    *,
    softmin_tau: float = 0.15,
    margin: float = 0.3,
) -> dict[str, torch.Tensor]:
    """Soft minimum ego-agent clearance against future tracked agents."""
    ego_xy = decoded_physical[..., :2].unsqueeze(2)
    agent_xy = future_agents[..., :2]
    half_size = (future_agents[..., 4] * 0.5).clamp(0.2, 1.2)
    distance = torch.linalg.norm(ego_xy - agent_xy, dim=-1)
    clearance = distance - (EGO_RADIUS + half_size)
    valid = future_mask.bool()
    masked = torch.where(
        valid, clearance, torch.full_like(clearance, 1e3)
    )
    soft_min = -float(softmin_tau) * torch.logsumexp(
        -masked / float(softmin_tau), dim=(1, 2)
    )
    any_valid = valid.any(dim=(1, 2))
    soft_min = torch.where(
        any_valid, soft_min, torch.full_like(soft_min, 5.0)
    )
    collision_risk = F.relu(float(margin) - soft_min).pow(2)
    return {
        "soft_min_clearance": soft_min,
        "risk_loss": collision_risk.mean(),
        "valid_fraction": valid.float().mean(),
    }


def sinusoidal_time_embedding(
    timesteps: torch.Tensor, dim: int
) -> torch.Tensor:
    half = max(int(dim) // 2, 1)
    positions = torch.arange(half, device=timesteps.device, dtype=torch.float32)
    frequencies = torch.exp(
        -math.log(1000.0) * positions / max(half - 1, 1)
    )
    arguments = timesteps.float().reshape(-1, 1) * frequencies[None, :]
    embedding = torch.cat([torch.sin(arguments), torch.cos(arguments)], dim=-1)
    if int(dim) % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class RouteTokenEncoder(nn.Module):
    """Convert the route BEV sidecar into patch tokens."""

    def __init__(
        self,
        in_channels: int = 8,
        d_model: int = 384,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        )
        self.patch_size = int(patch_size)
        grid = 32 // int(patch_size)
        self.num_tokens = grid * grid
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.num_tokens, d_model) * 0.02
        )

    def forward(self, route_bev: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(route_bev.float())
        tokens = tokens.flatten(2).transpose(1, 2)
        return tokens + self.pos_embedding


class EgoTokenEncoder(nn.Module):
    """Temporal ego-history tokens plus current proprioception token."""

    def __init__(self, d_model: int = 384, history_steps: int = 4) -> None:
        super().__init__()
        self.history_steps = int(history_steps)
        self.history_in = nn.Linear(9, d_model)
        self.proprio_in = nn.Linear(8, d_model)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.history_steps + 1, d_model) * 0.02
        )

    def forward(
        self, proprio: torch.Tensor, history: torch.Tensor
    ) -> torch.Tensor:
        batch = int(proprio.shape[0])
        history_values = history[
            :, : self.history_steps * 8
        ].reshape(batch, self.history_steps, 8)
        validity = history[:, -self.history_steps :].reshape(
            batch, self.history_steps, 1
        )
        history_tokens = self.history_in(
            torch.cat([history_values, validity], dim=-1)
        )
        proprio_token = self.proprio_in(proprio).unsqueeze(1)
        tokens = torch.cat([proprio_token, history_tokens], dim=1)
        return tokens + self.pos_embedding


def pairwise_agent_geometry(agent_features: torch.Tensor) -> torch.Tensor:
    """Compute pairwise interaction geometry features from normalized agents."""
    forward = agent_features[..., 0] * 50.0
    left = agent_features[..., 1] * 25.0
    velocity_forward = agent_features[..., 2] * 15.0
    velocity_left = agent_features[..., 3] * 15.0
    delta_forward = forward[:, :, None] - forward[:, None, :]
    delta_left = left[:, :, None] - left[:, None, :]
    delta_vf = (
        velocity_forward[:, :, None] - velocity_forward[:, None, :]
    )
    delta_vl = velocity_left[:, :, None] - velocity_left[:, None, :]
    distance = torch.sqrt(
        delta_forward.pow(2) + delta_left.pow(2) + 1e-4
    )
    closing = (
        delta_forward * delta_vf + delta_left * delta_vl
    ) / distance
    ttc = torch.clamp(-distance / (closing + 1e-3), -3.0, 3.0) / 3.0
    angle = torch.atan2(delta_left, delta_forward + 1e-4) / math.pi
    return torch.stack(
        [
            distance / 50.0,
            closing / 15.0,
            ttc,
            angle,
            delta_forward.abs() / 50.0,
            delta_left.abs() / 25.0,
        ],
        dim=-1,
    )


class BiasedSelfAttentionLayer(nn.Module):
    """Transformer layer with geometric interaction bias on attention logits."""

    def __init__(
        self,
        d_model: int,
        heads: int,
        pair_dim: int = 6,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = self.d_model // self.heads
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.GELU(),
            nn.Linear(2 * self.d_model, self.d_model),
        )
        self.pair_bias = nn.Linear(pair_dim, self.heads)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        pair_features: torch.Tensor,
        agent_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, count, _ = hidden.shape
        qkv = self.qkv(self.norm1(hidden)).view(
            batch, count, 3, self.heads, self.head_dim
        )
        q = qkv[:, :, 0]
        k = qkv[:, :, 1]
        v = qkv[:, :, 2]
        scores = torch.einsum("bmhd,bnhd->bhmn", q, k) / math.sqrt(
            self.head_dim
        )
        bias = self.pair_bias(pair_features).permute(0, 3, 1, 2)
        scores = scores + bias
        key_mask = ~agent_mask[:, None, None, :]
        scores = scores.masked_fill(key_mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.einsum("bhmn,bnhd->bmhd", weights, v)
        mixed = mixed.reshape(batch, count, self.d_model)
        hidden = hidden + self.dropout(self.out(mixed))
        hidden = hidden + self.dropout(self.ffn(self.norm2(hidden)))
        return hidden * agent_mask.float().unsqueeze(-1)


class AgentInteractionEncoder(nn.Module):
    """Geometry-biased dynamic agent token encoder."""

    def __init__(
        self,
        agent_dim: int = AGENT_FEATURE_DIM,
        d_model: int = 384,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.agent_in = nn.Linear(agent_dim, d_model)
        self.layers = nn.ModuleList(
            [
                BiasedSelfAttentionLayer(
                    d_model, heads, pair_dim=6, dropout=dropout
                )
                for _ in range(int(layers))
            ]
        )

    def forward(
        self, agent_features: torch.Tensor, agent_mask: torch.Tensor
    ) -> torch.Tensor:
        pair_features = pairwise_agent_geometry(agent_features)
        tokens = self.agent_in(agent_features)
        tokens = tokens * agent_mask.float().unsqueeze(-1)
        for layer in self.layers:
            tokens = layer(tokens, pair_features, agent_mask)
        return tokens


class VisualTokenEncoder(nn.Module):
    """Project a frozen visual/static feature vector into one token."""

    def __init__(self, input_dim: int, d_model: int) -> None:
        super().__init__()
        hidden = min(int(d_model), 256)
        self.net = nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float()).unsqueeze(1)


class HiMeSceneTokenizer(nn.Module):
    """Multi-granularity causal scene tokenizer."""

    def __init__(
        self,
        d_model: int = 384,
        dropout: float = 0.05,
        layers: int = 4,
        heads: int = 6,
        route_in_channels: int = 8,
        route_patch_size: int = 8,
        history_steps: int = 4,
        agent_dim: int = AGENT_FEATURE_DIM,
        agent_count: int = AGENT_COUNT,
        agent_layers: int = 2,
        visual_dim: int = 7055,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.agent_count = int(agent_count)
        self.visual_dim = int(visual_dim)
        self.route_encoder = RouteTokenEncoder(
            in_channels=route_in_channels,
            d_model=self.d_model,
            patch_size=route_patch_size,
        )
        self.ego_encoder = EgoTokenEncoder(
            d_model=self.d_model, history_steps=history_steps
        )
        self.agent_encoder = AgentInteractionEncoder(
            agent_dim=agent_dim,
            d_model=self.d_model,
            heads=max(1, heads // 2),
            layers=agent_layers,
            dropout=dropout,
        )
        self.visual_encoder = VisualTokenEncoder(
            input_dim=visual_dim, d_model=self.d_model
        )
        self.type_embedding = nn.Parameter(
            torch.randn(4, self.d_model) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=heads,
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
        self.pool_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.pool_score = nn.Linear(self.d_model, 1)

    def forward(
        self,
        route_bev: torch.Tensor,
        proprio: torch.Tensor,
        history: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        route_tokens = self.route_encoder(route_bev) + self.type_embedding[0]
        ego_tokens = self.ego_encoder(proprio, history) + self.type_embedding[1]
        agent_tokens = self.agent_encoder(
            agent_features, agent_mask
        ) + self.type_embedding[2]
        visual_token = self.visual_encoder(
            visual_features
        ) + self.type_embedding[3]
        tokens = torch.cat(
            [route_tokens, ego_tokens, agent_tokens, visual_token], dim=1
        )
        token_mask = torch.cat(
            [
                torch.ones(
                    route_tokens.shape[:2],
                    device=route_bev.device,
                    dtype=torch.bool,
                ),
                torch.ones(
                    ego_tokens.shape[:2],
                    device=route_bev.device,
                    dtype=torch.bool,
                ),
                agent_mask.bool(),
                torch.ones(
                    visual_token.shape[:2],
                    device=route_bev.device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )
        hidden = self.encoder(tokens, src_key_padding_mask=~token_mask)
        hidden = self.norm(hidden)
        pool_logits = self.pool_score(hidden).squeeze(-1)
        pool_logits = pool_logits.masked_fill(~token_mask, -1e9)
        pool_weights = torch.softmax(pool_logits, dim=-1)
        pooled = (pool_weights.unsqueeze(-1) * hidden).sum(dim=1)
        return {
            "tokens": hidden,
            "pooled": pooled,
            "token_mask": token_mask,
        }


class InteractionSchemaMemory(nn.Module):
    """Vector-quantized interaction-schema codebook."""

    def __init__(
        self,
        d_model: int = 384,
        count: int = 48,
        temperature: float = 0.1,
        commitment: float = 0.25,
    ) -> None:
        super().__init__()
        self.count = int(count)
        self.d_model = int(d_model)
        self.temperature = float(temperature)
        self.commitment = float(commitment)
        self.codebook = nn.Parameter(
            torch.randn(self.count, self.d_model) * 0.02
        )

    def forward(self, pooled: torch.Tensor) -> dict[str, torch.Tensor]:
        query = F.normalize(pooled, dim=-1)
        code = F.normalize(self.codebook, dim=-1)
        logits = query @ code.T / max(self.temperature, 1e-6)
        probabilities = torch.softmax(logits, dim=-1)
        soft_context = probabilities @ code
        hard_index = logits.argmax(dim=-1)
        hard_code = code[hard_index]
        vq_loss = F.mse_loss(pooled, hard_code.detach()) + self.commitment * (
            F.mse_loss(pooled.detach(), hard_code)
        )
        context = soft_context + (hard_code - soft_context).detach()
        usage = torch.bincount(
            hard_index, minlength=self.count
        ).float()
        usage = usage / usage.sum().clamp_min(1.0)
        entropy = float(
            (-(usage * torch.log(usage.clamp_min(1e-9))).sum())
            .detach()
            .cpu()
        )
        return {
            "schema_context": context,
            "schema_probs": probabilities,
            "vq_loss": vq_loss,
            "schema_entropy": entropy,
        }


class MemoryQueryEncoder(nn.Module):
    """Build normalized episodic-memory queries from scene and schema tokens."""

    def __init__(self, d_model: int = 384, out_dim: int | None = None) -> None:
        super().__init__()
        self.out_dim = int(out_dim or d_model)
        self.net = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.out_dim),
        )

    def forward(
        self, pooled: torch.Tensor, schema_context: torch.Tensor
    ) -> torch.Tensor:
        return F.normalize(
            self.net(torch.cat([pooled, schema_context], dim=-1)), dim=-1
        )


class MemoryValueDecoder(nn.Module):
    """Decode retrieved multi-modal memory tokens into a control residual."""

    def __init__(
        self,
        memory_dim: int = 18,
        hidden_dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        horizon: int = HORIZON,
        control_dim: int = CONTROL_DIM,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.memory_dim = int(memory_dim)
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.layers = int(layers)
        self.horizon = int(horizon)
        self.control_dim = int(control_dim)
        self.token_in = nn.Linear(self.memory_dim, self.hidden_dim)
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, self.hidden_dim) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=2 * self.hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=self.layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.out = nn.Linear(
            self.hidden_dim, self.horizon * self.control_dim
        )
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, memory_tokens: torch.Tensor) -> torch.Tensor:
        batch = int(memory_tokens.shape[0])
        tokens = self.token_in(memory_tokens)
        cls = self.cls_token.expand(batch, -1, -1)
        hidden = self.encoder(torch.cat([cls, tokens], dim=1))
        hidden = self.norm(hidden[:, 0])
        return self.out(hidden).reshape(
            batch, self.horizon, self.control_dim
        )

    def config_dict(self) -> dict:
        return {
            "memory_dim": self.memory_dim,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "layers": self.layers,
            "horizon": self.horizon,
            "control_dim": self.control_dim,
            "dropout": 0.05,
        }


class CoarseModeFlow(nn.Module):
    """Flow over a coarse maneuver latent."""

    def __init__(
        self,
        d_model: int = 384,
        mode_dim: int = 32,
        hidden_dim: int = 256,
        time_dim: int = 32,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.mode_dim = int(mode_dim)
        self.time_dim = int(time_dim)
        self.condition_in = nn.Linear(3 * d_model, d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.state_in = nn.Linear(mode_dim, d_model)
        self.net = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, mode_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        mode_state: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        time_features = sinusoidal_time_embedding(
            timesteps, self.time_dim
        )
        condition_hidden = self.condition_in(condition)
        time_hidden = self.time_mlp(time_features)
        state_hidden = self.state_in(mode_state)
        hidden = torch.cat(
            [
                state_hidden,
                condition_hidden,
                time_hidden,
            ],
            dim=-1,
        )
        return self.net(self.dropout(hidden))


class FineControlFlow(nn.Module):
    """Token-level flow over waypoint control primitives."""

    def __init__(
        self,
        d_model: int = 384,
        heads: int = 6,
        layers: int = 4,
        dropout: float = 0.05,
        mode_dim: int = 32,
        memory_dim: int = 18,
        horizon: int = HORIZON,
        time_dim: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.time_dim = int(time_dim)
        self.control_in = nn.Linear(CONTROL_DIM, d_model)
        self.memory_in = nn.Linear(memory_dim, d_model)
        self.mode_in = nn.Linear(mode_dim, d_model)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.horizon, d_model) * 0.02
        )
        self.type_embedding = nn.Parameter(
            torch.randn(3, d_model) * 0.02
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=heads,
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
        self.velocity_head = nn.Linear(self.d_model, CONTROL_DIM)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)

    def forward(
        self,
        control_state: torch.Tensor,
        timesteps: torch.Tensor,
        scene_tokens: torch.Tensor,
        memory_tokens: torch.Tensor,
        mode_latent: torch.Tensor,
    ) -> torch.Tensor:
        time_features = sinusoidal_time_embedding(
            timesteps, self.time_dim
        )
        time_hidden = self.time_mlp(time_features)[:, None, :]
        control_tokens = (
            self.control_in(control_state)
            + self.pos_embedding
            + self.type_embedding[0]
        )
        memory_tokens = (
            self.memory_in(memory_tokens) + self.type_embedding[1]
        )
        mode_token = (
            self.mode_in(mode_latent) + self.type_embedding[2]
        )[:, None, :]
        scene_tokens = scene_tokens + time_hidden
        tokens = torch.cat(
            [scene_tokens, memory_tokens, mode_token, control_tokens], dim=1
        )
        tokens = tokens + time_hidden
        hidden = self.norm(self.encoder(tokens))
        control_hidden = hidden[:, -self.horizon :]
        return self.velocity_head(control_hidden)

    def config_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "horizon": self.horizon,
            "time_dim": self.time_dim,
        }


class HiMeFlow(nn.Module):
    """Complete hierarchical interaction-memory flow model."""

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
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.mode_dim = int(mode_dim)
        self.dropout = float(dropout)
        self.scene_tokenizer = HiMeSceneTokenizer(
            d_model=self.d_model,
            dropout=dropout,
            layers=tokenizer_layers,
            heads=tokenizer_heads,
            route_in_channels=route_in_channels,
            route_patch_size=route_patch_size,
            history_steps=history_steps,
            agent_dim=agent_dim,
            agent_count=agent_count,
            visual_dim=visual_dim,
        )
        self.schema_memory = InteractionSchemaMemory(
            d_model=self.d_model, count=schema_count
        )
        self.memory_query = MemoryQueryEncoder(self.d_model)
        self.memory_value_decoder = MemoryValueDecoder(
            memory_dim=18,
            hidden_dim=int(memory_decoder_dim),
            heads=int(memory_decoder_heads),
            layers=int(memory_decoder_layers),
            dropout=dropout,
        )
        self.memory_context_encoder = nn.Sequential(
            nn.LayerNorm(18),
            nn.Linear(18, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.mode_encoder = nn.Sequential(
            nn.LayerNorm(HORIZON * CONTROL_DIM),
            nn.Linear(HORIZON * CONTROL_DIM, 128),
            nn.GELU(),
            nn.Linear(128, self.mode_dim),
        )
        self.coarse_flow = CoarseModeFlow(
            d_model=self.d_model,
            mode_dim=self.mode_dim,
            time_dim=time_dim,
            dropout=dropout,
        )
        self.fine_flow = FineControlFlow(
            d_model=self.d_model,
            heads=flow_heads,
            layers=flow_layers,
            dropout=dropout,
            mode_dim=self.mode_dim,
            time_dim=time_dim,
        )

    def encode_scene(
        self,
        route_bev: torch.Tensor,
        proprio: torch.Tensor,
        history: torch.Tensor,
        agent_features: torch.Tensor,
        agent_mask: torch.Tensor,
        visual_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        tokenized = self.scene_tokenizer(
            route_bev,
            proprio,
            history,
            agent_features,
            agent_mask,
            visual_features,
        )
        schema = self.schema_memory(tokenized["pooled"])
        query = self.memory_query(
            tokenized["pooled"], schema["schema_context"]
        )
        tokenized.update(schema)
        tokenized["memory_query"] = query
        return tokenized

    def encode_mode(self, control_residual: torch.Tensor) -> torch.Tensor:
        return self.mode_encoder(
            control_residual.reshape(len(control_residual), -1)
        )

    def memory_prior(self, memory_tokens: torch.Tensor) -> torch.Tensor:
        return self.memory_value_decoder(memory_tokens).reshape(
            len(memory_tokens), -1
        )

    def coarse_condition(
        self,
        scene_output: dict[str, torch.Tensor],
        memory_summary: torch.Tensor,
    ) -> torch.Tensor:
        memory_hidden = self.memory_context_encoder(memory_summary)
        return torch.cat(
            [
                scene_output["pooled"],
                scene_output["schema_context"],
                memory_hidden,
            ],
            dim=-1,
        )

    def config_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "tokenizer_layers": self.scene_tokenizer.encoder.num_layers,
            "tokenizer_heads": self.scene_tokenizer.encoder.layers[0].self_attn.num_heads,
            "flow_layers": self.fine_flow.encoder.num_layers,
            "flow_heads": self.fine_flow.encoder.layers[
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
            "time_dim": self.fine_flow.time_dim,
            "memory_decoder_dim": self.memory_value_decoder.hidden_dim,
            "memory_decoder_layers": self.memory_value_decoder.layers,
            "memory_decoder_heads": self.memory_value_decoder.heads,
        }

    @classmethod
    def load(cls, path: str, device: torch.device) -> "HiMeFlow":
        payload = torch.load(path, map_location=device, weights_only=False)
        config = payload.get("model_config", payload)
        model = cls(**config)
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model


def retrieve_episode_torch(
    query: torch.Tensor,
    bank_keys: torch.Tensor,
    bank_values: torch.Tensor,
    *,
    base_control: torch.Tensor,
    initial_speed: torch.Tensor,
    top_k: int = 8,
    temperature: float = 0.1,
    query_log_ids: torch.Tensor | None = None,
    bank_log_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Retrieve motion primitives, adapt to query speed and build memory tokens."""
    query = F.normalize(query, dim=-1)
    keys = F.normalize(bank_keys, dim=-1)
    similarity = query @ keys.T
    query_mean = similarity.mean(dim=-1)
    query_std = similarity.std(dim=-1, unbiased=False).clamp_min(1e-6)
    if query_log_ids is not None and bank_log_ids is not None:
        same_log = query_log_ids[:, None] == bank_log_ids[None, :]
        similarity = similarity.masked_fill(same_log, -1e9)
    k = min(int(top_k), keys.shape[0])
    values, indices = similarity.topk(k, dim=-1)
    weights = torch.softmax(
        values / max(float(temperature), 1e-6), dim=-1
    )
    batch = int(query.shape[0])
    retrieved_values = bank_values[indices].reshape(
        batch, k, HORIZON, CONTROL_DIM
    )
    speed = initial_speed.reshape(batch, 1)
    retrieved_control = decode_motion_values_torch(
        retrieved_values, speed
    ).reshape(batch, k, HORIZON * CONTROL_DIM)
    base = base_control.reshape(batch, 1, HORIZON * CONTROL_DIM)
    retrieved_residual = retrieved_control - base
    prior_residual = (
        weights.unsqueeze(-1) * retrieved_residual
    ).sum(dim=1)
    memory_tokens = torch.cat(
        [
            retrieved_residual,
            values.unsqueeze(-1),
            weights.unsqueeze(-1),
        ],
        dim=-1,
    )
    diff = retrieved_residual - prior_residual.unsqueeze(1)
    dispersion = torch.sqrt(
        (weights.unsqueeze(-1) * diff.pow(2)).sum(dim=(1, 2))
        + 1e-8
    )
    top1 = values[:, 0]
    weighted_score = (weights * values).sum(dim=-1)
    margin = (
        values[:, 0] - values[:, 1]
        if values.shape[1] > 1
        else torch.zeros_like(top1)
    )
    stats = torch.stack(
        [top1, weighted_score, margin, dispersion], dim=-1
    )
    entropy = -(
        weights * torch.log(weights.clamp_min(1e-8))
    ).sum(dim=-1) / math.log(float(k))
    z_top1 = (top1 - query_mean) / query_std
    z_weighted = (weighted_score - query_mean) / query_std
    return {
        "indices": indices,
        "scores": values,
        "weights": weights,
        "retrieved_values": bank_values[indices],
        "retrieved_control": retrieved_control,
        "retrieved_residual": retrieved_residual,
        "memory_tokens": memory_tokens,
        "prior_residual": prior_residual,
        "retrieval_stats": stats,
        "similarity_mean": query_mean,
        "similarity_std": query_std,
        "z_top1": z_top1,
        "z_weighted": z_weighted,
        "entropy": entropy,
        "top1_weight": weights[:, 0],
    }


def sample_control_residual(
    model: HiMeFlow,
    scene_output: dict[str, torch.Tensor],
    memory_tokens: torch.Tensor,
    prior_residual: torch.Tensor,
    base_control: torch.Tensor,
    *,
    steps: int = 4,
    init_t0: float = 0.5,
    residual_scale: float = 0.6,
    noise: torch.Tensor | None = None,
    mode_noise: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Sample coarse mode latent and fine control residual with memory initialization."""
    batch = int(base_control.shape[0])
    device = base_control.device
    horizon_residual = prior_residual.reshape(batch, HORIZON, CONTROL_DIM)
    memory_summary = memory_tokens.mean(dim=1)
    condition = model.coarse_condition(scene_output, memory_summary)
    prior_mode = model.encode_mode(horizon_residual)
    if mode_noise is None:
        mode_noise = torch.randn_like(prior_mode)
    t0 = float(max(0.0, min(1.0, float(init_t0))))
    mode_state = (1.0 - t0) * prior_mode + t0 * mode_noise
    times = torch.linspace(t0, 0.0, max(int(steps), 0) + 1, device=device)
    for index in range(max(int(steps), 0)):
        current_time = times[index]
        next_time = times[index + 1]
        velocity = model.coarse_flow(
            mode_state, current_time.expand(batch), condition
        )
        mode_state = mode_state - (current_time - next_time) * velocity
    if noise is None:
        noise = torch.randn_like(horizon_residual)
    control_state = (1.0 - t0) * horizon_residual + t0 * noise
    for index in range(max(int(steps), 0)):
        current_time = times[index]
        next_time = times[index + 1]
        velocity = model.fine_flow(
            control_state,
            current_time.expand(batch),
            scene_output["tokens"],
            memory_tokens,
            mode_state,
        )
        control_state = control_state - (current_time - next_time) * velocity
    scaled_residual = control_state * float(residual_scale)
    control = base_control.reshape(batch, HORIZON, CONTROL_DIM) + scaled_residual
    decoded = decode_control_torch(control)
    return {
        "control": control,
        "residual": scaled_residual,
        "decoded_pose": decoded,
        "mode_latent": mode_state,
        "memory_summary": memory_summary,
    }



