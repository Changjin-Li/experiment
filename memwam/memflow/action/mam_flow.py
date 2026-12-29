"""Memory-anchored action flow generator with maneuver-prior injection.

The generator predicts a residual trajectory relative to the frozen base
action.  Retrieved maneuver-property memory tokens and the aggregated memory
prior are injected both as conditioning tokens and as the starting state of
rectified-flow integration, so a familiar scene starts close to its retrieved
human prior while an unfamiliar scene can fall back to noise or the base
trajectory.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_HORIZON = 8
ACTION_DIM = 3
TRAJECTORY_DIM = ACTION_HORIZON * ACTION_DIM


def sinusoidal_time_embedding(
    timesteps: torch.Tensor, dim: int = 32
) -> torch.Tensor:
    """Sinusoidal embedding of continuous flow time in ``[0, 1]``."""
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


class MAMFlowGenerator(nn.Module):
    """Conditional residual flow with prior initialization and memory tokens."""

    def __init__(
        self,
        context_dim: int,
        memory_dim: int = 26,
        trajectory_dim: int = TRAJECTORY_DIM,
        d_model: int = 192,
        heads: int = 4,
        layers: int = 3,
        dropout: float = 0.05,
        time_dim: int = 32,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.memory_dim = int(memory_dim)
        self.trajectory_dim = int(trajectory_dim)
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.time_dim = int(time_dim)
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(self.context_dim),
            nn.Linear(self.context_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.prior_encoder = nn.Sequential(
            nn.LayerNorm(self.trajectory_dim),
            nn.Linear(self.trajectory_dim, self.d_model),
            nn.GELU(),
        )
        self.memory_encoder = nn.Linear(self.memory_dim, self.d_model)
        self.state_encoder = nn.Linear(
            self.trajectory_dim + self.time_dim, self.d_model
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(self.time_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.type_embedding = nn.Parameter(
            torch.randn(4, self.d_model) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.heads,
            dim_feedforward=2 * self.d_model,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=self.layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.velocity_head = nn.Linear(self.d_model, self.trajectory_dim)
        self.x0_head = nn.Linear(self.d_model, self.trajectory_dim)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)
        nn.init.zeros_(self.x0_head.weight)
        nn.init.zeros_(self.x0_head.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        memory: torch.Tensor,
        prior: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = int(x_t.shape[0])
        time_features = sinusoidal_time_embedding(
            timesteps, self.time_dim
        )
        time_condition = self.time_encoder(time_features)[:, None, :]
        scene_token = (
            self.context_encoder(context) + self.type_embedding[0]
        )[:, None, :]
        prior_token = (
            self.prior_encoder(prior) + self.type_embedding[1]
        )[:, None, :]
        state_token = (
            self.state_encoder(torch.cat([x_t, time_features], dim=-1))
            + self.type_embedding[2]
        )[:, None, :]
        memory_tokens = (
            self.memory_encoder(memory) + self.type_embedding[3]
        )
        tokens = torch.cat(
            [scene_token, prior_token, state_token, memory_tokens], dim=1
        )
        tokens = tokens + time_condition
        encoded = self.norm(self.encoder(tokens))
        state_hidden = encoded[:, 2]
        return {
            "velocity": self.velocity_head(state_hidden),
            "x0": self.x0_head(state_hidden),
        }

    def config_dict(self) -> dict:
        return {
            "context_dim": self.context_dim,
            "memory_dim": self.memory_dim,
            "trajectory_dim": self.trajectory_dim,
            "d_model": self.d_model,
            "heads": self.heads,
            "layers": self.layers,
            "dropout": self.dropout,
            "time_dim": self.time_dim,
        }

    @classmethod
    def load(cls, path: str, device: torch.device) -> "MAMFlowGenerator":
        payload = torch.load(path, map_location=device, weights_only=False)
        config = payload.get("model_config", payload)
        model = cls(**config)
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model


def mam_flow_loss(
    outputs: dict[str, torch.Tensor],
    target_residual: torch.Tensor,
    noise: torch.Tensor,
    *,
    velocity_weight: float = 1.0,
    x0_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rectified-flow velocity loss plus direct residual reconstruction loss."""
    velocity_target = noise - target_residual
    velocity_loss = F.mse_loss(outputs["velocity"], velocity_target)
    x0_loss = F.smooth_l1_loss(
        outputs["x0"], target_residual, beta=0.05
    )
    total = (
        float(velocity_weight) * velocity_loss
        + float(x0_weight) * x0_loss
    )
    metrics = {
        "loss": float(total.detach()),
        "velocity_loss": float(velocity_loss.detach()),
        "x0_loss": float(x0_loss.detach()),
    }
    return total, metrics


@torch.no_grad()
def sample_mam_flow(
    model: MAMFlowGenerator,
    context: torch.Tensor,
    memory: torch.Tensor,
    prior: torch.Tensor,
    *,
    steps: int = 4,
    init_t0: float = 0.25,
    residual_scale: float = 1.0,
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Integrate the memory-initialized residual flow from ``init_t0`` to zero."""
    batch = int(context.shape[0])
    device = context.device
    if noise is None:
        noise = torch.randn(
            prior.shape,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
    t0 = float(max(0.0, min(1.0, float(init_t0))))
    state = (1.0 - t0) * prior + t0 * noise
    step_count = max(int(steps), 0)
    if step_count > 0 and t0 > 1e-6:
        times = torch.linspace(
            t0, 0.0, step_count + 1, device=device, dtype=torch.float32
        )
        for index in range(step_count):
            current_time = times[index]
            next_time = times[index + 1]
            timesteps = current_time.expand(batch)
            outputs = model(state, timesteps, context, memory, prior)
            state = state - (current_time - next_time) * outputs["velocity"]
    zero_time = torch.zeros(batch, device=device, dtype=torch.float32)
    final_outputs = model(state, zero_time, context, memory, prior)
    scale = float(residual_scale)
    return {
        "residual_flow": state * scale,
        "residual_x0": final_outputs["x0"] * scale,
    }
