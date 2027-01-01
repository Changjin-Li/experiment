"""Memory-conditioned Gaussian-mixture flow action prior for MemWAM."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import ConditionBlock, MultiHeadAttention, TimestepEmbedder


class SceneActionPrior(nn.Module):
    """Mixture-flow prior conditioned on scene, world registers and memories.

    Retrieved exemplar actions stay separate: each exemplar yields one learned
    Gaussian component (mean/log-std) and one mixture logit through attention
    interactions with the scene/world condition. The source distribution of
    flow matching is the resulting Gaussian mixture, so no action templates,
    anchor vocabularies or averaged memory values are used.
    """

    def __init__(
        self,
        *,
        d_model: int = 256,
        heads: int = 8,
        dropout: float = 0.05,
        blocks: int = 4,
        action_horizon: int = 8,
        action_dim: int = 3,
        condition_dim: int = 128,
        frequency_dim: int = 128,
        schedule_shift: float = 5.0,
        num_train_timesteps: int = 1000,
        component_hidden: int = 256,
        source_std: float = 0.35,
        mixture_weight: float = 0.1,
        winner_temperature: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.schedule_shift = float(schedule_shift)
        self.num_train_timesteps = int(num_train_timesteps)
        self.source_std = float(source_std)
        self.mixture_weight = float(mixture_weight)
        self.winner_temperature = float(winner_temperature)
        if int(condition_dim) != self.d_model:
            self.condition_projection = nn.Linear(
                int(condition_dim), self.d_model
            )
        else:
            self.condition_projection = nn.Identity()
        self.goal_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.goal_block = ConditionBlock(
            self.d_model,
            int(heads),
            ffn_dim=2 * self.d_model,
            dropout=float(dropout),
        )
        self.mixture_query = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.mixture_attention = MultiHeadAttention(
            self.d_model, int(heads), dropout=float(dropout)
        )
        self.exemplar_action_embedding = nn.Sequential(
            nn.LayerNorm(self.action_horizon * self.action_dim),
            nn.Linear(
                self.action_horizon * self.action_dim, self.d_model
            ),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.fallback_component_token = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )
        self.component_norm = nn.LayerNorm(self.d_model)
        self.component_mean_head = nn.Sequential(
            nn.Linear(self.d_model, int(component_hidden)),
            nn.GELU(approximate="tanh"),
            nn.Linear(
                int(component_hidden),
                self.action_horizon * self.action_dim,
            ),
        )
        self.mixture_score_head = nn.Sequential(
            nn.Linear(2 * self.d_model, int(component_hidden)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(component_hidden), 1),
        )
        self.action_embedding = nn.Sequential(
            nn.Linear(self.action_dim, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.d_model),
        )
        self.action_position = nn.Parameter(
            torch.randn(1, self.action_horizon, self.d_model) * 0.02
        )
        self.time_embedder = TimestepEmbedder(
            self.d_model, frequency_dim=int(frequency_dim)
        )
        self.blocks = nn.ModuleList(
            [
                ConditionBlock(
                    self.d_model,
                    int(heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                )
                for _ in range(max(int(blocks), 1))
            ]
        )
        self.output_norm = nn.LayerNorm(self.d_model)
        self.output_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.d_model, self.action_dim),
        )
        weight_min, weight_norm = self._weight_statistics()
        self.register_buffer(
            "weight_min", torch.tensor(weight_min, dtype=torch.float32)
        )
        self.register_buffer(
            "weight_norm", torch.tensor(weight_norm, dtype=torch.float32)
        )

    def _phi(self, u: torch.Tensor) -> torch.Tensor:
        return self.schedule_shift * u / (
            1.0 + (self.schedule_shift - 1.0) * u
        )

    def _weight_statistics(self) -> tuple[float, float]:
        steps = max(self.num_train_timesteps, 2)
        u_grid = torch.linspace(
            1.0, 0.0, steps + 1, dtype=torch.float64
        )[:-1]
        sigma_grid = self._phi(u_grid)
        y_grid = torch.exp(-2.0 * ((sigma_grid - 0.5)) ** 2)
        y_min = float(y_grid.min().item())
        norm_const = float((y_grid - y_min).mean().item())
        return y_min, max(norm_const, 1e-8)

    def training_weights(self, sigma: torch.Tensor) -> torch.Tensor:
        sigma = sigma.float()
        y = torch.exp(-2.0 * (sigma - 0.5) ** 2)
        return (y - self.weight_min.float()) / self.weight_norm.float()

    def sample_sigma(
        self, batch: int, device: torch.device
    ) -> torch.Tensor:
        u = torch.rand(batch, device=device, dtype=torch.float32)
        return self._phi(u)

    def _encode_exemplars(
        self, exemplar_actions: torch.Tensor
    ) -> torch.Tensor:
        batch = int(exemplar_actions.shape[0])
        count = int(exemplar_actions.shape[1])
        if count == 0:
            return exemplar_actions.new_zeros(
                batch, 0, self.d_model
            ).float()
        flat = exemplar_actions.float().reshape(
            batch * count, self.action_horizon * self.action_dim
        )
        return self.exemplar_action_embedding(flat).reshape(
            batch, count, self.d_model
        )

    def prepare(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None,
        exemplar_actions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        condition = self.condition_projection(
            condition_tokens.float()
        )
        batch = int(condition.shape[0])
        device = condition.device
        if condition_mask is None:
            mask = torch.ones(
                (batch, condition.shape[1]),
                device=device,
                dtype=torch.bool,
            )
        else:
            mask = condition_mask.to(device=device, dtype=torch.bool)
            if mask.shape[0] == 1 and batch > 1:
                mask = mask.expand(batch, -1)
        goal_query = self.goal_query.expand(batch, -1, -1)
        goal = self.goal_block(
            goal_query,
            memory_tokens=condition,
            memory_mask=mask,
        )
        mixture_query = self.mixture_query.expand(batch, -1, -1)
        query_vector = self.mixture_attention(
            mixture_query, condition, key_mask=mask
        ).squeeze(1)
        exemplar_embeddings = self._encode_exemplars(
            exemplar_actions
        )
        fallback = self.fallback_component_token.expand(batch, -1, -1)
        component_raw = torch.cat(
            [exemplar_embeddings, fallback], dim=1
        )
        components = self.component_norm(component_raw)
        count = int(components.shape[1])
        mean = self.component_mean_head(components).reshape(
            batch,
            count,
            self.action_horizon,
            self.action_dim,
        )
        query_expanded = query_vector[:, None, :].expand(
            batch, count, -1
        )
        scores = self.mixture_score_head(
            torch.cat([query_expanded, components], dim=-1)
        ).squeeze(-1)
        flow_condition = torch.cat([condition, goal], dim=1)
        flow_mask = torch.cat(
            [
                mask,
                torch.ones(
                    (batch, 1), device=device, dtype=torch.bool
                ),
            ],
            dim=1,
        )
        return {
            "condition": flow_condition,
            "condition_mask": flow_mask,
            "components": components,
            "mean": mean,
            "log_pi": F.log_softmax(scores.float(), dim=-1),
        }

    def _velocity(
        self,
        noisy_action: torch.Tensor,
        sigma: torch.Tensor,
        prepared: dict[str, torch.Tensor],
        selected_component: torch.Tensor,
    ) -> torch.Tensor:
        batch, horizon, _ = noisy_action.shape
        time = self.time_embedder(
            sigma.float().reshape(-1) * float(self.num_train_timesteps)
        ).reshape(batch, 1, self.d_model)
        tokens = (
            self.action_embedding(noisy_action.float())
            + self.action_position[:, :horizon]
            + time
            + selected_component.unsqueeze(1)
        )
        action_mask = torch.ones(
            (batch, horizon),
            device=tokens.device,
            dtype=torch.bool,
        )
        for block in self.blocks:
            tokens = block(
                tokens,
                memory_tokens=prepared["condition"],
                memory_mask=prepared["condition_mask"],
                self_mask=action_mask,
            )
        return self.output_head(self.output_norm(tokens))

    def forward(
        self,
        noisy_action: torch.Tensor,
        sigma: torch.Tensor,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None,
        exemplar_actions: torch.Tensor,
        component_index: torch.Tensor,
    ) -> torch.Tensor:
        prepared = self.prepare(
            condition_tokens, condition_mask, exemplar_actions
        )
        batch = int(noisy_action.shape[0])
        idx = torch.arange(
            batch, device=noisy_action.device
        )
        selected = prepared["components"][idx, component_index]
        return self._velocity(
            noisy_action, sigma, prepared, selected
        )

    def flow_loss(
        self,
        action_target: torch.Tensor,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None,
        exemplar_actions: torch.Tensor,
        *,
        noise: torch.Tensor | None = None,
        sigma: torch.Tensor | None = None,
        component_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target = action_target.float()
        batch = int(target.shape[0])
        device = target.device
        prepared = self.prepare(
            condition_tokens, condition_mask, exemplar_actions
        )
        mean = prepared["mean"]
        log_pi = prepared["log_pi"]
        components = prepared["components"]
        count = int(components.shape[1])
        if noise is None:
            noise = torch.randn_like(target)
        else:
            noise = noise.float().to(device)
        if sigma is None:
            sigma = self.sample_sigma(batch, device)
        else:
            sigma = sigma.float().to(device).reshape(-1)
        view = sigma.reshape(-1, 1, 1)
        weight = self.training_weights(sigma)
        if component_index is not None:
            component_index = component_index.to(device).long()
            source = (
                mean[
                    torch.arange(batch, device=device),
                    component_index,
                ]
                + self.source_std * noise
            )
            noisy = (1.0 - view) * target + view * source
            target_velocity = source - target
            selected = components[
                torch.arange(batch, device=device), component_index
            ]
            prediction = self._velocity(
                noisy, sigma, prepared, selected
            )
            error = F.mse_loss(
                prediction, target_velocity, reduction="none"
            ).mean(dim=(1, 2))
            flow = (error * weight).mean()
            return flow, {
                "flow": flow.detach(),
                "winner_flow": flow.detach(),
                "mixture_ce": torch.zeros((), device=device),
                "component_count": torch.tensor(float(count)),
            }
        flow_per_component = []
        for index in range(count):
            source = mean[:, index] + self.source_std * noise
            noisy = (1.0 - view) * target + view * source
            target_velocity = source - target
            prediction = self._velocity(
                noisy, sigma, prepared, components[:, index]
            )
            error = F.mse_loss(
                prediction, target_velocity, reduction="none"
            ).mean(dim=(1, 2))
            flow_per_component.append(error * weight)
        flow_matrix = torch.stack(
            flow_per_component, dim=1
        )
        flow = flow_matrix.mean(dim=1).mean()
        with torch.no_grad():
            target_prob = torch.softmax(
                -flow_matrix.detach() / self.winner_temperature,
                dim=-1,
            )
        mixture_ce = -(
            target_prob * log_pi
        ).sum(dim=-1).mean()
        loss = flow + self.mixture_weight * mixture_ce
        return loss, {
            "flow": flow.detach(),
            "mixture_ce": mixture_ce.detach(),
            "component_count": torch.tensor(float(count)),
        }

    @torch.no_grad()
    def mixture_weights(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None,
        exemplar_actions: torch.Tensor,
    ) -> torch.Tensor:
        prepared = self.prepare(
            condition_tokens, condition_mask, exemplar_actions
        )
        return prepared["log_pi"].exp()

    @torch.no_grad()
    def sample(
        self,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor | None,
        exemplar_actions: torch.Tensor,
        *,
        noise: torch.Tensor,
        steps: int = 8,
        start_sigma: float = 1.0,
        selection_noise: torch.Tensor | None = None,
        component_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prepared = self.prepare(
            condition_tokens, condition_mask, exemplar_actions
        )
        batch = int(condition_tokens.shape[0])
        device = condition_tokens.device
        log_pi = prepared["log_pi"]
        if component_index is None:
            if selection_noise is None:
                component_index = log_pi.argmax(dim=-1)
            else:
                uniform = (
                    selection_noise.float()
                    .to(device)
                    .clamp(1e-6, 1.0 - 1e-6)
                )
                gumbel = -torch.log(-torch.log(uniform))
                component_index = (
                    log_pi + gumbel
                ).argmax(dim=-1)
        else:
            component_index = component_index.to(device).long()
        idx = torch.arange(batch, device=device)
        mean = prepared["mean"][idx, component_index]
        selected_component = prepared["components"][idx, component_index]
        x = mean + self.source_std * noise.float().to(device).reshape_as(
            mean
        )
        count = max(int(steps), 1)
        start = float(start_sigma) / (
            self.schedule_shift
            - (self.schedule_shift - 1.0) * float(start_sigma)
        )
        u_grid = torch.linspace(
            1.0,
            0.0,
            count + 1,
            device=device,
            dtype=torch.float32,
        ) * start
        sigmas = self._phi(u_grid)
        for index in range(count):
            sigma = sigmas[index].expand(batch)
            velocity = self._velocity(
                x, sigma, prepared, selected_component
            )
            x = x + (sigmas[index + 1] - sigmas[index]) * velocity
        return x, component_index
