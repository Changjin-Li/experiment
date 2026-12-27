"""Downstream-PDM utility verifier for selecting among memory proposals."""

from __future__ import annotations

import torch
from torch import nn


class PDMVerifier(nn.Module):
    def __init__(
        self,
        *,
        slot_dim: int = 146,
        context_dim: int = 458,
        slot_count: int = 17,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 3,
        dropout: float = 0.1,
        num_outputs: int = 7,
        use_visual: bool = False,
        visual_dim: int = 3072,
        visual_tokens: int = 42,
        use_route_bev: bool = False,
        route_bev_channels: int = 8,
        route_bev_size: int = 32,
        decoder_layers: int = 4,
        visual_token_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.context_dim = int(context_dim)
        self.slot_count = int(slot_count)
        self.d_model = int(d_model)
        self.num_outputs = int(num_outputs)
        self.heads = int(heads)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.use_visual = bool(use_visual)
        self.visual_dim = int(visual_dim)
        self.visual_tokens = int(visual_tokens)
        self.use_route_bev = bool(use_route_bev)
        self.route_bev_channels = int(route_bev_channels)
        self.route_bev_size = int(route_bev_size)
        self.decoder_layers = int(decoder_layers)
        self.visual_token_dropout = float(visual_token_dropout)
        self.slot_proj = nn.Sequential(
            nn.LayerNorm(self.slot_dim),
            nn.Linear(self.slot_dim, self.d_model),
            nn.GELU(),
        )
        self.context_proj = nn.Sequential(
            nn.LayerNorm(self.context_dim),
            nn.Linear(self.context_dim, self.d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.slot_count + 1, self.d_model) * 0.02
        )
        self.type_embed = nn.Parameter(
            torch.randn(1, 2, self.d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.heads,
            dim_feedforward=4 * self.d_model,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=self.layers
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.GELU(),
            nn.Linear(128, self.num_outputs),
        )
        if self.use_visual:
            self.visual_norm = nn.LayerNorm(self.visual_dim)
            self.visual_proj = nn.Linear(self.visual_dim, self.d_model)
            self.visual_pos = nn.Parameter(
                torch.randn(1, self.visual_tokens, self.d_model) * 0.02
            )
        if self.use_route_bev:
            stride = max(self.route_bev_size // 8, 1)
            self.bev_encoder = nn.Sequential(
                nn.Conv2d(
                    self.route_bev_channels,
                    64,
                    kernel_size=4,
                    stride=4,
                    padding=0,
                ),
                nn.GELU(),
                nn.Conv2d(
                    64,
                    self.d_model,
                    kernel_size=2,
                    stride=stride // 2 if stride >= 2 else 1,
                    padding=0,
                ),
                nn.GELU(),
            )
            bev_grid = max(self.route_bev_size // 8, 1)
            self.bev_pos = nn.Parameter(
                torch.randn(1, bev_grid * bev_grid, self.d_model) * 0.02
            )
        self.scene_type = nn.Parameter(torch.randn(1, 3, self.d_model) * 0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.heads,
            dim_feedforward=4 * self.d_model,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=self.decoder_layers
        )
        self.decoder_norm = nn.LayerNorm(self.d_model)

    def config(self) -> dict:
        return {
            "slot_dim": self.slot_dim,
            "context_dim": self.context_dim,
            "slot_count": self.slot_count,
            "d_model": self.d_model,
            "heads": self.heads,
            "layers": self.layers,
            "dropout": self.dropout,
            "num_outputs": self.num_outputs,
            "use_visual": self.use_visual,
            "visual_dim": self.visual_dim,
            "visual_tokens": self.visual_tokens,
            "use_route_bev": self.use_route_bev,
            "route_bev_channels": self.route_bev_channels,
            "route_bev_size": self.route_bev_size,
            "decoder_layers": self.decoder_layers,
            "visual_token_dropout": self.visual_token_dropout,
        }

    def _scene_tokens(
        self,
        context_token: torch.Tensor,
        visual_tokens: torch.Tensor | None,
        route_bev: torch.Tensor | None,
    ) -> torch.Tensor:
        batch = context_token.shape[0]
        tokens = [context_token + self.scene_type[:, 2:3]]
        if self.use_visual:
            if visual_tokens is None:
                raise ValueError("visual tokens required")
            visual = visual_tokens.float()
            if self.training and self.visual_token_dropout > 0.0:
                keep = (
                    torch.rand(
                        batch,
                        self.visual_tokens,
                        1,
                        device=visual.device,
                    )
                    > self.visual_token_dropout
                ).float()
                visual = visual * keep / (1.0 - self.visual_token_dropout)
            visual = self.visual_proj(self.visual_norm(visual))
            visual = visual + self.visual_pos + self.scene_type[:, 0:1]
            tokens.append(visual)
        if self.use_route_bev:
            if route_bev is None:
                raise ValueError("route bev required")
            bev = self.bev_encoder(route_bev.float()).flatten(2).transpose(1, 2)
            bev = bev + self.bev_pos + self.scene_type[:, 1:2]
            tokens.append(bev)
        return torch.cat(tokens, dim=1)

    def forward(
        self,
        slot_features: torch.Tensor,
        context: torch.Tensor,
        slot_valid: torch.Tensor,
        visual_tokens: torch.Tensor | None = None,
        route_bev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = slot_features.shape[0]
        slots = self.slot_proj(slot_features) + self.pos_embed[:, : self.slot_count] + self.type_embed[:, 0:1]
        ctx = self.context_proj(context).unsqueeze(1) + self.pos_embed[:, self.slot_count : self.slot_count + 1] + self.type_embed[:, 1:2]
        tokens = torch.cat([slots, ctx], dim=1)
        valid = torch.cat(
            [
                slot_valid,
                torch.ones(batch, 1, dtype=torch.bool, device=slot_valid.device),
            ],
            dim=1,
        )
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        slot_out = self.norm(encoded[:, : self.slot_count])
        if self.use_visual or self.use_route_bev:
            scene = self._scene_tokens(
                encoded[:, self.slot_count :], visual_tokens, route_bev
            )
            slot_out = self.decoder(slot_out, scene)
            slot_out = self.decoder_norm(slot_out)
        return self.head(slot_out)
