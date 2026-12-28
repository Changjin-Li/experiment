"""Downstream-PDM utility verifier for selecting among memory proposals."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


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
        use_tavs: bool = False,
        tavs_grid_h: int = 6,
        tavs_grid_w: int = 7,
        image_width: float = 672.0,
        image_height: float = 384.0,
        camera_fx: float = 582.0,
        camera_fy: float = 582.0,
        camera_cx: float = 336.0,
        camera_cy: float = 192.0,
        camera_height: float = 1.5,
        use_world: bool = False,
        world_channels: int = 48,
        world_frames: int = 3,
        world_height: int = 24,
        world_width: int = 42,
        world_pool_h: int = 3,
        world_pool_w: int = 7,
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
        self.use_tavs = bool(use_tavs)
        self.tavs_grid_h = int(tavs_grid_h)
        self.tavs_grid_w = int(tavs_grid_w)
        self.image_width = float(image_width)
        self.image_height = float(image_height)
        self.camera_fx = float(camera_fx)
        self.camera_fy = float(camera_fy)
        self.camera_cx = float(camera_cx)
        self.camera_cy = float(camera_cy)
        self.camera_height = float(camera_height)
        self.use_world = bool(use_world)
        self.world_channels = int(world_channels)
        self.world_frames = int(world_frames)
        self.world_height = int(world_height)
        self.world_width = int(world_width)
        self.world_pool_h = int(world_pool_h)
        self.world_pool_w = int(world_pool_w)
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
        if self.use_tavs:
            self.tavs_proj = nn.Sequential(
                nn.LayerNorm(2 * self.d_model),
                nn.Linear(2 * self.d_model, self.d_model),
                nn.GELU(),
            )
        if self.use_world:
            self.world_proj = nn.Sequential(
                nn.LayerNorm(self.world_channels),
                nn.Linear(self.world_channels, self.d_model),
                nn.GELU(),
            )
            self.world_slot_proj = nn.Sequential(
                nn.LayerNorm(2 * self.d_model),
                nn.Linear(2 * self.d_model, self.d_model),
                nn.GELU(),
            )
            self.world_frame_pos = nn.Parameter(
                torch.randn(1, self.world_frames, 1, self.d_model) * 0.02
            )
            self.world_spatial_pos = nn.Parameter(
                torch.randn(1, 1, self.world_pool_h * self.world_pool_w, self.d_model)
                * 0.02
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
            "use_tavs": self.use_tavs,
            "tavs_grid_h": self.tavs_grid_h,
            "tavs_grid_w": self.tavs_grid_w,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "camera_fx": self.camera_fx,
            "camera_fy": self.camera_fy,
            "camera_cx": self.camera_cx,
            "camera_cy": self.camera_cy,
            "camera_height": self.camera_height,
            "use_world": self.use_world,
            "world_channels": self.world_channels,
            "world_frames": self.world_frames,
            "world_height": self.world_height,
            "world_width": self.world_width,
            "world_pool_h": self.world_pool_h,
            "world_pool_w": self.world_pool_w,
        }

    def _world_projected(self, world_tokens: torch.Tensor) -> torch.Tensor:
        batch = world_tokens.shape[0]
        frames = world_tokens.float().permute(0, 1, 4, 2, 3).reshape(
            batch * self.world_frames,
            self.world_channels,
            self.world_height,
            self.world_width,
        )
        pooled = F.adaptive_avg_pool2d(
            frames, (self.world_pool_h, self.world_pool_w)
        )
        pooled = pooled.reshape(
            batch,
            self.world_frames,
            self.world_channels,
            self.world_pool_h * self.world_pool_w,
        ).permute(0, 1, 3, 2)
        return self.world_proj(pooled)

    def _world_slot_tokens(
        self, slot_features: torch.Tensor, world_tokens: torch.Tensor
    ) -> torch.Tensor:
        batch = slot_features.shape[0]
        world = world_tokens.float()
        frames = world.permute(0, 1, 4, 2, 3).reshape(
            batch * self.world_frames,
            self.world_channels,
            self.world_height,
            self.world_width,
        )
        waypoints = (
            slot_features[:, :, :16].reshape(batch, self.slot_count, 8, 2) * 10.0
        )
        x = waypoints[..., 0].clamp_min(0.5)
        y = waypoints[..., 1]
        u = self.camera_cx - self.camera_fx * y / x
        v = self.camera_cy + self.camera_fy * self.camera_height / x
        col = u / self.image_width * 2.0 - 1.0
        row = v / self.image_height * 2.0 - 1.0
        grid = torch.stack([col, row], dim=-1)
        grid = grid[:, None].expand(
            batch, self.world_frames, self.slot_count, 8, 2
        ).reshape(batch * self.world_frames, self.slot_count * 8, 1, 2)
        sampled = F.grid_sample(
            frames, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        sampled = sampled.reshape(
            batch, self.world_frames, self.world_channels, self.slot_count, 8
        ).permute(0, 3, 4, 1, 2)
        times = torch.arange(1, 9, device=world.device, dtype=world.dtype) / 2.0
        frame_times = torch.linspace(
            0.0, 4.0, self.world_frames, device=world.device, dtype=world.dtype
        )
        weights = torch.zeros(
            8, self.world_frames, device=world.device, dtype=world.dtype
        )
        if self.world_frames == 1:
            weights[:, 0] = 1.0
        else:
            for f in range(self.world_frames - 1):
                lo = frame_times[f]
                hi = frame_times[f + 1]
                mid = (times >= lo) & (times <= hi)
                ratio = ((times - lo) / (hi - lo)).clamp(0.0, 1.0)
                weights[mid, f] = 1.0 - ratio[mid]
                weights[mid, f + 1] = ratio[mid]
            weights[times < frame_times[0], 0] = 1.0
            weights[times > frame_times[-1], -1] = 1.0
        sampled = (sampled * weights[None, None, :, :, None]).sum(dim=3)
        sampled = self.world_proj(sampled)
        valid = (
            (waypoints[..., 0] > 1.5)
            & (u >= 0.0)
            & (u <= self.image_width)
            & (v >= 0.0)
            & (v <= self.image_height)
        ).float().unsqueeze(-1)
        pooled = (sampled * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1.0)
        endpoint = sampled[:, :, -1, :] * valid[:, :, -1, :]
        return self.world_slot_proj(torch.cat([pooled, endpoint], dim=-1))

    def _scene_tokens(
        self,
        context_token: torch.Tensor,
        visual_tokens: torch.Tensor | None,
        route_bev: torch.Tensor | None,
        world_tokens: torch.Tensor | None = None,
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
        if self.use_world:
            if world_tokens is None:
                raise ValueError("world tokens required")
            world_tokens_projected = self._world_projected(world_tokens)
            world_tokens_projected = (
                world_tokens_projected
                + self.world_frame_pos
                + self.world_spatial_pos
            )
            tokens.append(world_tokens_projected.reshape(batch, -1, self.d_model))
        return torch.cat(tokens, dim=1)

    def _tavs_tokens(
        self, slot_features: torch.Tensor, visual_tokens: torch.Tensor
    ) -> torch.Tensor:
        batch = slot_features.shape[0]
        visual = self.visual_proj(self.visual_norm(visual_tokens.float()))
        visual_grid = visual.reshape(
            batch, self.tavs_grid_h, self.tavs_grid_w, self.d_model
        ).permute(0, 3, 1, 2)
        waypoints = (
            slot_features[:, :, :16].reshape(batch, self.slot_count, 8, 2) * 10.0
        )
        x = waypoints[..., 0].clamp_min(0.5)
        y = waypoints[..., 1]
        u = self.camera_cx - self.camera_fx * y / x
        v = self.camera_cy + self.camera_fy * self.camera_height / x
        col = u / self.image_width * 2.0 - 1.0
        row = v / self.image_height * 2.0 - 1.0
        grid = torch.stack([col, row], dim=-1).reshape(
            batch, self.slot_count * 8, 1, 2
        )
        sampled = F.grid_sample(
            visual_grid,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        sampled = sampled.reshape(
            batch, self.d_model, self.slot_count, 8
        ).permute(0, 2, 3, 1)
        valid = (
            (waypoints[..., 0] > 1.5)
            & (u >= 0.0)
            & (u <= self.image_width)
            & (v >= 0.0)
            & (v <= self.image_height)
        ).float().unsqueeze(-1)
        pooled = (sampled * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1.0)
        endpoint = sampled[:, :, -1, :] * valid[:, :, -1, :]
        return self.tavs_proj(torch.cat([pooled, endpoint], dim=-1))

    def forward(
        self,
        slot_features: torch.Tensor,
        context: torch.Tensor,
        slot_valid: torch.Tensor,
        visual_tokens: torch.Tensor | None = None,
        route_bev: torch.Tensor | None = None,
        world_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = slot_features.shape[0]
        slots = self.slot_proj(slot_features) + self.pos_embed[:, : self.slot_count] + self.type_embed[:, 0:1]
        if self.use_tavs:
            if visual_tokens is None:
                raise ValueError("visual tokens required for TAVS")
            slots = slots + self._tavs_tokens(slot_features, visual_tokens)
        if self.use_world:
            if world_tokens is None:
                raise ValueError("world tokens required")
            slots = slots + self._world_slot_tokens(slot_features, world_tokens)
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
        if self.use_visual or self.use_route_bev or self.use_world:
            scene = self._scene_tokens(
                encoded[:, self.slot_count :],
                visual_tokens,
                route_bev,
                world_tokens,
            )
            slot_out = self.decoder(slot_out, scene)
            slot_out = self.decoder_norm(slot_out)
        return self.head(slot_out)
