from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..rescasformer.blocks import PatchEmbed2D


def _spatial_gradients(frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = frames.flatten(0, 1)
    gradient_x = F.pad(flat[..., 1:] - flat[..., :-1], (0, 1, 0, 0))
    gradient_y = F.pad(flat[..., 1:, :] - flat[..., :-1, :], (0, 0, 0, 1))
    return (
        gradient_x.unflatten(0, frames.shape[:2]),
        gradient_y.unflatten(0, frames.shape[:2]),
    )


def trend_motion_descriptor(
    history: torch.Tensor,
    trend: torch.Tensor,
) -> torch.Tensor:
    """Return dense, backbone-agnostic motion cues as [B,T,5,H,W]."""

    if history.ndim != 5 or trend.ndim != 5:
        raise ValueError("history and trend must have [B,T,C,H,W]")
    if history.shape[0] != trend.shape[0] or history.shape[2:] != trend.shape[2:]:
        raise ValueError("history and trend batch/channel/spatial shapes must match")
    if history.shape[1] < 2 or history.shape[2] != 1:
        raise ValueError("motion descriptor requires at least two single-channel history frames")

    previous = torch.cat((history[:, -1:], trend[:, :-1]), dim=1)
    velocity = trend - previous
    previous_velocity = torch.cat(
        (history[:, -1:] - history[:, -2:-1], velocity[:, :-1]),
        dim=1,
    )
    acceleration = velocity - previous_velocity
    gradient_x, gradient_y = _spatial_gradients(trend)
    return torch.cat(
        (velocity, velocity.abs(), acceleration, gradient_x, gradient_y),
        dim=2,
    )


class MotionPatchEncoder(nn.Module):
    """Encode dense trend motion once into lead-aligned DiT patch tokens."""

    def __init__(self, hidden_size: int, patch_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.patch_embed = PatchEmbed2D(5, self.hidden_size, patch_size)
        self.temporal_mix = nn.Conv3d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
            groups=self.hidden_size,
        )
        self.norm = nn.LayerNorm(self.hidden_size, eps=1e-6)
        self.projection = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, history: torch.Tensor, trend: torch.Tensor) -> torch.Tensor:
        descriptor = trend_motion_descriptor(history, trend)
        batch, leads, channels, height, width = descriptor.shape
        tokens = self.patch_embed(
            descriptor.reshape(batch * leads, channels, height, width)
        ).reshape(batch, leads, -1, self.hidden_size)
        grid = int(tokens.shape[2] ** 0.5)
        if grid * grid != tokens.shape[2]:
            raise ValueError("motion patch grid must be square")
        mixed = self.temporal_mix(
            tokens.reshape(batch, leads, grid, grid, self.hidden_size).permute(
                0, 4, 1, 2, 3
            )
        ).permute(0, 2, 3, 4, 1).reshape_as(tokens)
        return tokens + self.projection(self.norm(tokens + mixed))


class MotionAdaLNFuser(nn.Module):
    """Zero-initialized motion modulation applied after a temporal DiT block."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.to_scale_shift = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size * 2),
        )
        projection = self.to_scale_shift[-1]
        assert isinstance(projection, nn.Linear)
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        motion_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if tokens.shape != motion_tokens.shape:
            raise ValueError(
                "motion and DiT tokens must have identical [B,T,N,D] shapes"
            )
        scale, shift = self.to_scale_shift(motion_tokens).chunk(2, dim=-1)
        return tokens + scale * self.norm(tokens) + shift
