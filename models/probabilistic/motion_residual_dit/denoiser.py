from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..rescasformer.blocks import unpatchify_pixels
from ..temporal_residual_dit.denoiser import (
    TemporalResidualDenoiser,
    spatial_high_pass,
)
from .motion_encoder import MotionAdaLNFuser, MotionPatchEncoder


class MotionTemporalResidualDenoiser(TemporalResidualDenoiser):
    """Temporal Residual DiT with lead-aligned, zero-init motion modulation."""

    def __init__(self, *args: object, depth: int = 8, **kwargs: object) -> None:
        super().__init__(*args, depth=depth, **kwargs)
        self.motion_encoder = MotionPatchEncoder(self.hidden_size, self.patch_size)
        self.motion_fusers = nn.ModuleList(
            [MotionAdaLNFuser(self.hidden_size) for _ in range(int(depth))]
        )

    def prepare_sampling_condition(
        self,
        history: torch.Tensor,
        deterministic: torch.Tensor,
    ) -> torch.Tensor:
        """Compute motion once and reuse it throughout all DDIM steps."""

        return self.motion_encoder(history, deterministic)

    def forward(
        self,
        noisy_residual: torch.Tensor,
        timestep: torch.Tensor,
        history: torch.Tensor,
        deterministic: torch.Tensor,
        *,
        precomputed_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        expected_residual = (
            noisy_residual.ndim == 5
            and noisy_residual.shape[1] == self.output_frames
            and noisy_residual.shape[2] == 1
        )
        if not expected_residual or deterministic.shape != noisy_residual.shape:
            raise ValueError(
                "noisy residual and deterministic forecast must have "
                f"[B,{self.output_frames},1,H,W]"
            )
        if (
            history.ndim != 5
            or history.shape[1] != self.input_frames
            or history.shape[2] != 1
        ):
            raise ValueError(f"history must have [B,{self.input_frames},1,H,W]")
        height, width = noisy_residual.shape[-2:]
        if (height, width) != (self.image_size, self.image_size):
            raise ValueError(
                f"configured for {self.image_size}x{self.image_size}, "
                f"got {height}x{width}"
            )

        batch = noisy_residual.shape[0]
        leads = self.output_frames
        trend = deterministic.mul(2.0).sub(1.0)
        history_centered = history.mul(2.0).sub(1.0)
        motion = (
            self.motion_encoder(history, deterministic)
            if precomputed_condition is None
            else precomputed_condition
        )
        trend_2d = trend.reshape(batch * leads, 1, height, width)
        last_history = history_centered[:, -1:].expand(
            -1, leads, -1, -1, -1
        ).reshape(batch * leads, 1, height, width)
        paired = torch.cat(
            (
                noisy_residual.reshape(batch * leads, 1, height, width),
                trend_2d,
                spatial_high_pass(trend_2d),
                spatial_high_pass(last_history),
            ),
            dim=1,
        )
        patches = self.grid_size * self.grid_size
        tokens = self.future_patch_embed(paired).reshape(
            batch, leads, patches, self.hidden_size
        )
        tokens = (
            tokens
            + self.spatial_position.to(tokens.dtype)[:, None]
            + self.future_lead_embedding[:, :, None].to(tokens.dtype)
        )
        context = self._context_tokens(history_centered, trend)
        diffusion_condition = self.timestep_embed(timestep)
        lead_condition = self.future_lead_embedding.to(diffusion_condition.dtype)
        for block, motion_fuser in zip(self.blocks, self.motion_fusers):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(
                    block,
                    tokens,
                    context,
                    diffusion_condition,
                    lead_condition,
                    use_reentrant=False,
                )
            else:
                tokens = block(tokens, context, diffusion_condition, lead_condition)
            tokens = motion_fuser(tokens, motion.to(tokens.dtype))

        flat_tokens = tokens.reshape(batch * leads, patches, self.hidden_size)
        final_condition = (
            diffusion_condition[:, None] + lead_condition
        ).reshape(batch * leads, self.hidden_size)
        output_patches = self.final_layer(flat_tokens, final_condition)
        base = unpatchify_pixels(
            output_patches,
            patch_size=self.patch_size,
            channels=1,
            grid_height=self.grid_size,
            grid_width=self.grid_size,
        )
        high_frequency = self.high_frequency_head(paired)
        return (base + high_frequency).reshape(
            batch, leads, 1, height, width
        )
