from __future__ import annotations

from ..temporal_residual_dit.model import TemporalResidualDiffusionModel
from .denoiser import MotionTemporalResidualDenoiser


class MotionResidualDiffusionModel(TemporalResidualDiffusionModel):
    """Checkpoint-compatible Temporal Residual DiT with Motion AdaLN adapters."""

    def __init__(
        self,
        input_frames: int,
        output_frames: int,
        *,
        image_size: int = 128,
        patch_size: int = 4,
        hidden_size: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        high_frequency_channels: int = 48,
        gradient_checkpointing: bool = True,
        force_fp32_attention: bool = False,
        sdpa_backend: str = "auto",
        freeze_base_model: bool = True,
        **kwargs: object,
    ) -> None:
        super().__init__(
            input_frames,
            output_frames,
            image_size=image_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            high_frequency_channels=high_frequency_channels,
            gradient_checkpointing=gradient_checkpointing,
            force_fp32_attention=force_fp32_attention,
            sdpa_backend=sdpa_backend,
            **kwargs,
        )
        self.diffusion.denoiser = MotionTemporalResidualDenoiser(
            input_frames,
            output_frames,
            image_size=image_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            high_frequency_channels=high_frequency_channels,
            gradient_checkpointing=gradient_checkpointing,
            force_fp32_attention=force_fp32_attention,
            sdpa_backend=sdpa_backend,
        )
        self.freeze_base_model = bool(freeze_base_model)
        self.diffusion_config.update(
            {
                "name": "motion_residual_dit",
                "freeze_base_model": self.freeze_base_model,
                "motion_descriptor": "trend_delta_abs_accel_gradxy",
                "motion_fusion": "zero_init_adaln_after_temporal_block",
            }
        )
        if self.freeze_base_model:
            self.requires_grad_(False)
            self.diffusion.denoiser.motion_encoder.requires_grad_(True)
            self.diffusion.denoiser.motion_fusers.requires_grad_(True)
