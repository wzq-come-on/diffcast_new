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
        unfreeze_dit_blocks: int = 0,
        motion_adapter_lr: float | None = None,
        dit_finetune_lr: float | None = None,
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
        self.unfreeze_dit_blocks = int(unfreeze_dit_blocks)
        if not self.freeze_base_model:
            raise ValueError(
                "motion_residual_dit requires freeze_base_model=true; use "
                "unfreeze_dit_blocks to selectively tune Temporal DiT blocks"
            )
        if not 0 <= self.unfreeze_dit_blocks <= depth:
            raise ValueError(
                "unfreeze_dit_blocks must be between 0 and the Temporal DiT depth"
            )
        self.motion_adapter_lr = (
            None if motion_adapter_lr is None else float(motion_adapter_lr)
        )
        self.dit_finetune_lr = (
            None if dit_finetune_lr is None else float(dit_finetune_lr)
        )
        if self.motion_adapter_lr is not None and self.motion_adapter_lr <= 0:
            raise ValueError("motion_adapter_lr must be positive")
        if self.dit_finetune_lr is not None and self.dit_finetune_lr <= 0:
            raise ValueError("dit_finetune_lr must be positive")
        self.diffusion_config.update(
            {
                "name": "motion_residual_dit",
                "freeze_base_model": self.freeze_base_model,
                "unfreeze_dit_blocks": self.unfreeze_dit_blocks,
                "motion_descriptor": "trend_delta_abs_accel_gradxy",
                "motion_fusion": "zero_init_adaln_after_temporal_block",
            }
        )
        self.requires_grad_(False)
        denoiser = self.diffusion.denoiser
        denoiser.motion_encoder.requires_grad_(True)
        denoiser.motion_fusers.requires_grad_(True)
        if self.unfreeze_dit_blocks:
            for block in denoiser.blocks[-self.unfreeze_dit_blocks:]:
                block.requires_grad_(True)

    def optimizer_parameter_groups(self, default_lr: float) -> list[dict[str, object]]:
        """Return disjoint adapter and selectively-unfrozen DiT optimizer groups."""

        denoiser = self.diffusion.denoiser
        motion_parameters = [
            parameter
            for module in (denoiser.motion_encoder, denoiser.motion_fusers)
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        groups: list[dict[str, object]] = [
            {
                "params": motion_parameters,
                "lr": self.motion_adapter_lr or float(default_lr),
                "name": "motion_adapter",
            }
        ]
        if self.unfreeze_dit_blocks:
            dit_parameters = [
                parameter
                for block in denoiser.blocks[-self.unfreeze_dit_blocks:]
                for parameter in block.parameters()
                if parameter.requires_grad
            ]
            groups.append(
                {
                    "params": dit_parameters,
                    "lr": self.dit_finetune_lr or float(default_lr),
                    "name": "dit_tail",
                }
            )
        return groups
