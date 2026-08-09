from __future__ import annotations

import torch
from torch import nn

from lightning_modules.lit_model import LitDiffCast
from models.deterministic import DeterministicLossOutput, register_backbone


class TinyOptimizerBackbone(nn.Module):
    def __init__(self, input_frames: int, output_frames: int) -> None:
        super().__init__()
        self.output_frames = output_frames
        self.gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return history[:, -1:].repeat(1, self.output_frames, 1, 1, 1) * self.gain

    def training_loss(
        self, history: torch.Tensor, target: torch.Tensor
    ) -> DeterministicLossOutput:
        prediction = self(history)
        return DeterministicLossOutput(
            loss=(prediction - target).abs().mean(),
            prediction=prediction,
        )


register_backbone("tiny_optimizer_groups", TinyOptimizerBackbone)


def test_joint_optimizer_preserves_separate_learning_rates() -> None:
    lit_model = LitDiffCast(
        backbone="tiny_optimizer_groups",
        use_diff=False,
        img_channel=1,
        img_size=8,
        frames_in=2,
        frames_out=2,
        lr=4e-4,
        min_lr=1e-5,
        lr_beta1=0.9,
        lr_beta2=0.999,
        weight_decay=1e-5,
        scheduler="constant",
        max_epochs=1,
        timesteps=8,
        sampling_timesteps=2,
        loss_alpha=0.5,
        pixel_scale=255.0,
        thresholds=[16],
        probabilistic_name="residual_diffusion",
        probabilistic_params={"base_channels": 8, "diffusion_steps": 8},
        freeze_deterministic=False,
        joint_training=True,
        deterministic_lr=1e-5,
        probabilistic_lr=4e-4,
    )
    optimizer = lit_model.configure_optimizers()
    groups = {group["name"]: group["lr"] for group in optimizer.param_groups}
    assert groups == {"deterministic": 1e-5, "probabilistic": 4e-4}
