from __future__ import annotations

import torch
from pathlib import Path
from torch import nn

from models.composer import ForecastComposer
from models.deterministic import DeterministicLossOutput, register_backbone
from models.factory import build_model
from models.probabilistic import available_probabilistic_models, build_probabilistic


class TinyDeterministic(nn.Module):
    def __init__(self, input_frames: int = 2, output_frames: int = 2) -> None:
        super().__init__()
        self.output_frames = output_frames
        self.gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return (
            history[:, -1:].repeat(1, self.output_frames, 1, 1, 1) * self.gain
        )

    def training_loss(
        self, history: torch.Tensor, target: torch.Tensor
    ) -> DeterministicLossOutput:
        prediction = self(history)
        return DeterministicLossOutput(
            loss=(prediction - target).abs().mean(),
            prediction=prediction,
        )


register_backbone("tiny_composition_native", TinyDeterministic)


class TinyProbabilistic(nn.Module):
    def training_loss(self, history, target, trend):
        return {"loss_gen": (trend - target).square().mean(), "clean_prediction": trend - trend}

    @torch.no_grad()
    def sample(self, history, trend, *, ensemble_size=1, sampling_steps=20, guidance_factory=None):
        return trend.unsqueeze(1).repeat(1, ensemble_size, 1, 1, 1, 1)


def test_composer_passes_trend_between_components() -> None:
    composer = ForecastComposer(TinyDeterministic(), TinyProbabilistic())
    history = torch.zeros(2, 3, 1, 4, 4)
    target = torch.ones(2, 2, 1, 4, 4)
    result = composer.training_loss(history, target)
    assert result["trend"].shape == target.shape
    assert composer.sample(history, ensemble_size=3).shape == (2, 3, 2, 1, 4, 4)


def test_residual_diffusion_is_config_selectable() -> None:
    assert "residual_diffusion" in available_probabilistic_models()
    model = build_probabilistic(
        "residual_diffusion",
        input_frames=2,
        output_frames=2,
        params={"base_channels": 8, "diffusion_steps": 8},
    )
    assert model.diffusion.diffusion_steps == 8


def test_universal_residual_diffusion_uses_fixed_residual_coordinates() -> None:
    model = build_probabilistic(
        "universal_residual_diffusion",
        input_frames=2,
        output_frames=2,
        params={"base_channels": 8, "diffusion_steps": 8},
    )
    assert torch.allclose(model.diffusion.residual_center, torch.zeros_like(model.diffusion.residual_center))
    assert torch.allclose(model.diffusion.residual_scale, torch.ones_like(model.diffusion.residual_scale))


def test_new_factory_composes_registered_backbone_and_probability() -> None:
    model = build_model(
        backbone="tiny_composition_native",
        use_diff=False,
        in_shape=(1, 8, 8),
        frames_in=2,
        frames_out=2,
        probabilistic_name="residual_diffusion",
        probabilistic_params={
            "base_channels": 8,
            "diffusion_steps": 8,
            "prediction_type": "v",
        },
    )
    assert model.composer.deterministic_name == "tiny_composition_native"
    assert model.composer.diffusion.prediction_type == "v"

    history = torch.rand(1, 2, 1, 8, 8)
    target = torch.rand(1, 2, 1, 8, 8)
    prediction, loss = model.predict(
        frames_in=history,
        frames_gt=target,
        compute_loss=True,
        T_out=2,
    )
    assert prediction.shape == target.shape
    assert loss is not None and torch.isfinite(loss)


def test_new_factory_joint_training_accepts_generic_loss_gen() -> None:
    model = build_model(
        backbone="tiny_composition_native",
        use_diff=False,
        in_shape=(1, 8, 8),
        frames_in=2,
        frames_out=2,
        probabilistic_name="residual_diffusion",
        probabilistic_params={"base_channels": 8, "diffusion_steps": 8},
        freeze_deterministic=False,
        joint_training=True,
    )
    history = torch.rand(1, 2, 1, 8, 8)
    target = torch.rand(1, 2, 1, 8, 8)
    _, loss = model.predict(
        frames_in=history,
        frames_gt=target,
        compute_loss=True,
        T_out=2,
    )
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.composer.deterministic.model.gain.grad is not None


def test_composite_factory_selects_a_frozen_backbone_pool(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tiny.pt"
    source = TinyDeterministic(2, 2)
    torch.save({"deterministic": source.state_dict()}, checkpoint)
    model = build_model(
        backbone="pool",
        use_diff=False,
        in_shape=(1, 8, 8),
        frames_in=2,
        frames_out=2,
        deterministic_params={
            "selection": "round_robin",
            "members": [
                {
                    "name": "tiny_composition_native",
                    "params": {},
                    "checkpoint": str(checkpoint),
                },
            ],
        },
        probabilistic_name="universal_residual_diffusion",
        probabilistic_params={"base_channels": 8, "diffusion_steps": 8},
        freeze_deterministic=True,
    )
    assert model.composer.select_backbone_for_step(0, 42) == "tiny_composition_native"
    assert all(
        not parameter.requires_grad
        for parameter in model.composer.deterministic.parameters()
    )
