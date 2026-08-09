import torch
from torch import nn

from models.deterministic import (
    DeterministicLossOutput,
    checkpoint_backbone_spec,
    register_backbone,
)
from models.factory import build_model


class TinyDeterministic(nn.Module):
    def __init__(self, input_frames: int, output_frames: int, *, gain: float = 1.0) -> None:
        super().__init__()
        self.input_frames = input_frames
        self.output_frames = output_frames
        self.gain = nn.Parameter(torch.tensor(float(gain)))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return history[:, -1:].repeat(1, self.output_frames, 1, 1, 1) * self.gain

    def training_loss(
        self, history: torch.Tensor, target: torch.Tensor
    ) -> DeterministicLossOutput:
        prediction = self(history)
        loss = (prediction - target).abs().mean()
        return DeterministicLossOutput(
            loss=loss,
            prediction=prediction,
            metrics={"loss_tiny": loss.detach()},
        )


register_backbone("tiny_test_native", TinyDeterministic)


def test_new_factory_builds_a_registered_backbone() -> None:
    model = build_model(
        backbone="tiny_test_native",
        use_diff=False,
        in_shape=(1, 8, 8),
        frames_in=2,
        frames_out=3,
        deterministic_params={"gain": 0.5},
    )
    history = torch.rand(1, 2, 1, 8, 8)
    target = torch.rand(1, 3, 1, 8, 8)
    prediction, loss = model.predict(
        frames_in=history,
        frames_gt=target,
        compute_loss=True,
        T_out=3,
    )

    assert prediction.shape == target.shape
    assert loss is not None
    loss.backward()
    assert model.model.gain.grad is not None


def test_checkpoint_protocol_accepts_only_the_known_official_migration() -> None:
    params = {"patch_size": 4, "model_resolution": 128}
    assert checkpoint_backbone_spec(
        {
            "deterministic_backbone": "sdir_official",
            "deterministic_config": params,
        }
    ) == {"name": "sdir_official", "params": params}
    assert checkpoint_backbone_spec(
        {"deterministic_backbone": "sdir", "deterministic_config": params}
    ) is None
