from __future__ import annotations

import torch
from torch import nn

from models.probabilistic import available_probabilistic_models, build_probabilistic
from models.probabilistic.motion_residual_dit import MotionResidualDiffusionModel
from models.probabilistic.temporal_residual_dit import TemporalResidualDiffusionModel


COMMON = {
    "image_size": 16,
    "patch_size": 4,
    "hidden_size": 16,
    "depth": 2,
    "num_heads": 4,
    "high_frequency_channels": 8,
    "gradient_checkpointing": False,
    "diffusion_steps": 8,
    "prediction_type": "v",
}


def test_motion_model_is_zero_init_equivalent_to_temporal_checkpoint() -> None:
    torch.manual_seed(7)
    baseline = TemporalResidualDiffusionModel(2, 4, **COMMON).eval()
    motion = MotionResidualDiffusionModel(2, 4, **COMMON).eval()
    missing, unexpected = motion.load_state_dict(baseline.state_dict(), strict=False)
    assert not unexpected
    assert missing
    assert all(
        ".motion_encoder." in key or ".motion_fusers." in key for key in missing
    )

    noisy = torch.randn(1, 4, 1, 16, 16)
    timestep = torch.tensor([5])
    history = torch.rand(1, 2, 1, 16, 16)
    trend = torch.rand(1, 4, 1, 16, 16)
    with torch.no_grad():
        expected = baseline.diffusion.denoiser(noisy, timestep, history, trend)
        actual = motion.diffusion.denoiser(noisy, timestep, history, trend)
    assert torch.equal(actual, expected)


def test_adapter_only_mode_and_motion_gradient() -> None:
    model = MotionResidualDiffusionModel(2, 4, **COMMON)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all("motion_encoder" in name or "motion_fusers" in name for name in trainable)

    history = torch.rand(1, 2, 1, 16, 16)
    trend = torch.rand(1, 4, 1, 16, 16)
    target = torch.rand_like(trend)
    model.training_loss(history, target, trend)["loss_gen"].backward()
    projections = [
        module.to_scale_shift[-1]
        for module in model.diffusion.denoiser.motion_fusers
    ]
    assert all(isinstance(module, nn.Linear) for module in projections)
    assert any(
        module.weight.grad is not None and torch.count_nonzero(module.weight.grad)
        for module in projections
    )


def test_motion_m3_unfreezes_only_the_requested_dit_tail() -> None:
    model = MotionResidualDiffusionModel(
        2,
        4,
        **COMMON,
        unfreeze_dit_blocks=1,
        motion_adapter_lr=1e-4,
        dit_finetune_lr=1e-5,
    )
    denoiser = model.diffusion.denoiser
    assert not any(parameter.requires_grad for parameter in denoiser.blocks[0].parameters())
    assert all(parameter.requires_grad for parameter in denoiser.blocks[1].parameters())
    assert not any(parameter.requires_grad for parameter in denoiser.high_frequency_head.parameters())
    groups = model.optimizer_parameter_groups(default_lr=3e-4)
    assert [group["name"] for group in groups] == ["motion_adapter", "dit_tail"]
    assert [group["lr"] for group in groups] == [1e-4, 1e-5]


def test_ddim_reuses_one_motion_encoding() -> None:
    model = MotionResidualDiffusionModel(2, 4, **COMMON).eval()
    calls = 0

    def count_calls(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
        nonlocal calls
        calls += 1

    handle = model.diffusion.denoiser.motion_encoder.register_forward_hook(count_calls)
    try:
        history = torch.rand(1, 2, 1, 16, 16)
        trend = torch.rand(1, 4, 1, 16, 16)
        model.sample(history, trend, ensemble_size=1, sampling_steps=4)
    finally:
        handle.remove()
    assert calls == 1


def test_motion_registry_entry() -> None:
    assert "motion_residual_dit" in available_probabilistic_models()
    model = build_probabilistic(
        "motion_residual_dit",
        input_frames=2,
        output_frames=4,
        params={**COMMON, "depth": 1},
    )
    assert isinstance(model, MotionResidualDiffusionModel)
