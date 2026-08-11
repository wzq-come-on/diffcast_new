from __future__ import annotations

import argparse
import json

import torch

from models.probabilistic.motion_residual_dit import MotionResidualDiffusionModel
from models.probabilistic.temporal_residual_dit import TemporalResidualDiffusionModel


PREFIX = "model.composer.probabilistic."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    hyperparameters = payload["hyper_parameters"]
    params = dict(hyperparameters["probabilistic_params"])
    baseline = TemporalResidualDiffusionModel(5, 20, **params)
    motion = MotionResidualDiffusionModel(5, 20, **params, freeze_base_model=True)
    probabilistic_state = {
        key.removeprefix(PREFIX): value
        for key, value in payload["state_dict"].items()
        if key.startswith(PREFIX)
    }
    baseline.load_state_dict(probabilistic_state, strict=True)
    missing, unexpected = motion.load_state_dict(probabilistic_state, strict=False)
    allowed = (".motion_encoder.", ".motion_fusers.")
    invalid_missing = [
        key for key in missing if not any(marker in key for marker in allowed)
    ]
    if unexpected or invalid_missing:
        raise RuntimeError(
            f"incompatible checkpoint: missing={invalid_missing}, unexpected={unexpected}"
        )

    device = torch.device(args.device)
    baseline = baseline.to(device).eval()
    motion = motion.to(device).eval()
    torch.manual_seed(19)
    history = torch.rand(1, 5, 1, 128, 128, device=device)
    trend = torch.rand(1, 20, 1, 128, 128, device=device)
    noisy = torch.randn_like(trend)
    timestep = torch.tensor([537], device=device)
    with torch.no_grad(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        expected = baseline.diffusion.denoiser(noisy, timestep, history, trend)
        actual = motion.diffusion.denoiser(noisy, timestep, history, trend)
    max_abs_error = float((expected - actual).abs().max())
    if max_abs_error != 0.0:
        raise RuntimeError(f"zero-init equivalence failed: {max_abs_error}")

    trainable = {
        name: parameter.numel()
        for name, parameter in motion.named_parameters()
        if parameter.requires_grad
    }
    if not trainable or any(
        "motion_encoder" not in name and "motion_fusers" not in name
        for name in trainable
    ):
        raise RuntimeError("adapter-only trainable parameter check failed")
    print(json.dumps({
        "status": "ok",
        "source_epoch": payload.get("epoch"),
        "source_step": payload.get("global_step"),
        "probabilistic_shared_tensors": len(probabilistic_state),
        "new_motion_tensors": len(missing),
        "zero_init_max_abs_error": max_abs_error,
        "trainable_motion_parameters": sum(trainable.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
