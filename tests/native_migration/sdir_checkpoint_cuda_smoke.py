"""Validate the copied SDIR checkpoint through the new native factory."""
from __future__ import annotations

import torch

from models.factory import build_model


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    model = build_model(
        backbone="sdir_official",
        use_diff=False,
        in_shape=(1, 128, 128),
        frames_in=5,
        frames_out=20,
        deterministic_params={
            "patch_size": 4,
            "hidden_size": 512,
            "num_heads": 4,
            "depth": 8,
            "frequency_stride": 16,
            "curriculum_alpha": 1.0,
            "curriculum_beta": 3.0,
            "pcpsd_weight": 0.01,
            "model_resolution": 128,
        },
        probabilistic_name="residual_diffusion",
        probabilistic_params={"base_channels": 8, "diffusion_steps": 8},
        probabilistic_sampling_steps=2,
    )
    model.load_deterministic_checkpoint(
        "/test1/wzq/Weather/diffcast_lengrui/artifacts/pretrained/"
        "sdir_source_5to20.pt"
    )
    device = torch.device("cuda:0")
    model = model.to(device).eval()
    history = torch.rand(1, 5, 1, 128, 128, device=device)
    with torch.no_grad():
        prediction, loss = model.predict(
            frames_in=history,
            compute_loss=False,
            T_out=20,
        )
    if prediction.shape != (1, 20, 1, 128, 128):
        raise RuntimeError(f"unexpected prediction shape: {tuple(prediction.shape)}")
    if loss is not None or not torch.isfinite(prediction).all():
        raise RuntimeError("SDIR composite returned an invalid result")
    print(
        "SDIR_CHECKPOINT_CUDA_OK",
        tuple(prediction.shape),
        f"peak_mib={torch.cuda.max_memory_allocated(device) / 1024**2:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
