"""Validate the migrated external PhyDNet loader inside the new model factory."""
from __future__ import annotations

import torch

from models.factory import build_model


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    model = build_model(
        backbone="phydnet_external",
        use_diff=False,
        in_shape=(1, 128, 128),
        frames_in=5,
        frames_out=20,
        deterministic_params={
            "root": "/test1/wzq/Weather/PhyDNet",
            "model_resolution": 128,
        },
        probabilistic_name="residual_diffusion",
        probabilistic_params={"base_channels": 8, "diffusion_steps": 8},
        probabilistic_sampling_steps=2,
    )
    model.load_deterministic_checkpoint(
        "/test1/wzq/Weather/PhyDNet/save/sevir_diffcast_setting/"
        "phydnet_sevir_5in20out_best.pth"
    )
    device = torch.device("cuda:0")
    model = model.to(device).eval()
    for module in model.modules():
        if hasattr(module, "device"):
            try:
                module.device = device
            except Exception:
                pass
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
        raise RuntimeError("external PhyDNet composite returned an invalid result")
    print(
        "EXTERNAL_PHYDNET_CUDA_OK",
        tuple(prediction.shape),
        f"peak_mib={torch.cuda.max_memory_allocated(device) / 1024**2:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
