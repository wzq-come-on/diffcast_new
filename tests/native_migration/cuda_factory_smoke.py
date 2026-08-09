"""Small CUDA smoke test for every migrated probabilistic head."""
from __future__ import annotations

import gc

import torch
from torch import nn

from models.deterministic import DeterministicLossOutput, register_backbone
from models.factory import build_model


class TinyCudaBackbone(nn.Module):
    def __init__(self, input_frames: int, output_frames: int) -> None:
        super().__init__()
        self.output_frames = output_frames
        self.gain = nn.Parameter(torch.tensor(0.9))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return (
            history[:, -1:]
            .expand(-1, self.output_frames, -1, -1, -1)
            .mul(self.gain)
            .clamp(0.0, 1.0)
        )

    def training_loss(
        self, history: torch.Tensor, target: torch.Tensor
    ) -> DeterministicLossOutput:
        prediction = self(history)
        return DeterministicLossOutput(
            loss=(prediction - target).abs().mean(),
            prediction=prediction,
        )


register_backbone("tiny_cuda_smoke", TinyCudaBackbone)


PARAMETERS = {
    "residual_diffusion": {"base_channels": 8, "diffusion_steps": 8},
    "universal_residual_diffusion": {"base_channels": 8, "diffusion_steps": 8},
    "udip": {
        "base_channels": 8,
        "diffusion_steps": 8,
        "registration_steps": 0,
        "reconstruction_timestep_max": 7,
    },
    "trajres_diffusion": {
        "segment_frames": 2,
        "base_channels": 8,
        "attention_heads": 2,
        "diffusion_steps": 8,
    },
    "rescasformer": {
        "image_size": 16,
        "patch_size": 4,
        "frame_hidden_size": 16,
        "frame_depth": 1,
        "frame_heads": 4,
        "sequence_hidden_size": 32,
        "sequence_depth": 1,
        "sequence_heads": 4,
        "gradient_checkpointing": False,
        "diffusion_steps": 8,
    },
    "temporal_residual_dit": {
        "image_size": 16,
        "patch_size": 4,
        "hidden_size": 16,
        "depth": 1,
        "num_heads": 4,
        "high_frequency_channels": 8,
        "gradient_checkpointing": False,
        "diffusion_steps": 8,
    },
}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    for name, params in PARAMETERS.items():
        model = build_model(
            backbone="tiny_cuda_smoke",
            use_diff=False,
            in_shape=(1, 16, 16),
            frames_in=2,
            frames_out=4,
            probabilistic_name=name,
            probabilistic_params=params,
            probabilistic_sampling_steps=2,
        ).to(device)
        history = torch.rand(1, 2, 1, 16, 16, device=device)
        target = torch.rand(1, 4, 1, 16, 16, device=device)
        prediction, loss = model.predict(
            frames_in=history,
            frames_gt=target,
            compute_loss=True,
            T_out=4,
        )
        if prediction.shape != target.shape or loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"{name} returned an invalid training result")
        loss.backward()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            sample, sample_loss = model.predict(
                frames_in=history,
                compute_loss=False,
                T_out=4,
            )
        if (
            sample.shape != target.shape
            or sample_loss is not None
            or not torch.isfinite(sample).all()
        ):
            raise RuntimeError(f"{name} returned an invalid sample")
        peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
        print(f"CUDA_OK {name} peak_mib={peak_mib:.1f}", flush=True)
        del model, history, target, prediction, loss, sample
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


if __name__ == "__main__":
    main()
