"""Estimate per-lead residual normalization for a native SimVP checkpoint.

The output JSON is consumed by the Temporal Residual DiT probability head.
It intentionally loads a *native Lightning .ckpt* produced by diffcast_new,
not a legacy checkpoint, so the model contract remains self-contained.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.sevir import SEVIRH5Dataset
from models.factory import build_model


def runtime(device_name: str) -> tuple[torch.device, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        return torch.device("cuda", local_rank), rank, world_size
    return torch.device(device_name), rank, world_size


def load_native_simvp(checkpoint: str, device: torch.device, frames_in: int, frames_out: int, image_size: int):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise TypeError("native SimVP checkpoint must contain a state_dict")
    normalized = {
        str(key).removeprefix("module.").removeprefix("model."): value
        for key, value in state.items()
        if torch.is_tensor(value)
    }
    model = build_model(
        backbone="simvp",
        use_diff=False,
        in_shape=(1, image_size, image_size),
        frames_in=frames_in,
        frames_out=frames_out,
    ).to(device).eval().requires_grad_(False)
    missing, unexpected = model.load_state_dict(normalized, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "checkpoint is not a compatible native SimVP checkpoint: "
            f"missing={list(missing)[:8]}, unexpected={list(unexpected)[:8]}"
        )
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--frames-in", type=int, default=5)
    parser.add_argument("--frames-out", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if checkpoint.suffix != ".ckpt" or not checkpoint.is_file():
        raise FileNotFoundError("--checkpoint must point to an existing native Lightning .ckpt")
    device, rank, world_size = runtime(args.device)
    dataset = SEVIRH5Dataset(args.data, split="train", img_size=args.image_size, seq_len=args.frames_in + args.frames_out)
    indices = range(rank, len(dataset), world_size)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    model = load_native_simvp(
        str(checkpoint), device, args.frames_in, args.frames_out, args.image_size
    )
    total = torch.zeros(args.frames_out, device=device, dtype=torch.float64)
    total_square = torch.zeros_like(total)
    pixels = torch.zeros_like(total)
    samples = torch.zeros((), device=device, dtype=torch.float64)
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            history, target = batch[:, : args.frames_in], batch[:, args.frames_in :]
            prediction, _ = model.predict(history, compute_loss=False, T_out=args.frames_out)
            residual = (target - prediction).double()
            total += residual.sum(dim=(0, 2, 3, 4))
            total_square += residual.square().sum(dim=(0, 2, 3, 4))
            pixels += residual.shape[0] * residual.shape[2] * residual.shape[3] * residual.shape[4]
            samples += residual.shape[0]
    if world_size > 1:
        for tensor in (total, total_square, pixels, samples):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    if rank == 0:
        center = total / pixels
        scale = (total_square / pixels - center.square()).clamp_min(0).sqrt().clamp_min(1e-4)
        result = {
            "source": "new-framework train-split frozen SimVP residuals",
            "checkpoint": str(checkpoint),
            "split": "train",
            "samples": int(samples.item()),
            "center": center.cpu().tolist(),
            "scale": scale.cpu().tolist(),
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
