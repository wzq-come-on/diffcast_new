#!/usr/bin/env python3
"""torch.profiler module compute profile with eager-mode backward attribution.

PyTorch eager-mode profiler does not automatically associate backward kernels
with their owning nn.Module.  This script solves that attribution issue by
capturing each high-level module call from the real 5->20 computation graph and
profiling its autograd.grad calculation against that call's inputs/parameters.
Thus module forward and backward CUDA work are separately visible in the trace.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile, record_function


def flatten_tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        result = []
        for item in value:
            result.extend(flatten_tensors(item))
        return result
    if isinstance(value, dict):
        result = []
        for item in value.values():
            result.extend(flatten_tensors(item))
        return result
    return []


class InstrumentedModule:
    def __init__(self, name: str, module: torch.nn.Module) -> None:
        self.name = name
        self.module = module
        self.calls: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        original_forward = module.forward

        def wrapped_forward(*args, **kwargs):
            with record_function(f"module/{self.name}/forward"):
                output = original_forward(*args, **kwargs)
            inputs = [tensor for tensor in flatten_tensors((args, kwargs)) if tensor.requires_grad]
            outputs = [tensor for tensor in flatten_tensors(output) if tensor.requires_grad]
            if outputs:
                self.calls.append((inputs, outputs))
            return output

        module.forward = wrapped_forward

    def clear(self) -> None:
        self.calls.clear()

    def profile_backward(self) -> None:
        parameters = [parameter for parameter in self.module.parameters() if parameter.requires_grad]
        for inputs, outputs in self.calls:
            # Inputs that need gradients plus module parameters exactly specify
            # the local backward work.  retain_graph is necessary because a
            # recurrent graph has calls from several instrumented modules.
            targets = inputs + parameters
            if not targets:
                continue
            with record_function(f"module/{self.name}/backward"):
                torch.autograd.grad(
                    outputs=outputs,
                    inputs=targets,
                    grad_outputs=[torch.ones_like(output) for output in outputs],
                    retain_graph=True,
                    allow_unused=True,
                )


def load_simvp(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    from models.simvp import get_model

    model = get_model(in_shape=(1, 128, 128), T_in=5, T_out=20)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload.get("model", payload)) if isinstance(payload, dict) else payload
    state = {key.removeprefix("module.").removeprefix("model."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device)


def load_phydnet(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    from models.deterministic.phydnet_external.model import ExternalPhyDNetForecast

    wrapper = ExternalPhyDNetForecast(
        input_frames=5, output_frames=20,
        root="/test1/wzq/Weather/PhyDNet", model_resolution=128,
    )
    wrapper.load_external_checkpoint(checkpoint)
    return wrapper.model.to(device)


def target_modules(kind: str, model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    if kind == "simvp":
        return {
            "spatial_encoder": model.enc,
            "temporal_translator": model.hid,
            "spatial_decoder": model.dec,
        }
    encoder = model.encoder
    return {
        "image_encoder": encoder.encoder_E,
        "physics_feature_encoder": encoder.encoder_Ep,
        "residual_feature_encoder": encoder.encoder_Er,
        "phycell_core": encoder.phycell.cell_list[0],
        "convlstm_layer1": encoder.convcell.cell_list[0],
        "convlstm_layer2": encoder.convcell.cell_list[1],
        "convlstm_layer3": encoder.convcell.cell_list[2],
        "physics_decoder": encoder.decoder_Dp,
        "residual_decoder": encoder.decoder_Dr,
        "image_decoder": encoder.decoder_D,
        "physics_constraint": model.k2m,
    }


def forward_loss(kind, model, history, target):
    if kind == "simvp":
        _prediction, loss = model.predict(history, frames_gt=target, compute_loss=True)
    else:
        _prediction, loss = model.predict(history, frames_gt=target, compute_loss=True, T_out=20)
    return loss


def device_time_us(event, self_time: bool = False) -> float:
    names = ("self_device_time_total", "self_cuda_time_total") if self_time else ("device_time_total", "cuda_time_total")
    for name in names:
        value = getattr(event, name, None)
        if value not in (None, 0):
            return float(value)
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("phydnet", "simvp"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--profile_steps", type=int, default=3)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    model = load_simvp(Path(args.checkpoint), device) if args.model == "simvp" else load_phydnet(Path(args.checkpoint), device)
    model.train()
    instruments = [InstrumentedModule(name, module) for name, module in target_modules(args.model, model).items()]
    history = torch.rand(args.batch_size, 5, 1, 128, 128, device=device)
    target = torch.rand(args.batch_size, 20, 1, 128, 128, device=device)
    # Stabilize cuDNN algorithms without retaining the warmup graph.
    for _ in range(args.warmup_steps):
        loss = forward_loss(args.model, model, history, target)
        loss.backward()
        model.zero_grad(set_to_none=True)
        for instrument in instruments:
            instrument.clear()
    torch.cuda.synchronize()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    losses = []
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(args.profile_steps):
            with record_function("profile_step/forward_loss"):
                loss = forward_loss(args.model, model, history, target)
            losses.append(float(loss.detach()))
            for instrument in instruments:
                instrument.profile_backward()
            # Drop retained recurrent graphs before the next profiling step.
            del loss
            for instrument in instruments:
                instrument.clear()
    torch.cuda.synchronize()
    prof.export_chrome_trace(str(output_dir / "trace.json"))
    rows = {}
    for event in prof.key_averages():
        if not event.key.startswith("module/"):
            continue
        rows[event.key.removeprefix("module/")] = {
            "calls": int(event.count),
            "cuda_total_ms": device_time_us(event) / 1000.0,
            "cuda_total_ms_per_profile_step": device_time_us(event) / 1000.0 / args.profile_steps,
            "cuda_self_ms": device_time_us(event, self_time=True) / 1000.0,
        }
    result = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "gpu": torch.cuda.get_device_name(device),
        "batch_size": args.batch_size,
        "input_output": "5_to_20_at_128x128",
        "profile_steps": args.profile_steps,
        "mean_loss": sum(losses) / len(losses),
        "module_ranges": rows,
        "method": "torch.profiler CUDA activity; direct forward scopes plus per-call autograd.grad local-backward scopes on the real computation graph.",
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "key_averages_cuda.txt").write_text(
        prof.key_averages().table(sort_by="self_device_time_total", row_limit=120), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
