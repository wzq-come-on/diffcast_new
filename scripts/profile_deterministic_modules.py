#!/usr/bin/env python3
"""Native torch.profiler module-level CUDA profile for deterministic nowcasters.

This diagnostic uses profiler ranges around non-overlapping high-level model
components and their full backward hooks. It exports a Chrome/TensorBoard trace
and a compact JSON summary.  It does not change model checkpoints or runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function


class ProfileRanges:
    def __init__(self, name: str, module: torch.nn.Module) -> None:
        self.name = name
        self._fwd: list[object] = []
        self._bwd: list[object] = []
        self.handles = [
            module.register_forward_pre_hook(self._forward_pre),
            module.register_forward_hook(self._forward_post),
            module.register_full_backward_pre_hook(self._backward_pre),
            module.register_full_backward_hook(self._backward_post),
        ]

    def _forward_pre(self, _module, _inputs) -> None:
        scope = record_function(f"module/{self.name}/forward")
        scope.__enter__()
        self._fwd.append(scope)

    def _forward_post(self, _module, _inputs, _output) -> None:
        self._fwd.pop().__exit__(None, None, None)

    def _backward_pre(self, _module, _grad_output) -> None:
        scope = record_function(f"module/{self.name}/backward")
        scope.__enter__()
        self._bwd.append(scope)

    def _backward_post(self, _module, _grad_input, _grad_output) -> None:
        self._bwd.pop().__exit__(None, None, None)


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
    # Profile tensor-returning recurrent cells instead of the list-returning
    # state containers; this makes their backward ranges visible to profiler.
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


def train_step(kind, model, optimizer, history, target):
    optimizer.zero_grad(set_to_none=True)
    with record_function("train_step/forward_loss"):
        if kind == "simvp":
            _prediction, loss = model.predict(history, frames_gt=target, compute_loss=True)
        else:
            _prediction, loss = model.predict(history, frames_gt=target, compute_loss=True, T_out=20)
    with record_function("train_step/backward"):
        loss.backward()
    with record_function("train_step/optimizer"):
        optimizer.step()
    return float(loss.detach())


def event_value(event, attribute: str) -> float:
    value = getattr(event, attribute, 0.0)
    return float(value) if value is not None else 0.0


def summary_from_profiler(prof, model_name: str, steps: int) -> dict:
    events = {item.key: item for item in prof.key_averages()}
    prefix = "module/"
    rows = {}
    for key, item in events.items():
        if not key.startswith(prefix):
            continue
        rows[key.removeprefix(prefix)] = {
            "calls": int(item.count),
            "cuda_total_ms": event_value(item, "cuda_time_total") / 1000.0,
            "cuda_self_ms": event_value(item, "self_cuda_time_total") / 1000.0,
            "cpu_total_ms": event_value(item, "cpu_time_total") / 1000.0,
            "cuda_total_ms_per_train_step": event_value(item, "cuda_time_total") / 1000.0 / steps,
            "self_cuda_memory_mb": event_value(item, "self_cuda_memory_usage") / (1024.0 ** 2),
        }
    train_scopes = {}
    for scope in ("train_step/forward_loss", "train_step/backward", "train_step/optimizer"):
        item = events.get(scope)
        if item is not None:
            train_scopes[scope] = {
                "cuda_total_ms": event_value(item, "cuda_time_total") / 1000.0,
                "cuda_total_ms_per_train_step": event_value(item, "cuda_time_total") / 1000.0 / steps,
                "cpu_total_ms": event_value(item, "cpu_time_total") / 1000.0,
            }
    return {
        "model": model_name,
        "profiled_train_steps": steps,
        "module_ranges": rows,
        "train_scopes": train_scopes,
        "note": "cuda_total_ms is inclusive CUDA time in the profiler range. Module ranges are selected to be non-overlapping at each level; values include every autoregressive recurrence.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", required=True)
    parser.add_argument("--model", choices=("phydnet", "simvp"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--profile_steps", type=int, default=10)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    checkpoint = Path(args.checkpoint)
    model = load_simvp(checkpoint, device) if args.model == "simvp" else load_phydnet(checkpoint, device)
    model.train()
    ranges = [ProfileRanges(name, module) for name, module in target_modules(args.model, model).items()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    history = torch.rand(args.batch_size, 5, 1, 128, 128, device=device)
    target = torch.rand(args.batch_size, 20, 1, 128, 128, device=device)
    for _ in range(args.warmup_steps):
        train_step(args.model, model, optimizer, history, target)
    torch.cuda.synchronize()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    losses = []
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for _ in range(args.profile_steps):
            losses.append(train_step(args.model, model, optimizer, history, target))
    torch.cuda.synchronize()
    prof.export_chrome_trace(str(output_dir / "trace.json"))
    result = summary_from_profiler(prof, args.model, args.profile_steps)
    result.update({
        "checkpoint": str(checkpoint),
        "batch_size": args.batch_size,
        "input_output": "5_to_20_at_128x128",
        "mean_loss": sum(losses) / len(losses),
        "gpu": torch.cuda.get_device_name(device),
    })
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "key_averages_cuda.txt").write_text(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=80), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
