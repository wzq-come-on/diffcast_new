#!/usr/bin/env python3
"""Measure real training-step time of the major deterministic-model modules.

The timings are CUDA-event based and include repeated autoregressive calls.
It is intentionally a standalone diagnostic: it does not modify a run or a
checkpoint.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch


class ModuleTimer:
    """Collect forward and full-backward CUDA intervals for one leaf/group."""

    def __init__(self, name: str, module: torch.nn.Module) -> None:
        self.name = name
        self.enabled = True
        self._forward_starts: list[torch.cuda.Event] = []
        self._backward_starts: list[torch.cuda.Event] = []
        self.forward_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.backward_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.forward_calls = 0
        self.backward_calls = 0
        self.handles = [
            module.register_forward_pre_hook(self._forward_pre),
            module.register_forward_hook(self._forward_post),
            module.register_full_backward_pre_hook(self._backward_pre),
            module.register_full_backward_hook(self._backward_post),
        ]

    @staticmethod
    def _event() -> torch.cuda.Event:
        return torch.cuda.Event(enable_timing=True)

    def _forward_pre(self, _module, _inputs) -> None:
        if not self.enabled:
            return
        event = self._event()
        event.record()
        self._forward_starts.append(event)

    def _forward_post(self, _module, _inputs, _output) -> None:
        if not self.enabled:
            return
        event = self._event()
        event.record()
        self.forward_pairs.append((self._forward_starts.pop(), event))
        self.forward_calls += 1

    def _backward_pre(self, _module, _grad_output) -> None:
        if not self.enabled:
            return
        event = self._event()
        event.record()
        self._backward_starts.append(event)

    def _backward_post(self, _module, _grad_input, _grad_output) -> None:
        if not self.enabled:
            return
        event = self._event()
        event.record()
        self.backward_pairs.append((self._backward_starts.pop(), event))
        self.backward_calls += 1

    @staticmethod
    def _elapsed_ms(pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]]) -> float:
        return sum(start.elapsed_time(end) for start, end in pairs)

    def reset(self) -> None:
        self.forward_pairs.clear()
        self.backward_pairs.clear()
        self.forward_calls = 0
        self.backward_calls = 0

    def summary(self, measured_steps: int) -> dict:
        forward_ms = self._elapsed_ms(self.forward_pairs)
        backward_ms = self._elapsed_ms(self.backward_pairs)
        return {
            "forward_ms_per_step": forward_ms / measured_steps,
            "backward_ms_per_step": backward_ms / measured_steps,
            "forward_plus_backward_ms_per_step": (forward_ms + backward_ms) / measured_steps,
            "forward_calls_per_step": self.forward_calls / measured_steps,
            "backward_calls_per_step": self.backward_calls / measured_steps,
            "forward_ms_per_call": forward_ms / max(self.forward_calls, 1),
            "backward_ms_per_call": backward_ms / max(self.backward_calls, 1),
        }


def load_simvp(project_root: Path, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    from models.simvp import get_model

    model = get_model(in_shape=(1, 128, 128), T_in=5, T_out=20)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload.get("model", payload)) if isinstance(payload, dict) else payload
    state = {key.removeprefix("module.").removeprefix("model."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device)


def load_phydnet(project_root: Path, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    from models.deterministic.phydnet_external.model import ExternalPhyDNetForecast

    wrapper = ExternalPhyDNetForecast(
        input_frames=5,
        output_frames=20,
        root="/test1/wzq/Weather/PhyDNet",
        model_resolution=128,
    )
    wrapper.load_external_checkpoint(checkpoint)
    return wrapper.model.to(device)


def select_modules(model_name: str, model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    if model_name == "simvp":
        return {"spatial_encoder": model.enc, "temporal_translator": model.hid, "spatial_decoder": model.dec}
    encoder = model.encoder
    return {
        "image_encoder": encoder.encoder_E,
        "physics_feature_encoder": encoder.encoder_Ep,
        "residual_feature_encoder": encoder.encoder_Er,
        # The state containers return Python lists, which do not trigger a
        # reliable module backward hook.  Time their tensor-returning cells.
        "phycell_core": encoder.phycell.cell_list[0],
        "convlstm_layer1": encoder.convcell.cell_list[0],
        "convlstm_layer2": encoder.convcell.cell_list[1],
        "convlstm_layer3": encoder.convcell.cell_list[2],
        "physics_decoder": encoder.decoder_Dp,
        "residual_decoder": encoder.decoder_Dr,
        "image_decoder": encoder.decoder_D,
        "physics_constraint": model.k2m,
    }


def train_step(model_name: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, history, target) -> float:
    optimizer.zero_grad(set_to_none=True)
    if model_name == "simvp":
        _prediction, loss = model.predict(history, frames_gt=target, compute_loss=True)
    else:
        _prediction, loss = model.predict(history, frames_gt=target, compute_loss=True, T_out=20)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def benchmark(args: argparse.Namespace) -> dict:
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    root = Path(args.project_root)
    checkpoint = Path(args.checkpoint)
    if args.model == "simvp":
        model = load_simvp(root, checkpoint, device)
    else:
        model = load_phydnet(root, checkpoint, device)
    model.train()
    timers = [ModuleTimer(name, module) for name, module in select_modules(args.model, model).items()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    history = torch.rand(args.batch_size, 5, 1, 128, 128, device=device)
    target = torch.rand(args.batch_size, 20, 1, 128, 128, device=device)

    # Warmup graph/cuDNN caches and optimizer state outside the measurement.
    for _ in range(args.warmup_steps):
        train_step(args.model, model, optimizer, history, target)
    torch.cuda.synchronize()

    # Reference time without active module hooks, so the result remains a
    # useful estimate of a normal training loop rather than a profiler-only
    # number.
    for timer in timers:
        timer.enabled = False
    baseline_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    for _ in range(args.measure_steps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        train_step(args.model, model, optimizer, history, target)
        end.record()
        baseline_pairs.append((start, end))
    torch.cuda.synchronize()
    baseline_ms = sum(start.elapsed_time(end) for start, end in baseline_pairs) / args.measure_steps
    for timer in timers:
        timer.enabled = True
        timer.reset()

    whole_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    losses = []
    for _ in range(args.measure_steps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        losses.append(train_step(args.model, model, optimizer, history, target))
        end.record()
        whole_pairs.append((start, end))
    torch.cuda.synchronize()
    total_ms = sum(start.elapsed_time(end) for start, end in whole_pairs) / args.measure_steps
    modules = {timer.name: timer.summary(args.measure_steps) for timer in timers}
    grouped_ms = sum(item["forward_plus_backward_ms_per_step"] for item in modules.values())
    for item in modules.values():
        item["share_of_measured_step_pct"] = 100.0 * item["forward_plus_backward_ms_per_step"] / total_ms
        item["share_within_profiled_modules_pct"] = 100.0 * item["forward_plus_backward_ms_per_step"] / grouped_ms
    return {
        "model": args.model,
        "checkpoint": str(checkpoint),
        "device": torch.cuda.get_device_name(device),
        "batch_size": args.batch_size,
        "input_output": "5_to_20_at_128x128",
        "warmup_steps": args.warmup_steps,
        "measure_steps": args.measure_steps,
        "total_train_step_ms": total_ms,
        "total_train_step_per_sec": 1000.0 / total_ms,
        "reference_train_step_ms_without_module_hooks": baseline_ms,
        "reference_train_step_per_sec_without_module_hooks": 1000.0 / baseline_ms,
        "mean_loss": sum(losses) / len(losses),
        "module_times": modules,
        "note": "Module values include all repeated autoregressive calls. Their sum is not expected to equal the step total because loss, optimizer, framework overhead, and shared autograd work are outside these module scopes.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", required=True)
    parser.add_argument("--model", choices=("simvp", "phydnet"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--measure_steps", type=int, default=30)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = benchmark(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
