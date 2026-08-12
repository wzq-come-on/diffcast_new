"""Rank-zero model/statistics summary for new-framework experiments.

The callback is deliberately diagnostic-only: it never changes model state,
optimizers, schedulers, or losses.  FLOPs are measured in inference mode on
the fixed protocol requested by the project (B=1, 5 input frames, 20 output
frames, 128x128) and use the 2-FLOPs-per-MAC convention for Linear/Conv and
attention matrix products.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import pytorch_lightning as pl
import torch
from torch import nn


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _param_stats(module: nn.Module | None) -> dict[str, float] | None:
    if module is None:
        return None
    params = list(module.parameters())
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    return {
        "total_params_m": round(total / 1e6, 6),
        "trainable_params_m": round(trainable / 1e6, 6),
    }


class _FlopCounter:
    """Count common dense operators and explicit attention matmuls."""

    def __init__(self) -> None:
        self.total = 0.0
        self.by_kind: dict[str, float] = defaultdict(float)
        self.handles: list[Any] = []

    @staticmethod
    def _numel(value: Any) -> int:
        return int(value.numel()) if torch.is_tensor(value) else 0

    def _linear(self, module: nn.Linear, _inputs: tuple[Any, ...], output: Any) -> None:
        flops = float(2 * self._numel(output) * module.in_features)
        self.total += flops
        self.by_kind["linear"] += flops

    def _conv(self, module: nn.modules.conv._ConvNd, _inputs: tuple[Any, ...], output: Any) -> None:
        output_numel = self._numel(output)
        kernel = 1
        for size in module.kernel_size:
            kernel *= int(size)
        flops = float(2 * output_numel * (module.in_channels // module.groups) * kernel)
        self.total += flops
        self.by_kind["convolution"] += flops

    def _attention(self, module: nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
        if not inputs or not torch.is_tensor(inputs[0]) or inputs[0].ndim != 3:
            return
        query = inputs[0]
        batch, query_tokens, hidden = map(int, query.shape)
        class_name = module.__class__.__name__.lower()
        if class_name == "crossattention" and len(inputs) > 1 and torch.is_tensor(inputs[1]):
            context_tokens = int(inputs[1].shape[1])
        else:
            context_tokens = query_tokens
        # QK^T and AV: two matrix products, each 2 FLOPs/MAC.
        flops = float(4 * batch * query_tokens * context_tokens * hidden)
        self.total += flops
        self.by_kind["attention_matmul"] += flops

    def attach(self, module: nn.Module) -> None:
        for child in module.modules():
            if isinstance(child, nn.Linear):
                self.handles.append(child.register_forward_hook(self._linear))
            elif isinstance(child, nn.modules.conv._ConvNd):
                self.handles.append(child.register_forward_hook(self._conv))
            elif child.__class__.__name__.lower() in {"selfattention", "crossattention"}:
                self.handles.append(child.register_forward_hook(self._attention))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _autocast_context(trainer: pl.Trainer, device: torch.device):
    precision = str(getattr(trainer, "precision", "32"))
    if device.type != "cuda":
        return nullcontext()
    if "bf16" in precision:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if "16" in precision:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _profile_module(
    module: nn.Module,
    forward_fn: Callable[[], Any],
    trainer: pl.Trainer,
) -> dict[str, Any]:
    device = next(module.parameters(), torch.empty(0)).device
    was_training = module.training
    counter = _FlopCounter()
    counter.attach(module)
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        module.eval()
        with torch.inference_mode(), _autocast_context(trainer, device):
            forward_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result = {
            "status": "ok",
            "gflops": round(counter.total / 1e9, 6),
            "by_kind_gflops": {
                key: round(value / 1e9, 6) for key, value in sorted(counter.by_kind.items())
            },
            "convention": "2 FLOPs per MAC; excludes norm/activation/elementwise kernels",
        }
    except Exception as exc:  # profiling must never stop a training run
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        counter.close()
        module.train(was_training)
    return result


def _model_components(model: nn.Module) -> tuple[nn.Module, nn.Module | None]:
    composer = getattr(model, "composer", None)
    if composer is not None:
        return composer.deterministic, composer.probabilistic
    # Legacy DiffCast keeps the deterministic model in ``backbone_net`` and
    # the denoiser in ``model`` rather than using ForecastComposer.
    backbone = getattr(model, "backbone_net", None)
    denoiser = getattr(model, "model", None)
    if isinstance(backbone, nn.Module) and isinstance(denoiser, nn.Module):
        return backbone, denoiser
    return model, None


def _forecast_forward(module: nn.Module, history: torch.Tensor, frames_out: int) -> Any:
    """Run the deterministic inference path across native and migrated backbones."""
    inference = getattr(module, "inference", None)
    if callable(inference):
        return inference(history)
    predict = getattr(module, "predict", None)
    if callable(predict):
        output = predict(
            frames_in=history,
            compute_loss=False,
            T_out=frames_out,
        )
        return output[0] if isinstance(output, tuple) else output
    return module(history)


class RunSummaryCallback(pl.Callback):
    """Persist model, FLOPs, timing, and GPU-hour metadata on rank zero."""

    def __init__(
        self,
        *,
        summary_path: str | Path,
        experiment: Mapping[str, Any],
        frames_in: int,
        frames_out: int,
        channels: int,
        image_height: int,
        image_width: int,
        sampling_steps: int | None,
        resume_path: str | None,
        summary_interval_steps: int = 100,
        profile_flops: bool = True,
        timing_warmup_steps: int = 10,
        timing_sync_cuda: bool = False,
    ) -> None:
        super().__init__()
        self.summary_path = Path(summary_path)
        self.experiment = dict(experiment)
        self.protocol = {
            "batch_size": 1,
            "frames_in": int(frames_in),
            "frames_out": int(frames_out),
            "channels": int(channels),
            "image_height": int(image_height),
            "image_width": int(image_width),
        }
        self.sampling_steps = int(sampling_steps) if sampling_steps is not None else None
        self.resume_path = str(resume_path) if resume_path else None
        self.summary_interval_steps = max(1, int(summary_interval_steps))
        self.profile_flops = bool(profile_flops)
        self.timing_warmup_steps = max(0, int(timing_warmup_steps))
        self.timing_sync_cuda = bool(timing_sync_cuda)
        self._summary: dict[str, Any] = {}
        self._session_wall_start = 0.0
        self._batch_start = 0.0
        self._active_train_seconds = 0.0
        self._previous_wall_seconds = 0.0
        self._previous_active_seconds = 0.0
        self._last_written_step = -1
        self._session_start_step = 0
        self._session_batch_count = 0
        self._timed_train_seconds = 0.0
        self._timed_train_batches = 0
        self._current_batch_timed = False

    @staticmethod
    def _is_global_zero(trainer: pl.Trainer) -> bool:
        return bool(getattr(trainer, "is_global_zero", True))

    @staticmethod
    def _barrier() -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def _atomic_write(self) -> None:
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.summary_path.with_name(self.summary_path.name + ".tmp")
        temporary.write_text(
            json.dumps(self._summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.summary_path)

    def _load_previous(self) -> None:
        if not self.summary_path.is_file():
            return
        try:
            previous = json.loads(self.summary_path.read_text(encoding="utf-8"))
        except Exception:
            return
        training = previous.get("training", {}) if isinstance(previous, dict) else {}
        self._previous_wall_seconds = float(training.get("train_wall_time_sec", 0.0) or 0.0)
        self._previous_active_seconds = float(training.get("active_train_time_sec", 0.0) or 0.0)
        self._summary["previous_summary_path"] = str(self.summary_path)

    def _refresh_training(self, trainer: pl.Trainer, status: str | None = None, error: str | None = None) -> None:
        if not self._is_global_zero(trainer):
            return
        now = time.perf_counter()
        wall_seconds = self._previous_wall_seconds + max(0.0, now - self._session_wall_start)
        active_seconds = self._previous_active_seconds + self._active_train_seconds
        current_step = int(trainer.global_step)
        training = self._summary.setdefault("training", {})
        training.update(
            {
                "status": status or training.get("status", "running"),
                "current_epoch": int(trainer.current_epoch),
                "current_step": current_step,
                "target_steps": int(trainer.max_steps) if trainer.max_steps is not None else -1,
                "train_wall_time_sec": round(wall_seconds, 3),
                "active_train_time_sec": round(active_seconds, 3),
                "average_step_per_sec": round(current_step / active_seconds, 6) if active_seconds > 0 else None,
                "gpu_count": int(getattr(trainer, "world_size", 1) or 1),
                "gpu_hours": round(wall_seconds * int(getattr(trainer, "world_size", 1) or 1) / 3600.0, 6),
                "started_at_utc": training.get("started_at_utc", self._summary.get("created_at_utc")),
                "last_updated_at_utc": _utc_now(),
                "resumed_from_checkpoint": bool(self.resume_path),
            }
        )
        mean_step_seconds = (
            self._timed_train_seconds / self._timed_train_batches
            if self._timed_train_batches > 0
            else None
        )
        raw_batches = getattr(trainer, "num_training_batches", None)
        steps_per_epoch = None
        try:
            raw_value = float(raw_batches)
            if math.isfinite(raw_value) and raw_value > 0:
                steps_per_epoch = int(math.ceil(raw_value))
        except (TypeError, ValueError):
            pass
        target_epochs = int(self.experiment.get("max_epochs", 200) or 200)
        epoch_seconds = (
            mean_step_seconds * steps_per_epoch
            if mean_step_seconds is not None and steps_per_epoch is not None
            else None
        )
        training.update(
            {
                "timing_warmup_steps": self.timing_warmup_steps,
                "timing_sync_cuda": self.timing_sync_cuda,
                "timed_train_batches": self._timed_train_batches,
                "mean_train_step_time_sec": (
                    round(mean_step_seconds, 6) if mean_step_seconds is not None else None
                ),
                "train_steps_per_epoch": steps_per_epoch,
                "estimated_train_epoch_time_sec": (
                    round(epoch_seconds, 3) if epoch_seconds is not None else None
                ),
                "estimated_total_train_epochs": target_epochs,
                "estimated_total_train_time_sec": (
                    round(epoch_seconds * target_epochs, 3)
                    if epoch_seconds is not None
                    else None
                ),
            }
        )
        if error:
            training["exception"] = error
        self._atomic_write()

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._load_previous()
        self._session_wall_start = time.perf_counter()
        if self._is_global_zero(trainer):
            model = getattr(pl_module, "model", pl_module)
            deterministic, probabilistic = _model_components(model)
            total_stats = _param_stats(model)
            deterministic_stats = _param_stats(deterministic)
            probabilistic_stats = _param_stats(probabilistic)
            self._summary.update(
                {
                    "schema_version": 1,
                    "created_at_utc": self._summary.get("created_at_utc", _utc_now()),
                    "experiment": self.experiment,
                    "protocol": self.protocol,
                    "sampling_steps": self.sampling_steps,
                    "resume_path": self.resume_path,
                    "model": {
                        **(total_stats or {}),
                        "model_type": "deterministic_plus_probabilistic" if probabilistic is not None else "deterministic_only",
                        "probabilistic_enabled": probabilistic is not None,
                        "deterministic_class": deterministic.__class__.__name__,
                        "probabilistic_class": probabilistic.__class__.__name__ if probabilistic is not None else None,
                        "deterministic": deterministic_stats,
                        "probabilistic": probabilistic_stats,
                    },
                    "flops": {
                        "status": "pending",
                        "protocol": self.protocol,
                        "sampling_steps": self.sampling_steps,
                    },
                    "training": {
                        "status": "initializing",
                        "resumed_from_checkpoint": bool(self.resume_path),
                    },
                }
            )
        self._barrier()

        if self.profile_flops and self._is_global_zero(trainer):
            model = getattr(pl_module, "model", pl_module)
            deterministic, probabilistic = _model_components(model)
            device = pl_module.device
            # Native PhyDNet stores a custom ``device`` attribute and creates
            # recurrent hidden tensors from it. Callback hooks run before the
            # LightningModule on_fit_start hook, so align those attributes here
            # before the diagnostic forward pass.
            for child in deterministic.modules():
                if hasattr(child, "device"):
                    try:
                        child.device = device
                    except Exception:
                        pass
            b, t_in, channels = 1, self.protocol["frames_in"], self.protocol["channels"]
            height, width = self.protocol["image_height"], self.protocol["image_width"]
            history = torch.zeros(b, t_in, channels, height, width, device=device)
            trend_holder: dict[str, torch.Tensor] = {}

            deterministic_flops = _profile_module(
                deterministic,
                lambda: trend_holder.setdefault(
                    "trend",
                    _forecast_forward(
                        deterministic,
                        history,
                        self.protocol["frames_out"],
                    ),
                ),
                trainer,
            )
            trend = trend_holder.get(
                "trend",
                torch.zeros(b, self.protocol["frames_out"], channels, height, width, device=device),
            )
            denoiser = getattr(probabilistic, "denoiser", None)
            if denoiser is None:
                denoiser = getattr(getattr(probabilistic, "diffusion", None), "denoiser", None)
            if isinstance(denoiser, nn.Module):
                noisy = torch.zeros_like(trend)
                timestep = torch.zeros(b, dtype=torch.long, device=device)
                denoiser_flops = _profile_module(
                    denoiser,
                    lambda: denoiser(noisy, timestep, history, trend),
                    trainer,
                )
            else:
                reason = "deterministic-only model" if probabilistic is None else "no explicit denoiser module"
                denoiser_flops = {"status": "unavailable", "reason": reason}

            per_step = denoiser_flops.get("gflops") if denoiser_flops.get("status") == "ok" else None
            deterministic_value = deterministic_flops.get("gflops") if deterministic_flops.get("status") == "ok" else None
            self._summary["flops"].update(
                {
                    "status": "ok" if per_step is not None or deterministic_value is not None else "unavailable",
                    "deterministic_forward_gflops": deterministic_value,
                    "denoiser_single_step_gflops": per_step,
                    "denoiser_sampling_total_gflops": round(per_step * self.sampling_steps, 6)
                    if per_step is not None and self.sampling_steps is not None else None,
                    "end_to_end_sampling_gflops": (
                        round(deterministic_value + per_step * self.sampling_steps, 6)
                        if deterministic_value is not None and per_step is not None and self.sampling_steps is not None
                        else deterministic_value if probabilistic is None else None
                    ),
                    "deterministic_detail": deterministic_flops,
                    "denoiser_detail": denoiser_flops,
                }
            )
        self._barrier()
        # Do not charge the one-time FLOPs profile to training wall time.
        if self._is_global_zero(trainer):
            self._session_wall_start = time.perf_counter()
        if self._is_global_zero(trainer):
            self._refresh_training(trainer, status="running")

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._session_start_step = int(trainer.global_step)
        if self._is_global_zero(trainer):
            self._summary.setdefault("training", {})["session_start_step"] = self._session_start_step
            self._summary["training"]["started_at_utc"] = self._summary["training"].get("started_at_utc", _utc_now())
            self._refresh_training(trainer, status="running")

    def on_train_batch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule, batch: Any, batch_idx: int) -> None:
        if self._is_global_zero(trainer):
            self._session_batch_count += 1
            self._current_batch_timed = self._session_batch_count > self.timing_warmup_steps
            if self._current_batch_timed and self.timing_sync_cuda and pl_module.device.type == "cuda":
                torch.cuda.synchronize(pl_module.device)
            self._batch_start = time.perf_counter()

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs: Any, batch: Any, batch_idx: int) -> None:
        if not self._is_global_zero(trainer):
            return
        if self._batch_start:
            if self._current_batch_timed and self.timing_sync_cuda and pl_module.device.type == "cuda":
                torch.cuda.synchronize(pl_module.device)
            elapsed = max(0.0, time.perf_counter() - self._batch_start)
            self._active_train_seconds += elapsed
            if self._current_batch_timed:
                self._timed_train_seconds += elapsed
                self._timed_train_batches += 1
            self._batch_start = 0.0
        current_step = int(trainer.global_step)
        if current_step - self._last_written_step >= self.summary_interval_steps:
            self._last_written_step = current_step
            self._refresh_training(trainer)

    def on_exception(self, trainer: pl.Trainer, pl_module: pl.LightningModule, exception: BaseException) -> None:
        if self._is_global_zero(trainer):
            self._refresh_training(trainer, status="failed", error=f"{type(exception).__name__}: {exception}")

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self._is_global_zero(trainer):
            return
        target = int(trainer.max_steps) if trainer.max_steps is not None else -1
        status = "completed" if target <= 0 or int(trainer.global_step) >= target else "stopped"
        self._refresh_training(trainer, status=status)
