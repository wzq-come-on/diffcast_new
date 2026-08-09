"""Numerical safety guards for long-running diffusion training."""
from __future__ import annotations

import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import torch
import torch.distributed as dist
import pytorch_lightning as pl


class TrainingStabilityGuard(pl.Callback):
    """Stop safely before a non-finite or silently diverged run corrupts state.

    The checks are synchronized across DDP ranks.  A non-finite gradient on one
    rank therefore stops all ranks before the optimizer update, rather than
    leaving a partially healthy-looking process stuck on a bad batch.
    """

    def __init__(
        self,
        *,
        event_path: str | Path,
        last_good_path: str | Path,
        last_good_interval: int = 500,
        loss_warmup_steps: int = 5_000,
        short_window: int = 100,
        long_window: int = 1_000,
        loss_spike_factor: float = 2.2,
        loss_spike_patience: int = 3,
        loss_check_interval: int = 100,
    ) -> None:
        super().__init__()
        if last_good_interval <= 0:
            raise ValueError("last_good_interval must be positive")
        if short_window <= 0 or long_window < short_window:
            raise ValueError("long_window must be at least short_window and both positive")
        if loss_spike_factor <= 1.0:
            raise ValueError("loss_spike_factor must be greater than one")
        if loss_spike_patience <= 0 or loss_check_interval <= 0:
            raise ValueError("loss spike patience/check interval must be positive")
        self.event_path = Path(event_path)
        self.last_good_path = Path(last_good_path)
        self.last_good_interval = int(last_good_interval)
        self.loss_warmup_steps = int(loss_warmup_steps)
        self.short_window = int(short_window)
        self.long_window = int(long_window)
        self.loss_spike_factor = float(loss_spike_factor)
        self.loss_spike_patience = int(loss_spike_patience)
        self.loss_check_interval = int(loss_check_interval)
        self._losses: deque[float] = deque(maxlen=self.long_window)
        self._spike_streak = 0

    @staticmethod
    def _distributed_max(flag: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return flag

    @staticmethod
    def _distributed_mean(value: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
            value /= float(dist.get_world_size())
        return value

    def _write_event(self, trainer: pl.Trainer, reason: str, **payload: Any) -> None:
        if not trainer.is_global_zero:
            return
        self.event_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "reason": reason,
            **payload,
        }
        with self.event_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[STABILITY] {json.dumps(record, ensure_ascii=False)}", flush=True)

    def _stop(self, trainer: pl.Trainer, reason: str, **payload: Any) -> None:
        self._write_event(trainer, reason, **payload)
        raise FloatingPointError(
            f"{reason}; epoch={trainer.current_epoch}, global_step={trainer.global_step}. "
            f"The most recent healthy checkpoint is {self.last_good_path}"
        )

    def on_after_backward(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        device = pl_module.device
        nonfinite = torch.zeros((), device=device, dtype=torch.int32)
        local_squared_norm = torch.zeros((), device=device, dtype=torch.float64)
        bad_name = ""
        for name, parameter in pl_module.named_parameters():
            gradient = parameter.grad
            if gradient is None:
                continue
            grad = gradient.detach()
            if not bool(torch.isfinite(grad).all()):
                nonfinite.fill_(1)
                bad_name = name
                continue
            # Float64 accumulation avoids overflow in the diagnostic norm even
            # when a finite BF16 gradient is exceptionally large.
            grad64 = grad.to(dtype=torch.float64)
            local_squared_norm += torch.sum(grad64 * grad64)

        nonfinite = self._distributed_max(nonfinite)
        if int(nonfinite.item()):
            self._stop(
                trainer,
                "nonfinite_gradient",
                local_parameter=bad_name or None,
            )

        # DDP gradients are already averaged, so average repeated per-rank
        # squared norms only for an identical scalar diagnostic.
        local_squared_norm = self._distributed_mean(local_squared_norm)
        grad_norm = torch.sqrt(local_squared_norm).to(dtype=torch.float32)
        pl_module.log(
            "train_grad_norm",
            grad_norm,
            on_step=True,
            on_epoch=False,
            sync_dist=False,
        )

    def _extract_loss(self, outputs: Any) -> torch.Tensor | None:
        if torch.is_tensor(outputs):
            return outputs.detach()
        if isinstance(outputs, dict):
            for key in ("loss", "train_loss"):
                value = outputs.get(key)
                if torch.is_tensor(value):
                    return value.detach()
        return None

    def _save_last_good(self, trainer: pl.Trainer) -> None:
        # Trainer.save_checkpoint contains a strategy barrier, so every DDP
        # rank must enter it.  The strategy itself limits the actual file
        # write to global rank zero.
        if trainer.is_global_zero:
            self.last_good_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.strategy.barrier("last_good_directory")
        temporary = self.last_good_path.with_name(
            f".{self.last_good_path.stem}.tmp{self.last_good_path.suffix}"
        )
        trainer.save_checkpoint(str(temporary), weights_only=False)
        if trainer.is_global_zero:
            os.replace(temporary, self.last_good_path)
        trainer.strategy.barrier("last_good_rename")
        self._write_event(trainer, "last_good_saved")

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        loss = self._extract_loss(outputs)
        if loss is None:
            return
        bad_loss = torch.tensor(
            int(not bool(torch.isfinite(loss).all())),
            device=pl_module.device,
            dtype=torch.int32,
        )
        bad_loss = self._distributed_max(bad_loss)
        if int(bad_loss.item()):
            self._stop(trainer, "nonfinite_post_update_loss")

        scalar_loss = self._distributed_mean(loss.float()).item()
        self._losses.append(float(scalar_loss))
        step = int(trainer.global_step)
        if (
            step >= self.loss_warmup_steps
            and len(self._losses) == self.long_window
            and step % self.loss_check_interval == 0
        ):
            short_median = float(median(list(self._losses)[-self.short_window :]))
            long_median = float(median(self._losses))
            ratio = short_median / max(long_median, 1e-12)
            if ratio > self.loss_spike_factor:
                self._spike_streak += 1
            else:
                self._spike_streak = 0
            self._write_event(
                trainer,
                "loss_window_check",
                short_median=short_median,
                long_median=long_median,
                ratio=ratio,
                spike_streak=self._spike_streak,
            )
            if self._spike_streak >= self.loss_spike_patience:
                self._stop(
                    trainer,
                    "sustained_loss_spike",
                    short_median=short_median,
                    long_median=long_median,
                    ratio=ratio,
                    spike_streak=self._spike_streak,
                )

        if step > 0 and step % self.last_good_interval == 0 and self._spike_streak == 0:
            self._save_last_good(trainer)
