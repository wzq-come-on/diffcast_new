"""Adapter from migrated deterministic models to DiffCast's ``predict`` contract."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .base import DeterministicLossOutput


class DeterministicModelAdapter(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.last_loss_dict: dict[str, torch.Tensor] = {}

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.model(history)

    def select_for_step(self, step: int, seed: int) -> str | None:
        selector = getattr(self.model, "select_for_step", None)
        return selector(step, seed) if callable(selector) else None

    def select(self, name: str) -> str | None:
        selector = getattr(self.model, "select", None)
        return selector(name) if callable(selector) else None

    def training_loss(self, history: torch.Tensor, target: torch.Tensor):
        provider = getattr(self.model, "training_loss", None)
        if callable(provider):
            return provider(history, target)
        prediction = self.model(history)
        loss = F.l1_loss(prediction, target)
        return DeterministicLossOutput(
            loss=loss,
            prediction=prediction,
            metrics={"loss_deterministic": loss},
        )

    def predict(
        self,
        *,
        frames_in: torch.Tensor,
        frames_gt: torch.Tensor | None = None,
        compute_loss: bool = False,
        T_out: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if compute_loss:
            if frames_gt is None:
                raise ValueError("frames_gt is required when compute_loss=True")
            result = self.training_loss(frames_in, frames_gt)
            self.last_loss_dict = dict(result.metrics)
            return result.prediction, result.loss
        return self.model(frames_in), None
