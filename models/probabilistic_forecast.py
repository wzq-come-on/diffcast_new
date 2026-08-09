"""Native composition of this repository's backbones with probabilistic heads."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .composer import ForecastComposer
from .deterministic.base import DeterministicLossOutput
from .probabilistic import available_probabilistic_models, build_probabilistic


class PredictBackboneAdapter(nn.Module):
    """Translate an existing DiffCast backbone's ``predict`` API to a trend model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        prediction, _ = self.model.predict(
            frames_in=history,
            compute_loss=False,
            T_out=getattr(self.model, "aft_seq_length", None),
        )
        return prediction.clamp(0.0, 1.0)

    def training_loss(
        self, history: torch.Tensor, target: torch.Tensor
    ) -> DeterministicLossOutput:
        prediction, loss = self.model.predict(
            frames_in=history,
            frames_gt=target,
            compute_loss=True,
            T_out=target.shape[1],
        )
        if loss is None:
            raise RuntimeError("deterministic backbone did not return a training loss")
        return DeterministicLossOutput(
            loss=loss,
            prediction=prediction,
            metrics={"loss_deterministic": loss},
        )


def _as_trend_model(model: nn.Module) -> nn.Module:
    if callable(getattr(model, "training_loss", None)):
        return model
    if callable(getattr(model, "predict", None)):
        return PredictBackboneAdapter(model)
    raise TypeError(
        f"deterministic model {type(model).__name__} exposes neither training_loss nor predict"
    )


class ProbabilisticForecastModel(nn.Module):
    """New-framework model combining one deterministic backbone and one migrated head."""

    def __init__(
        self,
        deterministic: nn.Module,
        *,
        deterministic_name: str,
        frames_in: int,
        frames_out: int,
        probabilistic_name: str,
        probabilistic_params: Mapping[str, Any] | None = None,
        freeze_deterministic: bool = True,
        joint_training: bool = False,
        deterministic_loss_weight: float = 0.5,
        probabilistic_loss_weight: float = 0.5,
        sampling_steps: int = 20,
    ) -> None:
        super().__init__()
        if sampling_steps <= 0:
            raise ValueError("sampling_steps must be positive")
        if deterministic_loss_weight < 0 or probabilistic_loss_weight < 0:
            raise ValueError("joint loss weights must be non-negative")
        if deterministic_loss_weight + probabilistic_loss_weight <= 0:
            raise ValueError("at least one joint loss weight must be positive")

        self.frames_out = int(frames_out)
        self.joint_training = bool(joint_training)
        self.deterministic_loss_weight = float(deterministic_loss_weight)
        self.probabilistic_loss_weight = float(probabilistic_loss_weight)
        self.sampling_steps = int(sampling_steps)
        self.probabilistic_name = str(probabilistic_name)
        trend_model = _as_trend_model(deterministic)
        probabilistic = build_probabilistic(
            self.probabilistic_name,
            input_frames=frames_in,
            output_frames=frames_out,
            params=dict(probabilistic_params or {}),
        )
        self.composer = ForecastComposer(
            trend_model,
            probabilistic,
            freeze_deterministic=freeze_deterministic,
            deterministic_name=deterministic_name,
        )
        self.last_loss_dict: dict[str, torch.Tensor] = {}

    def set_joint_training(self, enabled: bool) -> None:
        """Switch between frozen-residual warm-up and end-to-end joint loss.

        Parameters stay in the optimizer throughout a warm-up.  We only detach
        the deterministic trajectory while warming up, so the later unfreeze
        does not require reconstructing optimizer parameter groups.
        """
        self.joint_training = bool(enabled)
        self.composer.freeze_deterministic = not self.joint_training

    @staticmethod
    def available_probabilistic_models() -> tuple[str, ...]:
        return available_probabilistic_models()

    def load_deterministic_checkpoint(self, checkpoint: str | Path) -> None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise TypeError("deterministic checkpoint must contain a state dictionary")
        state: Mapping[str, torch.Tensor] | None = None
        for key in ("deterministic", "model", "state_dict"):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                state = candidate
                break
        if state is None:
            state = payload
        normalized = {
            str(key).removeprefix("module.").removeprefix("model."): value
            for key, value in state.items()
            if torch.is_tensor(value)
        }
        target = self.composer.deterministic
        wrapped = getattr(target, "model", None)
        if isinstance(wrapped, nn.Module):
            target = wrapped
        external_loader = getattr(target, "load_external_checkpoint", None)
        if callable(external_loader):
            external_loader(checkpoint)
            return
        missing, unexpected = target.load_state_dict(normalized, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "deterministic checkpoint is incompatible with the selected backbone: "
                f"missing={list(missing)[:8]}, unexpected={list(unexpected)[:8]}"
            )

    def _record_losses(self, result: Mapping[str, Any]) -> None:
        self.last_loss_dict = {
            key: value
            for key, value in result.items()
            if torch.is_tensor(value) and value.numel() == 1
        }

    def predict(
        self,
        *,
        frames_in: torch.Tensor,
        frames_gt: torch.Tensor | None = None,
        compute_loss: bool = False,
        T_out: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if T_out is not None and int(T_out) != self.frames_out:
            raise ValueError(f"expected T_out={self.frames_out}, got {T_out}")
        if compute_loss:
            if frames_gt is None:
                raise ValueError("frames_gt is required when compute_loss=True")
            if self.joint_training:
                result = dict(
                    self.composer(frames_in, frames_gt, stage="joint_residual")
                )
                probabilistic_loss = result.get("loss_diff", result.get("loss_gen"))
                if not torch.is_tensor(probabilistic_loss):
                    raise RuntimeError(
                        f"{self.probabilistic_name} returned neither loss_diff nor loss_gen"
                    )
                loss = (
                    self.deterministic_loss_weight * result["loss_det"]
                    + self.probabilistic_loss_weight * probabilistic_loss
                )
                result["loss_joint"] = loss
            else:
                result = self.composer.training_loss(frames_in, frames_gt)
                loss = result["loss_gen"]
            self._record_losses(result)
            prediction = result.get("prediction_x0")
            if not torch.is_tensor(prediction):
                prediction = frames_gt
            return prediction, loss

        samples = self.composer.sample(
            frames_in,
            ensemble_size=1,
            sampling_steps=self.sampling_steps,
        )
        return samples[:, 0], None


def get_model(
    deterministic: nn.Module,
    *,
    deterministic_name: str,
    T_in: int,
    T_out: int,
    **kwargs: Any,
) -> ProbabilisticForecastModel:
    return ProbabilisticForecastModel(
        deterministic,
        deterministic_name=deterministic_name,
        frames_in=T_in,
        frames_out=T_out,
        **kwargs,
    )
