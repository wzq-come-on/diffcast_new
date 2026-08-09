"""Non-invasive PSS adapter wrapper around the existing official SDIR backbone."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from ..base import DeterministicLossOutput
from ..sdir_official.model import OfficialSDIRForecast
from .future_evolution_refinement import FutureEvolutionRefinementModule


@dataclass(frozen=True)
class CheckpointLoadReport:
    backbone_keys_loaded: int
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    adapter_parameter_names: tuple[str, ...]


class PSSAdapter(nn.Module):
    """Stage 3 interface: accept future tokens and return an all-zero correction."""

    def __init__(self) -> None:
        super().__init__()
        self.initialization_marker = nn.Parameter(torch.empty(()))
        nn.init.normal_(self.initialization_marker, mean=0.0, std=0.02)

    def forward(self, future_tokens: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(future_tokens)


class PSSSDIRForecast(nn.Module):
    """Wrap SDIR and inject a PSS correction at the future-token boundary.

    The hook is attached to the existing official Network.output_layer. Its
    first input is the post-SFG token embedding. The future slice receives the
    adapter correction when enabled and an exact zeros_like correction when
    disabled.
    """

    def __init__(
        self,
        backbone: OfficialSDIRForecast,
        adapter: nn.Module | None = None,
        *,
        adapter_enabled: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(backbone, OfficialSDIRForecast):
            raise TypeError("backbone must be OfficialSDIRForecast")
        self.backbone = backbone
        self.adapter = adapter if adapter is not None else PSSAdapter()
        self.adapter_enabled = bool(adapter_enabled)
        self._future_tokens: torch.Tensor | None = None
        self._last_correction: torch.Tensor | None = None
        self._hook_handle = self.backbone.network.output_layer.register_forward_pre_hook(
            self._inject_adapter_correction
        )

    @property
    def future_tokens(self) -> torch.Tensor:
        if self._future_tokens is None:
            raise RuntimeError("future tokens are available only after forward")
        return self._future_tokens

    @property
    def last_correction(self) -> torch.Tensor:
        if self._last_correction is None:
            raise RuntimeError("correction is available only after forward")
        return self._last_correction

    def set_adapter_enabled(self, enabled: bool) -> None:
        self.adapter_enabled = bool(enabled)

    def _inject_adapter_correction(
        self,
        _module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        embedding = inputs[0]
        spatial = self.backbone.network.latent_size
        tokens_per_frame = spatial * spatial
        history_token_count = self.backbone.input_frames * tokens_per_frame
        expected_tokens = (
            self.backbone.input_frames + self.backbone.output_frames
        ) * tokens_per_frame
        if embedding.ndim != 3 or embedding.shape[1] != expected_tokens:
            raise RuntimeError(
                f"unexpected SFG embedding shape {tuple(embedding.shape)}; "
                f"expected [B,{expected_tokens},D]"
            )
        future = embedding[:, history_token_count:].reshape(
            embedding.shape[0],
            self.backbone.output_frames,
            spatial,
            spatial,
            embedding.shape[-1],
        )
        if self.adapter_enabled:
            correction_method = getattr(self.adapter, "correction", None)
            correction = (
                correction_method(future)
                if callable(correction_method)
                else self.adapter(future)
            )
        else:
            correction = torch.zeros_like(future)
        if correction.shape != future.shape:
            raise RuntimeError("adapter correction shape must match future tokens")
        self._future_tokens = future.detach()
        self._last_correction = correction.detach()
        corrected_future = (future + correction).reshape(
            embedding.shape[0], -1, embedding.shape[-1]
        )
        corrected_embedding = torch.cat(
            (embedding[:, :history_token_count], corrected_future), dim=1
        )
        return (corrected_embedding, *inputs[1:])

    def load_sdir_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
    ) -> CheckpointLoadReport:
        incompatible = self.backbone.load_state_dict(state_dict, strict=True)
        return CheckpointLoadReport(
            backbone_keys_loaded=len(state_dict),
            missing_keys=tuple(incompatible.missing_keys),
            unexpected_keys=tuple(incompatible.unexpected_keys),
            adapter_parameter_names=tuple(
                f"adapter.{name}" for name, _ in self.adapter.named_parameters()
            ),
        )

    def _forward_with_adapter(self, history: torch.Tensor) -> torch.Tensor:
        self.backbone._check_inputs(history)
        condition = history.new_zeros(
            history.shape[0],
            self.backbone.output_frames,
            1,
            self.backbone.model_resolution,
            self.backbone.model_resolution,
        )
        schedule = list(
            range(
                0,
                self.backbone.model_resolution,
                self.backbone.frequency_stride,
            )
        )
        prediction = condition
        for index, retained_size in enumerate(schedule):
            scale = history.new_full((history.shape[0],), float(retained_size))
            _, _, prediction = self.backbone._network_forward(
                history, condition, scale
            )
            if index + 1 < len(schedule):
                next_size = schedule[index + 1]
                resized = F.interpolate(
                    prediction.flatten(0, 1),
                    size=(next_size, next_size),
                    mode="bicubic",
                )
                condition = F.interpolate(
                    resized,
                    size=(
                        self.backbone.model_resolution,
                        self.backbone.model_resolution,
                    ),
                    mode="bicubic",
                ).reshape_as(prediction)
        return prediction.clamp(0.0, 1.0)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        self._future_tokens = None
        self._last_correction = None
        if self.adapter_enabled:
            return self._forward_with_adapter(history)
        return self.backbone(history)


class PSSSDIRFERMForecast(PSSSDIRForecast):
    """Config-facing frozen-SDIR + trainable-FERM deterministic forecast."""

    def __init__(
        self,
        input_frames: int,
        output_frames: int,
        *,
        sdir_checkpoint: str,
        patch_size: int = 4,
        hidden_size: int = 512,
        num_heads: int = 4,
        depth: int = 8,
        frequency_stride: int = 16,
        curriculum_alpha: float = 1.0,
        curriculum_beta: float = 3.0,
        pcpsd_weight: float = 0.01,
        model_resolution: int = 128,
        ferm_hidden_dim: int = 320,
        ferm_depth: int = 3,
        ferm_num_heads: int = 8,
        ferm_mlp_ratio: int = 4,
        ferm_gate_init: float = 1e-3,
        ferm_output_init_std: float = 1e-5,
        joint_finetuning: Mapping[str, object] | None = None,
    ) -> None:
        backbone = OfficialSDIRForecast(
            input_frames,
            output_frames,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            depth=depth,
            frequency_stride=frequency_stride,
            curriculum_alpha=curriculum_alpha,
            curriculum_beta=curriculum_beta,
            pcpsd_weight=pcpsd_weight,
            model_resolution=model_resolution,
        )
        adapter = FutureEvolutionRefinementModule(
            input_dim=hidden_size,
            hidden_dim=ferm_hidden_dim,
            depth=ferm_depth,
            num_heads=ferm_num_heads,
            mlp_ratio=ferm_mlp_ratio,
            gate_init=ferm_gate_init,
            output_init_std=ferm_output_init_std,
        )
        super().__init__(backbone, adapter, adapter_enabled=True)
        checkpoint_path = Path(sdir_checkpoint).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"SDIR checkpoint not found: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = payload.get("deterministic", payload)
        if not isinstance(state_dict, Mapping):
            raise TypeError("SDIR checkpoint does not contain a state dict")
        self.checkpoint_load_report = self.load_sdir_state_dict(state_dict)
        self._joint_finetuning_enabled = False
        self._joint_trainable_backbone_names: tuple[str, ...] = ()
        self._joint_reference_parameters: dict[str, torch.Tensor] = {}
        self.backbone.requires_grad_(False)
        self.adapter.requires_grad_(True)
        self.backbone.eval()
        if joint_finetuning:
            self.configure_joint_finetuning(**dict(joint_finetuning))

    def requires_grad_(self, requires_grad: bool = True) -> PSSSDIRFERMForecast:
        """Configure frozen FERM-only or staged joint fine-tuning gradients."""
        if self._joint_finetuning_enabled:
            self.backbone.requires_grad_(False)
            for name, parameter in self.backbone.named_parameters():
                if name in self._joint_trainable_backbone_names:
                    parameter.requires_grad_(requires_grad)
        else:
            self.backbone.requires_grad_(False)
        self.adapter.requires_grad_(requires_grad)
        return self

    def train(self, mode: bool = True) -> PSSSDIRFERMForecast:
        super().train(mode)
        self.backbone.eval()
        if self._joint_finetuning_enabled:
            network = self.backbone.network
            network.fr_refiner.train(mode)
            network.output_layer.train(mode)
            for block in self._joint_trainable_blocks:
                block.train(mode)
        self.adapter.train(mode)
        return self

    def configure_joint_finetuning(
        self,
        *,
        sfg_last_blocks: int = 2,
        train_fr_refiner: bool = True,
        train_output_layer: bool = True,
    ) -> dict[str, int | list[str]]:
        """Unfreeze only SDIR's late latent-generation and refinement modules.

        The official SDIR implementation remains untouched.  This wrapper makes
        the selected posterior SFG blocks and decoder trainable while retaining
        all early embedding and SFG blocks as a frozen feature generator.
        """

        network = self.backbone.network
        block_count = len(network.blocks)
        if not 1 <= sfg_last_blocks <= block_count:
            raise ValueError(
                f"sfg_last_blocks must be in [1, {block_count}], got {sfg_last_blocks}"
            )
        self.backbone.requires_grad_(False)
        selected_blocks = list(network.blocks[block_count - sfg_last_blocks :])
        for block in selected_blocks:
            block.requires_grad_(True)
        if train_output_layer:
            network.output_layer.requires_grad_(True)
        if train_fr_refiner:
            network.fr_refiner.requires_grad_(True)
        self.adapter.requires_grad_(True)

        selected_names = tuple(
            name
            for name, parameter in self.backbone.named_parameters()
            if parameter.requires_grad
        )
        self._joint_finetuning_enabled = True
        self._joint_trainable_blocks = selected_blocks
        self._joint_trainable_backbone_names = selected_names
        # This is deliberately not a registered buffer: it is a diagnostic
        # reference, never a model/checkpoint parameter.  It is retained over a
        # Stage-5 resume so drift continues to be measured against R-008.
        self._joint_reference_parameters = {
            name: parameter.detach().clone()
            for name, parameter in self.backbone.named_parameters()
            if name in selected_names
        }
        return {
            "sfg_last_blocks": sfg_last_blocks,
            "trainable_backbone_parameters": sum(
                parameter.numel()
                for name, parameter in self.backbone.named_parameters()
                if name in selected_names
            ),
            "trainable_backbone_names": list(selected_names),
        }

    def optimizer_parameter_groups(
        self, default_learning_rate: float
    ) -> list[dict[str, object]]:
        """Preserve the legacy FERM/late-SDIR learning-rate ratio."""
        groups: list[dict[str, object]] = []
        adapter_parameters = [
            parameter for parameter in self.adapter.parameters() if parameter.requires_grad
        ]
        backbone_parameters = [
            parameter for parameter in self.backbone.parameters() if parameter.requires_grad
        ]
        if adapter_parameters:
            groups.append(
                {
                    "params": adapter_parameters,
                    "lr": float(default_learning_rate),
                    "name": "ferm",
                }
            )
        if backbone_parameters:
            groups.append(
                {
                    "params": backbone_parameters,
                    "lr": float(default_learning_rate) * 0.1,
                    "name": "sdir_late",
                }
            )
        return groups

    def backbone_drift_metrics(self) -> dict[str, torch.Tensor]:
        """Return L2 drift of the jointly trainable SDIR parameters from R-008."""

        if not self._joint_reference_parameters:
            zero = self.adapter.alpha.new_zeros(())
            return {
                "backbone_drift_l2": zero,
                "backbone_drift_relative": zero,
            }
        diff_squared = self.adapter.alpha.new_zeros(())
        reference_squared = self.adapter.alpha.new_zeros(())
        for name, parameter in self.backbone.named_parameters():
            reference = self._joint_reference_parameters.get(name)
            if reference is None:
                continue
            diff_squared = diff_squared + (parameter.detach().float() - reference.float()).square().sum()
            reference_squared = reference.float().square().sum()
        drift_l2 = diff_squared.sqrt()
        return {
            "backbone_drift_l2": drift_l2,
            "backbone_drift_relative": drift_l2 / reference_squared.sqrt().clamp_min(1e-12),
        }

    def training_loss(
        self,
        history: torch.Tensor,
        target: torch.Tensor,
    ) -> DeterministicLossOutput:
        self._future_tokens = None
        self._last_correction = None
        result = self.backbone.training_loss(history, target)
        metrics = dict(result.metrics)
        metrics.update(self.diagnostic_metrics())
        return DeterministicLossOutput(
            loss=result.loss,
            prediction=result.prediction,
            metrics=metrics,
        )

    def diagnostic_metrics(self) -> dict[str, torch.Tensor]:
        delta = self.adapter.last_delta_z.float()
        correction = self.adapter.last_correction.float()
        tokens = self.future_tokens.float()
        delta_norm = delta.flatten(1).norm(dim=1).mean()
        correction_norm = correction.flatten(1).norm(dim=1).mean()
        token_norm = tokens.flatten(1).norm(dim=1).mean()
        return {
            "ferm_alpha": self.adapter.alpha.float(),
            "delta_z_norm": delta_norm,
            "correction_norm": correction_norm,
            "correction_token_norm_ratio": correction_norm / token_norm.clamp_min(1e-12),
        }

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        state = {
            f"adapter.{name}": value.detach().cpu()
            for name, value in self.adapter.state_dict().items()
        }
        if self._joint_finetuning_enabled:
            state.update(
                {
                    f"backbone.{name}": value.detach().cpu()
                    for name, value in self.backbone.state_dict().items()
                    if name in self._joint_trainable_backbone_names
                }
            )
        return state
