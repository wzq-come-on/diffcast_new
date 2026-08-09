"""Thin adapter for a separately maintained PhyDNet checkout.

The source remains outside PhyRD because it is an external baseline.  This
adapter only normalizes its inference contract for a frozen backbone pool.
"""
from __future__ import annotations

import sys
from importlib import util as importlib_util
from pathlib import Path

import torch
from torch import nn

from ..base import DeterministicLossOutput


class ExternalPhyDNetForecast(nn.Module):
    def __init__(
        self,
        input_frames: int,
        output_frames: int,
        *,
        root: str,
        model_resolution: int = 128,
    ) -> None:
        super().__init__()
        external_root = Path(root)
        if not external_root.is_dir():
            raise FileNotFoundError(f"PhyDNet root not found: {external_root}")
        module_path = external_root / "models" / "phydnet_sevir.py"
        if not module_path.is_file():
            raise FileNotFoundError(f"PhyDNet model module not found: {module_path}")
        module_name = "_diffcast_external_phydnet_sevir"
        external_module = sys.modules.get(module_name)
        if external_module is None:
            spec = importlib_util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load external PhyDNet module: {module_path}")
            external_module = importlib_util.module_from_spec(spec)
            sys.modules[module_name] = external_module
            spec.loader.exec_module(external_module)
        get_model = external_module.get_model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = get_model(
            in_shape=(1, int(model_resolution), int(model_resolution)),
            T_in=input_frames,
            T_out=output_frames,
            device=device,
            lucc_embed_dim=0,
            lucc_mask=0,
        )

    def load_external_checkpoint(self, checkpoint: str | Path) -> None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model", payload.get("state_dict", payload))
        self.model.load_state_dict(state, strict=True)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.model.inference(history).clamp(0.0, 1.0)

    def training_loss(
        self, history: torch.Tensor, target: torch.Tensor
    ) -> DeterministicLossOutput:
        prediction, loss = self.model.predict(
            history, frames_gt=target, compute_loss=True, T_out=target.shape[1]
        )
        if loss is None:
            raise RuntimeError("external PhyDNet did not return a training loss")
        return DeterministicLossOutput(
            loss=loss,
            prediction=prediction,
            metrics={"loss_phydnet": loss},
        )
