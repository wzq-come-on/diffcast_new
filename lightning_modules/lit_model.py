from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import pytorch_lightning as pl
from models.factory import build_model
from utils.metrics import Evaluator
from utils.residual_regime_analysis import ResidualRegimeAnalyzer


def _pair(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, int):
        return int(size), int(size)
    return int(size[0]), int(size[1])


def _set_device_attr_for_stateful_modules(module: torch.nn.Module, device: torch.device) -> None:
    """Keep custom PhyDNet hidden-state device attributes aligned with Lightning device."""
    for m in module.modules():
        if hasattr(m, "device"):
            try:
                m.device = device
            except Exception:
                pass


def _mean_csi(pred: torch.Tensor, target: torch.Tensor, value_scale: float, thresholds: list) -> torch.Tensor:
    """Lightweight CSI metric used for validation checkpoint selection."""
    pred_v = pred.clamp(0, 1) * value_scale
    target_v = target.clamp(0, 1) * value_scale
    scores = []
    for th in thresholds:
        p = pred_v >= th
        y = target_v >= th
        hits = (p & y).float().sum()
        misses = ((~p) & y).float().sum()
        false_alarms = (p & (~y)).float().sum()
        denom = hits + misses + false_alarms
        scores.append(torch.where(denom > 0, hits / denom, torch.zeros_like(denom)))
    return torch.stack(scores).mean()



def _jsonable(obj):
    """Convert argparse / Path / Tensor values to JSON-friendly objects."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


class LitDiffCast(pl.LightningModule):
    """Lightning wrapper for SingleBackbone or DiffCast.

    Public model interface:
        model.predict(frames_in, frames_gt=None, compute_loss=False, T_out=...)
    """

    def __init__(
        self,
        *,
        backbone: str,
        use_diff: bool,
        img_channel: int,
        img_size: int | tuple[int, int],
        frames_in: int,
        frames_out: int,
        lr: float,
        min_lr: float,
        lr_beta1: float,
        lr_beta2: float,
        weight_decay: float,
        scheduler: str,
        max_epochs: int,
        timesteps: int,
        sampling_timesteps: int,
        loss_alpha: float,
        pixel_scale: float,
        thresholds: list,
        max_steps: int = -1,
        val_mode: str = "sample",
        visual_save_fn=None,
        test_save_dir: str = "test_samples",
        test_save_limit: int = 8,
        test_regime_analysis: bool = False,
        seed: int = 0,
        run_hparams: Optional[Dict[str, Any]] = None,
        visualization_version: str = "v2_history_prediction_gt_residual",
        deterministic_params: Optional[Dict[str, Any]] = None,
        probabilistic_name: str = "none",
        probabilistic_params: Optional[Dict[str, Any]] = None,
        freeze_deterministic: bool = True,
        joint_training: bool = False,
        deterministic_loss_weight: float = 0.5,
        probabilistic_loss_weight: float = 0.5,
        probabilistic_sampling_steps: int = 20,
        deterministic_lr: Optional[float] = None,
        probabilistic_lr: Optional[float] = None,
        joint_warmup_epochs: int = 0,
        torch_compile_enabled: bool = False,
        torch_compile_backend: str = "inductor",
        torch_compile_mode: str = "default",
        torch_compile_scope: str = "auto",
        torch_compile_fullgraph: bool = False,
        torch_compile_dynamic: bool = False,
        inference_timing_warmup_batches: int = 5,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["visual_save_fn", "run_hparams"])
        self.frames_in = frames_in
        self.frames_out = frames_out
        self.lr = lr
        self.min_lr = min_lr
        self.max_epochs = max_epochs
        self.max_steps = max_steps
        self.lr_beta1 = lr_beta1
        self.lr_beta2 = lr_beta2
        self.weight_decay = weight_decay
        self.scheduler_name = scheduler
        self.pixel_scale = pixel_scale
        self.thresholds = thresholds
        self.val_mode = val_mode
        self.visual_save_fn = visual_save_fn
        self.test_save_dir = Path(test_save_dir)
        self.test_save_limit = int(test_save_limit)
        self.test_regime_analysis = bool(test_regime_analysis)
        self.seed = int(seed)
        self.run_hparams = run_hparams or {}
        self.visualization_version = visualization_version
        self.deterministic_lr = deterministic_lr
        self.probabilistic_lr = probabilistic_lr
        self.joint_training_requested = bool(joint_training)
        self.joint_warmup_epochs = int(joint_warmup_epochs)
        self.torch_compile_enabled = bool(torch_compile_enabled)
        self.torch_compile_backend = str(torch_compile_backend)
        self.torch_compile_mode = str(torch_compile_mode)
        self.torch_compile_scope = str(torch_compile_scope)
        self.torch_compile_fullgraph = bool(torch_compile_fullgraph)
        self.torch_compile_dynamic = bool(torch_compile_dynamic)
        self.inference_timing_warmup_batches = max(
            0, int(inference_timing_warmup_batches)
        )
        if self.joint_warmup_epochs < 0:
            raise ValueError("joint_warmup_epochs must be non-negative")
        self._test_saved = 0
        self._test_seen = 0
        self._test_evaluator: Optional[Evaluator] = None
        self._test_regime_analyzer: Optional[ResidualRegimeAnalyzer] = None
        img_h, img_w = _pair(img_size)

        self.model = build_model(
            backbone=backbone,
            use_diff=use_diff,
            in_shape=(img_channel, img_h, img_w),
            frames_in=frames_in,
            frames_out=frames_out,
            device=torch.device("cpu"),
            timesteps=timesteps,
            sampling_timesteps=sampling_timesteps,
            loss_alpha=loss_alpha,
            deterministic_params=deterministic_params,
            probabilistic_name=probabilistic_name,
            probabilistic_params=probabilistic_params,
            freeze_deterministic=freeze_deterministic,
            joint_training=joint_training,
            deterministic_loss_weight=deterministic_loss_weight,
            probabilistic_loss_weight=probabilistic_loss_weight,
            probabilistic_sampling_steps=probabilistic_sampling_steps,
        )
        self._eager_predict = self.model.predict
        self._predict_callable = self._eager_predict
        resolved_compile_scope = self.torch_compile_scope
        if resolved_compile_scope == "auto":
            resolved_compile_scope = (
                "phydnet_blocks"
                if self.model.__class__.__name__ == "PhyDNet_Model"
                else "predict"
            )
        self._compile_runtime: Dict[str, Any] = {
            "enabled": self.torch_compile_enabled,
            "backend": self.torch_compile_backend if self.torch_compile_enabled else None,
            "mode": self.torch_compile_mode if self.torch_compile_enabled else None,
            "requested_scope": self.torch_compile_scope,
            "resolved_scope": resolved_compile_scope if self.torch_compile_enabled else None,
            "fullgraph": self.torch_compile_fullgraph,
            "dynamic": self.torch_compile_dynamic,
            "status": "disabled",
        }
        if self.torch_compile_enabled:
            if not hasattr(torch, "compile"):
                raise RuntimeError("--torch_compile requires PyTorch 2.0 or newer")
            compile_kwargs = {
                "backend": self.torch_compile_backend,
                "mode": self.torch_compile_mode,
                "fullgraph": self.torch_compile_fullgraph,
                "dynamic": self.torch_compile_dynamic,
            }
            if resolved_compile_scope == "phydnet_blocks":
                safe_classes = {
                    "encoder_E",
                    "encoder_specific",
                    "decoder_specific",
                    "decoder_D",
                    "PhyCell_Cell",
                    "PhyD_ConvLSTM_Cell",
                }
                compiled_names = []
                for module_name, module in self.model.named_modules():
                    if module.__class__.__name__ not in safe_classes:
                        continue
                    module.forward = torch.compile(module.forward, **compile_kwargs)
                    compiled_names.append(module_name or module.__class__.__name__)
                if not compiled_names:
                    raise RuntimeError(
                        "--torch_compile_scope phydnet_blocks found no supported modules"
                    )
                self._compile_runtime["compiled_module_count"] = len(compiled_names)
                self._compile_runtime["compiled_modules"] = compiled_names
                self._compile_runtime["status"] = "wrapped_lazy_phydnet_blocks"
            elif resolved_compile_scope == "predict":
                self._predict_callable = torch.compile(
                    self._eager_predict,
                    **compile_kwargs,
                )
                self._compile_runtime["status"] = "wrapped_lazy_predict"
            else:
                raise ValueError(f"unknown torch compile scope: {resolved_compile_scope}")
        # Keep deterministic parameters in the optimizer from the beginning,
        # but detach their trajectory during residual warm-up.  This avoids an
        # optimizer/scheduler reset when the end-to-end phase begins.
        if self.joint_training_requested and self.joint_warmup_epochs > 0:
            setter = getattr(self.model, "set_joint_training", None)
            if not callable(setter):
                raise RuntimeError("joint warm-up requires a migrated probabilistic model")
            setter(False)

    def _predict(
        self,
        *,
        frames_in: torch.Tensor,
        frames_gt: Optional[torch.Tensor] = None,
        compute_loss: bool = False,
    ):
        """Single dispatch point shared by eager and torch.compile execution."""
        try:
            result = self._predict_callable(
                frames_in=frames_in,
                frames_gt=frames_gt,
                compute_loss=compute_loss,
                T_out=self.frames_out,
            )
        except Exception as error:
            if self.torch_compile_enabled:
                self._compile_runtime["status"] = "failed"
                self._compile_runtime["error"] = f"{type(error).__name__}: {error}"
            raise
        if self.torch_compile_enabled:
            self._compile_runtime["status"] = "executed"
        return result

    def on_fit_start(self) -> None:
        _set_device_attr_for_stateful_modules(self.model, self.device)
        self._update_joint_training_stage(log_stage=False)

    def on_train_epoch_start(self) -> None:
        self._update_joint_training_stage(log_stage=True)

    def _update_joint_training_stage(self, *, log_stage: bool) -> None:
        if not self.joint_training_requested:
            return
        enabled = int(self.current_epoch) >= self.joint_warmup_epochs
        setter = getattr(self.model, "set_joint_training", None)
        if not callable(setter):
            raise RuntimeError("joint training requires a migrated probabilistic model")
        was_enabled = bool(getattr(self.model, "joint_training", False))
        setter(enabled)
        if log_stage:
            self.log(
                "train_joint_enabled",
                float(enabled),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        if enabled != was_enabled and self.trainer.is_global_zero:
            phase = "joint end-to-end" if enabled else "frozen residual warm-up"
            print(
                f"[TRAIN STAGE] epoch={self.current_epoch}: switched to {phase} "
                f"(warmup_epochs={self.joint_warmup_epochs})"
            )

    def on_validation_start(self) -> None:
        _set_device_attr_for_stateful_modules(self.model, self.device)

    def on_test_start(self) -> None:
        _set_device_attr_for_stateful_modules(self.model, self.device)
        self._test_saved = 0
        self._test_seen = 0
        self._test_inference_seconds = 0.0
        self._test_inference_batches = 0
        self._test_inference_samples = 0
        if self.trainer.is_global_zero:
            self.test_save_dir.mkdir(parents=True, exist_ok=True)
            self._test_evaluator = Evaluator(
                seq_len=self.frames_out,
                value_scale=self.pixel_scale,
                thresholds=self.thresholds,
            )
            self._test_regime_analyzer = (
                ResidualRegimeAnalyzer(
                    value_scale=self.pixel_scale,
                    thresholds=self.thresholds,
                )
                if self.test_regime_analysis
                else None
            )
        else:
            self._test_evaluator = None
            self._test_regime_analyzer = None

    def _split_batch(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frames_in = batch[:, : self.frames_in]
        frames_out = batch[:, self.frames_in : self.frames_in + self.frames_out]
        if frames_in.shape[1] != self.frames_in or frames_out.shape[1] != self.frames_out:
            raise RuntimeError(f"Bad sequence shape: batch={tuple(batch.shape)}")
        return frames_in, frames_out

    def _gather_for_metric(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather tensors across ranks for full-dataset test metrics."""
        if self.trainer.world_size <= 1:
            return tensor.detach()
        gathered = self.all_gather(tensor.detach())
        # [world, B, T, C, H, W] -> [world*B, T, C, H, W]
        return gathered.reshape(-1, *tensor.shape[1:])

    def _raise_if_nonfinite(self, tensor: torch.Tensor, *, name: str) -> None:
        """Raise on every DDP rank when any rank observes a non-finite value."""
        bad = torch.tensor(
            int(not bool(torch.isfinite(tensor.detach()).all())),
            device=tensor.device,
            dtype=torch.int32,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if int(bad.item()):
            raise FloatingPointError(
                f"non-finite {name} at epoch={self.current_epoch}, "
                f"global_step={self.global_step}"
            )

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        frames_in, frames_out = self._split_batch(batch)
        _, loss = self._predict(
            frames_in=frames_in,
            frames_gt=frames_out,
            compute_loss=True,
        )
        if loss is None:
            raise RuntimeError("model.predict(..., compute_loss=True) returned None")
        self._raise_if_nonfinite(loss, name="training loss")

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)

        if hasattr(self.model, "last_loss_dict"):
            for key, value in self.model.last_loss_dict.items():
                self.log(
                    f"train/{key}",
                    value,
                    prog_bar=True,
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
        return loss

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """Validate with real inference sampling by default."""
        frames_in, frames_out = self._split_batch(batch)

        if self.val_mode == "loss":
            _, loss = self._predict(
                frames_in=frames_in,
                frames_gt=frames_out,
                compute_loss=True,
            )
            if loss is None:
                raise RuntimeError("Validation loss is None")
            self._raise_if_nonfinite(loss, name="validation loss")
            self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
            return loss

        # Keep a validation v-loss alongside sampled CSI.  It is never used to
        # claim test performance, but it gives a separately restorable
        # best-loss checkpoint and detects silent diffusion degradation.
        _, val_loss = self._predict(
            frames_in=frames_in,
            frames_gt=frames_out,
            compute_loss=True,
        )
        if val_loss is None:
            raise RuntimeError("Validation loss is None")
        self._raise_if_nonfinite(val_loss, name="validation loss")
        pred, _ = self._predict(frames_in=frames_in, compute_loss=False)
        val_mse = F.mse_loss(pred, frames_out)
        val_csi = _mean_csi(pred, frames_out, self.pixel_scale, self.thresholds)

        self.log("val_loss", val_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_mse", val_mse, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_csi", val_csi, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return val_mse

    def test_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """Run real sampling on the test set and accumulate full Evaluator metrics.

        Real test path:
            frames_in -> backbone mu -> diffusion residual sampling -> pred = mu + residual.

        Multi-GPU behavior:
            each rank predicts its own batch;
            predictions and ground truth are gathered across all ranks;
            rank 0 updates the full Evaluator and saves visual samples.

        Note:
            Lightning may pad duplicated samples in multi-GPU test when the test set
            is not divisible by world_size * batch_size. We trim gathered batches on
            rank 0 using the known test_dataset length when available.
        """
        frames_in, frames_out = self._split_batch(batch)

        if frames_in.device.type == "cuda":
            torch.cuda.synchronize(frames_in.device)
        inference_start = time.perf_counter()
        pred, _ = self._predict(frames_in=frames_in, compute_loss=False)
        if frames_in.device.type == "cuda":
            torch.cuda.synchronize(frames_in.device)
        inference_elapsed = time.perf_counter() - inference_start
        if batch_idx >= self.inference_timing_warmup_batches:
            self._test_inference_seconds += inference_elapsed
            self._test_inference_batches += 1
            self._test_inference_samples += int(frames_in.shape[0])

        trend = None
        if self.test_regime_analysis:
            composer = getattr(self.model, "composer", None)
            predict_trend = getattr(composer, "predict_trend", None)
            if not callable(predict_trend):
                raise RuntimeError(
                    "test regime analysis requires a composed deterministic/probabilistic model"
                )
            with torch.no_grad():
                trend = predict_trend(frames_in).detach().clamp(0.0, 1.0)
            if trend.shape != frames_out.shape:
                raise RuntimeError(
                    "deterministic trend shape does not match test targets: "
                    f"trend={tuple(trend.shape)}, target={tuple(frames_out.shape)}"
                )

        pred = pred.detach().clamp(0.0, 1.0)
        frames_out = frames_out.detach().clamp(0.0, 1.0)

        test_mse = F.mse_loss(pred, frames_out)
        test_csi = _mean_csi(pred, frames_out, self.pixel_scale, self.thresholds)

        self.log(
            "test_mse",
            test_mse,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "test_csi",
            test_csi,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Gather full predictions / targets from all ranks.
        # Single GPU: [B, T, C, H, W]
        # Multi GPU after _gather_for_metric: [world_size * B, T, C, H, W]
        pred_all = self._gather_for_metric(pred)
        gt_all = self._gather_for_metric(frames_out)
        trend_all = (
            self._gather_for_metric(trend) if trend is not None else None
        )

        hist_all = None
        # IMPORTANT for DDP:
        # all ranks must enter the same collective calls in the same order.
        # Do NOT guard this all_gather by self._test_saved, because _test_saved
        # is only updated on rank 0. If rank 0 stops gathering history while
        # other ranks still gather it, test will hang after the progress bar
        # reaches 100%.
        if self.visual_save_fn is not None and self.test_save_limit > 0:
            hist_all = self._gather_for_metric(frames_in.detach().clamp(0.0, 1.0))

        if self.trainer.is_global_zero and self._test_evaluator is not None:
            # If DistributedSampler padded duplicated samples, trim the extra tail.
            test_dataset = getattr(self.trainer.datamodule, "test_dataset", None)
            if test_dataset is not None:
                total_test_len = len(test_dataset)
                remain = max(0, total_test_len - self._test_seen)
                if pred_all.shape[0] > remain:
                    pred_all = pred_all[:remain]
                    gt_all = gt_all[:remain]
                    if trend_all is not None:
                        trend_all = trend_all[:remain]
                    if hist_all is not None:
                        hist_all = hist_all[:remain]

            pred_cpu = pred_all.detach().cpu()
            gt_cpu = gt_all.detach().cpu()
            trend_cpu = None if trend_all is None else trend_all.detach().cpu()
            hist_cpu = None if hist_all is None else hist_all.detach().cpu()

            if pred_cpu.shape[0] > 0:

                # ================= DEBUG: only print once at the first test batch =================
                if self._test_seen == 0:
                    print("=" * 80)
                    print("[DEBUG TEST METRIC INPUT]")
                    print("[DEBUG] pred shape:", tuple(pred_cpu.shape))
                    print("[DEBUG] gt shape  :", tuple(gt_cpu.shape))

                    print(
                        "[DEBUG] pred min/max/mean:",
                        float(pred_cpu.min()),
                        float(pred_cpu.max()),
                        float(pred_cpu.mean()),
                    )
                    print(
                        "[DEBUG] gt   min/max/mean:",
                        float(gt_cpu.min()),
                        float(gt_cpu.max()),
                        float(gt_cpu.mean()),
                    )

                    abs_diff = torch.abs(pred_cpu - gt_cpu)
                    print("[DEBUG] mean abs diff:", float(abs_diff.mean()))
                    print("[DEBUG] max  abs diff:", float(abs_diff.max()))
                    print("[DEBUG] allclose:", bool(torch.allclose(pred_cpu, gt_cpu)))

                    pred_v = pred_cpu * self.pixel_scale
                    gt_v = gt_cpu * self.pixel_scale
                    print("[DEBUG] pixel_scale:", self.pixel_scale)
                    print("[DEBUG] thresholds:", self.thresholds)
                    print("[DEBUG] gt   rain ratio >=16:", float((gt_v >= 16).float().mean()))
                    print("[DEBUG] pred rain ratio >=16:", float((pred_v >= 16).float().mean()))

                    # 用全 0 预测做一个 SSIM baseline，看背景是否把 SSIM 抬高
                    zero_eval = Evaluator(
                        seq_len=self.frames_out,
                        value_scale=self.pixel_scale,
                        thresholds=self.thresholds,
                        use_lpips=False,
                    )
                    zero_eval.evaluate(
                        gt_cpu.numpy(),
                        np.zeros_like(pred_cpu.numpy()),
                    )
                    print("[DEBUG] zero prediction metrics:", zero_eval.done())
                    print("=" * 80)
                # ================================================================================
                
                self._test_evaluator.evaluate(
                    gt_cpu.numpy(),
                    pred_cpu.numpy(),
                )
                if self._test_regime_analyzer is not None:
                    if trend_cpu is None:
                        raise RuntimeError("test regime analysis did not gather trend predictions")
                    self._test_regime_analyzer.update(
                        target=gt_cpu,
                        prediction=pred_cpu,
                        trend=trend_cpu,
                    )

                self._test_seen += int(pred_cpu.shape[0])

                if self.visual_save_fn is not None and self._test_saved < self.test_save_limit:
                    remain_save = self.test_save_limit - self._test_saved
                    n_save = min(int(pred_cpu.shape[0]), remain_save)

                    for i in range(n_save):
                        out_file = self.test_save_dir / f"sample-{self._test_saved + i:04d}.png"
                        self.visual_save_fn(
                            pred_cpu[i].numpy(),
                            gt_cpu[i].numpy(),
                            out_file,
                            data_type="vil",
                            input_seq=None if hist_cpu is None else hist_cpu[i].numpy(),
                            metadata={
                                "version": self.visualization_version,
                                "hparams": _jsonable(self.run_hparams if self.run_hparams else dict(self.hparams)),
                            },
                        )

                    self._test_saved += n_save

        return test_mse

    def on_test_epoch_end(self) -> None:
        timing = torch.tensor(
            [
                self._test_inference_seconds,
                float(self._test_inference_batches),
                float(self._test_inference_samples),
            ],
            device=self.device,
            dtype=torch.float64,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(timing, op=dist.ReduceOp.SUM)
        if self.trainer.is_global_zero and self._test_evaluator is not None:
            result = self._test_evaluator.done()
            measured_seconds, measured_batches, measured_samples = timing.tolist()
            runtime = {
                "model_inference_only": True,
                "world_size": int(self.trainer.world_size),
                "batch_size_per_rank": int(getattr(self.trainer.datamodule, "batch_size", 0)),
                "warmup_batches_per_rank": self.inference_timing_warmup_batches,
                "measured_batches_across_ranks": int(measured_batches),
                "measured_samples_across_ranks": int(measured_samples),
                "summed_inference_time_sec_across_ranks": round(measured_seconds, 6),
                "mean_batch_inference_time_sec": (
                    round(measured_seconds / measured_batches, 6)
                    if measured_batches > 0
                    else None
                ),
                "mean_sample_inference_time_sec": (
                    round(measured_seconds / measured_samples, 6)
                    if measured_samples > 0
                    else None
                ),
            }
            result["runtime"] = runtime
            result["torch_compile"] = dict(self._compile_runtime)

            metrics_path = self.test_save_dir / "metrics.json"
            metrics_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if self._test_regime_analyzer is not None:
                regime_path = self.test_save_dir / "regime_analysis.json"
                regime_path.write_text(
                    json.dumps(
                        self._test_regime_analyzer.summary(),
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(f"[TEST] regime analysis saved to: {regime_path}")

            print(f"[TEST] seen samples: {getattr(self, '_test_seen', 0)}")
            print(f"[TEST] metrics saved to: {metrics_path}")
            print(f"[TEST] result: {result}")

    def configure_optimizers(self):
        optimizer_parameters: list[torch.nn.Parameter] | list[dict[str, Any]]
        composer = getattr(self.model, "composer", None)
        deterministic_model = getattr(self.model, "model", None)
        probabilistic_model = (
            getattr(composer, "probabilistic", None) if composer is not None else None
        )
        custom_groups = getattr(
            deterministic_model, "optimizer_parameter_groups", None
        )
        probabilistic_groups = getattr(
            probabilistic_model, "optimizer_parameter_groups", None
        )
        if callable(probabilistic_groups):
            optimizer_parameters = probabilistic_groups(self.lr)
        elif (
            callable(custom_groups)
            and self.deterministic_lr is None
            and self.probabilistic_lr is None
        ):
            optimizer_parameters = custom_groups(self.lr)
        elif composer is None or (
            self.deterministic_lr is None and self.probabilistic_lr is None
        ):
            optimizer_parameters = [
                parameter for parameter in self.parameters() if parameter.requires_grad
            ]
        else:
            deterministic_parameters = [
                parameter
                for parameter in composer.deterministic.parameters()
                if parameter.requires_grad
            ]
            probabilistic_parameters = [
                parameter
                for parameter in composer.probabilistic.parameters()
                if parameter.requires_grad
            ]
            assigned = {
                id(parameter)
                for parameter in deterministic_parameters + probabilistic_parameters
            }
            remaining_parameters = [
                parameter
                for parameter in self.parameters()
                if parameter.requires_grad and id(parameter) not in assigned
            ]
            optimizer_parameters = []
            if deterministic_parameters:
                optimizer_parameters.append(
                    {
                        "params": deterministic_parameters,
                        "lr": self.deterministic_lr or self.lr,
                        "name": "deterministic",
                    }
                )
            if probabilistic_parameters:
                optimizer_parameters.append(
                    {
                        "params": probabilistic_parameters,
                        "lr": self.probabilistic_lr or self.lr,
                        "name": "probabilistic",
                    }
                )
            if remaining_parameters:
                optimizer_parameters.append(
                    {"params": remaining_parameters, "lr": self.lr, "name": "other"}
                )

        optimizer = torch.optim.AdamW(
            optimizer_parameters,
            lr=self.lr,
            betas=(self.lr_beta1, self.lr_beta2),
            weight_decay=self.weight_decay,
        )

        if self.scheduler_name == "constant":
            return optimizer

        scheduler_steps = self.max_steps if self.max_steps > 0 else self.max_epochs
        scheduler_interval = "step" if self.max_steps > 0 else "epoch"

        if self.scheduler_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=scheduler_steps,
                eta_min=self.min_lr,
            )
        elif self.scheduler_name == "linear":
            end_factor = max(self.min_lr / self.lr, 1e-8)
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=end_factor,
                total_iters=scheduler_steps,
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.scheduler_name}")

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": scheduler_interval,
                "frequency": 1,
            },
        }
