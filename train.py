from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple, Union

import h5py

# Reuse the shared model-weight cache across weather nodes. This prevents
# LPIPS/torchvision from re-downloading AlexNet on every new server.
os.environ.setdefault("TORCH_HOME", "/test1/wzq/.cache/torch")

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_info, rank_zero_warn

from lightning_modules.datamodule import RadarDataModule
from lightning_modules.lit_model import LitDiffCast
from lightning_modules.stability import TrainingStabilityGuard
from lightning_modules.runtime_summary import RunSummaryCallback
from utils.common import ensure_dir, count_parameters


def parse_args():
    p = argparse.ArgumentParser(description="PyTorch-Lightning training / testing entrypoint for DiffCast")

    # ---------------- Model ----------------
    p.add_argument("--backbone", type=str, default="phydnet", help="Deterministic model: simvp, phydnet, or a registered migrated model.")
    p.add_argument("--use_diff", action="store_true", help="Use DiffCast residual diffusion wrapper around the deterministic backbone.")
    p.add_argument("--loss_alpha", type=float, default=0.5, help="DiffCast loss weight: total = alpha * diffusion + (1-alpha) * deterministic.")
    p.add_argument("--timesteps", type=int, default=1000, help="Number of diffusion noise levels used during training.")
    p.add_argument("--sampling_timesteps", type=int, default=250, help="Number of DDIM denoising steps used during validation/test sampling.")
    p.add_argument("--probabilistic", type=str, default="none", help="Probability head: none, diffcast, residual_diffusion, temporal_residual_dit, motion_residual_dit, trajres_diffusion, rescasformer, udip, or universal_residual_diffusion.")
    p.add_argument("--deterministic_params_json", type=str, default="{}", help="JSON object forwarded to a migrated deterministic model.")
    p.add_argument("--probabilistic_params_json", type=str, default="{}", help="JSON object forwarded to the selected probabilistic model.")
    p.add_argument("--deterministic_checkpoint", type=str, default=None, help="Optional deterministic checkpoint used to initialize a migrated probabilistic run.")
    p.add_argument("--train_deterministic", action="store_true", help="Fine-tune the deterministic model together with the probabilistic head.")
    p.add_argument("--joint_training", action="store_true", help="Use joint deterministic and probabilistic losses.")
    p.add_argument("--deterministic_loss_weight", type=float, default=0.5)
    p.add_argument("--probabilistic_loss_weight", type=float, default=0.5)
    p.add_argument("--probabilistic_sampling_steps", type=int, default=20)
    p.add_argument("--deterministic_lr", type=float, default=None, help="Optional learning rate for the deterministic parameter group during joint training.")
    p.add_argument("--probabilistic_lr", type=float, default=None, help="Optional learning rate for the probabilistic parameter group.")
    p.add_argument("--joint_warmup_epochs", type=int, default=0, help="Frozen-residual epochs before enabling end-to-end joint training.")

    # ---------------- Data ----------------
    p.add_argument("--dataset", type=str, default="cikm", choices=["cikm", "sevir", "meteo", "meteonet", "shanghai", "lianjiang"])
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--img_size", type=int, default=None, help="Square model resolution. Defaults to 128 except Lianjiang, which uses raw size / --downsample_factor.")
    p.add_argument("--img_height", type=int, default=None, help="Optional rectangular model height. Must be used with --img_width.")
    p.add_argument("--img_width", type=int, default=None, help="Optional rectangular model width. Must be used with --img_height.")
    p.add_argument("--img_channel", type=int, default=1)
    p.add_argument("--seq_len", type=int, default=15)
    p.add_argument("--frames_in", type=int, default=5)
    p.add_argument("--frames_out", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--window_stride", type=int, default=5, help="Lianjiang/SEVIR-style 25-frame window stride.")
    p.add_argument("--downsample_factor", type=int, default=5, help="Lianjiang default spatial downsample factor.")
    p.add_argument("--data_fraction", type=float, default=1.0, help="Fraction of each train/valid/test split to use, in (0, 1].")

    # ---------------- Optimization ----------------
    p.add_argument("--batch_size", type=int, default=4, help="Batch size per GPU/process.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-6, help="Minimum LR for cosine/linear scheduler.")
    p.add_argument("--lr_beta1", type=float, default=0.90)
    p.add_argument("--lr_beta2", type=float, default=0.95)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--scheduler", type=str, default="cosine", choices=["constant", "linear", "cosine"])
    p.add_argument("--grad_acc_step", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--precision", type=str, default="32", help="Lightning precision: 32, 16-mixed, bf16-mixed")
    p.add_argument(
        "--torch_compile",
        action="store_true",
        help="Compile the model.predict training and inference paths with torch.compile.",
    )
    p.add_argument(
        "--torch_compile_backend",
        type=str,
        default="inductor",
        help="Backend forwarded to torch.compile.",
    )
    p.add_argument(
        "--torch_compile_mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="Mode forwarded to torch.compile.",
    )
    p.add_argument(
        "--torch_compile_scope",
        type=str,
        default="auto",
        choices=["auto", "predict", "phydnet_blocks"],
        help=(
            "Compile scope. auto uses safe stateless blocks for PhyDNet and the "
            "whole predict path for other models."
        ),
    )
    p.add_argument(
        "--torch_compile_fullgraph",
        action="store_true",
        help="Require a single full graph instead of allowing graph breaks.",
    )
    p.add_argument(
        "--torch_compile_dynamic",
        action="store_true",
        help="Enable dynamic-shape compilation. Fixed SEVIR shapes normally do not need it.",
    )

    # ---------------- Trainer / Checkpoints ----------------
    p.add_argument("--max_epochs", type=int, default=200, help="Epoch limit used when --max_steps is disabled.")
    p.add_argument("--max_steps", type=int, default=-1, help="Optimizer-step limit. A positive value takes precedence over --max_epochs.")
    p.add_argument("--check_val_every_n_epoch", type=int, default=1, help="Run real-sampling validation every N epochs.")
    p.add_argument("--save_top_k", type=int, default=3)
    p.add_argument("--monitor", type=str, default="val_csi", help="val_mse, val_csi, or val_loss if --val_mode loss")
    p.add_argument("--monitor_mode", type=str, default="max", choices=["min", "max"])
    p.add_argument("--val_mode", type=str, default="sample", choices=["loss", "sample"], help="sample runs real DDIM validation; loss is only for debugging.")
    p.add_argument("--log_every_n_steps", type=int, default=20)
    p.add_argument("--enable_stability_guard", action="store_true", help="Fail safely on non-finite gradients or sustained diffusion-loss spikes.")
    p.add_argument("--last_good_interval", type=int, default=500, help="Optimizer-step interval for an atomic last-good checkpoint.")
    p.add_argument("--loss_guard_warmup_steps", type=int, default=5000)
    p.add_argument("--loss_guard_short_window", type=int, default=100)
    p.add_argument("--loss_guard_long_window", type=int, default=1000)
    p.add_argument("--loss_guard_spike_factor", type=float, default=2.2)
    p.add_argument("--loss_guard_patience", type=int, default=3)
    p.add_argument("--loss_guard_check_interval", type=int, default=100)

    # Important: GPU selection is controlled here, not by export CUDA_VISIBLE_DEVICES.
    # Examples: --devices 0 ; --devices 0,1 ; --devices 2,3 ; --devices 1
    p.add_argument("--devices", type=str, default="0", help="GPU ids visible to Lightning, e.g. '0', '0,1', '2,3'. Use 'cpu' for CPU.")
    p.add_argument("--accelerator", type=str, default="gpu", choices=["gpu", "cpu", "auto"])
    p.add_argument("--strategy", type=str, default="auto", help="Use auto; script switches to ddp automatically when multiple GPUs are selected.")

    # ---------------- Misc ----------------
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp_dir", type=str, default="Exps_PL")
    p.add_argument("--exp_note", type=str, default="debug")
    p.add_argument("--resume", type=str, default=None, help="Path to .ckpt for resume/test.")
    p.add_argument("--weights", type=str, default=None, help="Load a native weights checkpoint, then start with a fresh optimizer or run --test.")
    p.add_argument(
        "--initialize_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Initialize a motion_residual_dit run from a compatible Lightning "
            "checkpoint while starting a fresh optimizer."
        ),
    )
    p.add_argument("--test", action="store_true", help="Only run test from --resume or --weights checkpoint.")
    p.add_argument("--test_save_limit", type=int, default=16, help="Number of test samples to visualize.")
    p.add_argument("--test_save_dir", type=str, default=None, help="Directory for test visualizations and metrics.json.")
    p.add_argument(
        "--test_regime_analysis",
        action="store_true",
        help="Write test-time deterministic-vs-residual-DiT intensity and high-frequency diagnostics.",
    )
    p.add_argument("--visualization_version", type=str, default="v2_history_prediction_gt_residual")
    p.add_argument("--summary_interval_steps", type=int, default=100, help="Write run_summary.json every N optimizer steps.")
    p.add_argument("--skip_flops_profile", action="store_true", help="Skip the one-time diagnostic FLOPs profile.")
    p.add_argument(
        "--timing_warmup_steps",
        type=int,
        default=10,
        help="Training batches excluded from stable step-time estimates.",
    )
    p.add_argument(
        "--timing_sync_cuda",
        action="store_true",
        help="Synchronize CUDA around timed training batches for accurate wall-clock latency.",
    )
    p.add_argument(
        "--inference_timing_warmup_batches",
        type=int,
        default=5,
        help="Test batches excluded from model-only inference latency statistics.",
    )
    p.add_argument(
        "--limit_test_batches",
        type=int,
        default=None,
        help="Optional limit for test batches; useful for visualization-only previews.",
    )
    return p.parse_args()


def validate_args(args) -> None:
    try:
        args.deterministic_params = json.loads(args.deterministic_params_json)
        args.probabilistic_params = json.loads(args.probabilistic_params_json)
    except json.JSONDecodeError as error:
        raise ValueError("model parameter arguments must be valid JSON") from error
    if not isinstance(args.deterministic_params, dict):
        raise ValueError("--deterministic_params_json must decode to a JSON object")
    if not isinstance(args.probabilistic_params, dict):
        raise ValueError("--probabilistic_params_json must decode to a JSON object")
    if args.timing_warmup_steps < 0:
        raise ValueError("--timing_warmup_steps must be non-negative")
    if args.inference_timing_warmup_batches < 0:
        raise ValueError("--inference_timing_warmup_batches must be non-negative")
    args.probabilistic = args.probabilistic.strip().lower()
    if args.use_diff:
        if args.probabilistic not in {"none", "diffcast"}:
            raise ValueError("--use_diff cannot be combined with another --probabilistic model")
        args.probabilistic = "diffcast"
    if args.deterministic_checkpoint and args.probabilistic in {"none", "diffcast"} and not args.test:
        raise ValueError("--deterministic_checkpoint requires a migrated probabilistic model")
    if args.joint_training and args.probabilistic in {"none", "diffcast"}:
        raise ValueError("--joint_training requires a migrated probabilistic model")
    if args.joint_warmup_epochs < 0:
        raise ValueError("--joint_warmup_epochs must be non-negative")
    if args.summary_interval_steps <= 0:
        raise ValueError("--summary_interval_steps must be positive")
    if args.joint_warmup_epochs and not args.joint_training:
        raise ValueError("--joint_warmup_epochs requires --joint_training")
    if args.probabilistic_sampling_steps <= 0:
        raise ValueError("--probabilistic_sampling_steps must be positive")
    initialization_sources = (
        args.resume,
        args.weights,
        args.deterministic_checkpoint,
        args.initialize_from_checkpoint,
    )
    if sum(value is not None for value in initialization_sources) > 1:
        raise ValueError(
            "Use only one of --resume, --weights, --deterministic_checkpoint, "
            "or --initialize_from_checkpoint"
        )
    if args.initialize_from_checkpoint:
        if args.probabilistic != "motion_residual_dit":
            raise ValueError(
                "--initialize_from_checkpoint currently requires "
                "--probabilistic motion_residual_dit"
            )
        if args.test:
            raise ValueError(
                "--initialize_from_checkpoint starts a fresh fine-tuning run; "
                "use --resume to test a completed motion checkpoint"
            )
    if args.deterministic_lr is not None and args.deterministic_lr <= 0:
        raise ValueError("--deterministic_lr must be positive")
    if args.probabilistic_lr is not None and args.probabilistic_lr <= 0:
        raise ValueError("--probabilistic_lr must be positive")
    name = args.dataset.lower()
    if name == "cikm":
        if not (args.seq_len == 15 and args.frames_in == 5 and args.frames_out == 10):
            raise ValueError("CIKM should use --seq_len 15 --frames_in 5 --frames_out 10")
    else:
        if not (args.seq_len == 25 and args.frames_in == 5 and args.frames_out == 20):
            raise ValueError(f"{args.dataset} should use --seq_len 25 --frames_in 5 --frames_out 20")
    if args.frames_out % args.frames_in != 0:
        raise ValueError("frames_out must be divisible by frames_in for current DiffCast segment implementation")
    if args.val_mode == "loss" and args.monitor != "val_loss":
        raise ValueError("When --val_mode loss, use --monitor val_loss")
    if args.val_mode == "sample" and args.monitor not in {"val_mse", "val_csi"}:
        raise ValueError("When --val_mode sample, use --monitor val_mse or val_csi")
    if args.max_epochs <= 0:
        raise ValueError("--max_epochs must be positive")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("--max_steps must be -1 (disabled) or a positive integer")
    if args.enable_stability_guard:
        if args.last_good_interval <= 0:
            raise ValueError("--last_good_interval must be positive")
        if args.loss_guard_short_window <= 0 or args.loss_guard_long_window < args.loss_guard_short_window:
            raise ValueError("loss guard requires 0 < short window <= long window")
        if args.loss_guard_spike_factor <= 1.0:
            raise ValueError("--loss_guard_spike_factor must exceed 1")
        if args.loss_guard_patience <= 0 or args.loss_guard_check_interval <= 0:
            raise ValueError("loss guard patience/check interval must be positive")
    if (args.img_height is None) ^ (args.img_width is None):
        raise ValueError("--img_height and --img_width must be provided together")
    if args.img_height is not None and (args.img_height <= 0 or args.img_width <= 0):
        raise ValueError("--img_height/--img_width must be positive")
    if args.img_size is not None and args.img_size <= 0:
        raise ValueError("--img_size must be positive when provided")
    if args.window_stride <= 0:
        raise ValueError("--window_stride must be positive")
    if args.downsample_factor <= 0:
        raise ValueError("--downsample_factor must be positive")
    if not (0.0 < args.data_fraction <= 1.0):
        raise ValueError("--data_fraction must be in (0, 1]")


def infer_lianjiang_image_size(data_path: str, downsample_factor: int, split: str = "train") -> Tuple[int, int]:
    from datasets.lianjiang import resolve_h5_path

    resolved_path = resolve_h5_path(data_path)
    with h5py.File(str(resolved_path), "r") as f:
        if split not in f:
            available = list(f.keys())
            raise KeyError(f"Split {split!r} not found in {resolved_path}. Available keys: {available}")
        ds = f[split]
        if ds.ndim != 4:
            raise ValueError(f"Expected Lianjiang {split!r} shape [N,T,H,W], got {ds.shape}")
        raw_h, raw_w = int(ds.shape[2]), int(ds.shape[3])
        if bool(f.attrs.get("lianjiang_preprocessed", False)):
            return raw_h, raw_w
    return max(1, raw_h // downsample_factor), max(1, raw_w // downsample_factor)


def resolve_model_image_size(args) -> int | tuple[int, int]:
    if args.img_height is not None:
        return int(args.img_height), int(args.img_width)
    if args.img_size is not None:
        return int(args.img_size)
    if args.dataset.lower() == "lianjiang":
        return infer_lianjiang_image_size(args.data_path, args.downsample_factor)
    return 128


def parse_devices(devices: str) -> Union[int, List[int], str]:
    """Parse Lightning devices from CLI.

    - "0"      -> [0]      use physical GPU 0
    - "0,1"    -> [0, 1]   use physical GPUs 0 and 1
    - "2,3"    -> [2, 3]   use physical GPUs 2 and 3
    - "1" can be ambiguous in Lightning if parsed as int. Here we treat a single
      digit as a concrete GPU id list, so --devices 1 means physical GPU 1.
    - "cpu"    -> 1        with accelerator="cpu"
    """
    devices = str(devices).strip().lower()
    if devices == "cpu":
        return 1
    if devices == "auto":
        return "auto"
    if "," in devices:
        return [int(x.strip()) for x in devices.split(",") if x.strip()]
    if devices.isdigit():
        return [int(devices)]
    raise ValueError(f"Invalid --devices value: {devices}")


def num_selected_devices(parsed_devices: Union[int, List[int], str]) -> int:
    if isinstance(parsed_devices, list):
        return len(parsed_devices)
    if isinstance(parsed_devices, int):
        return parsed_devices
    if parsed_devices == "auto":
        return torch.cuda.device_count() if torch.cuda.is_available() else 1
    return 1



def is_lightning_checkpoint_path(path: str) -> bool:
    """Only .ckpt is treated as a Lightning checkpoint."""
    return str(path).lower().endswith(".ckpt")


def _strip_module_prefix(key: str) -> str:
    return key[len("module."):] if key.startswith("module.") else key


def load_diffcast_official_checkpoint(lit_model: pl.LightningModule, ckpt_path: str) -> None:
    """Load original DiffCast .pt/.pth checkpoint.

    Original DiffCast saves:
        ckpt["model"] = GaussianDiffusion.state_dict()

    Current LightningModule stores GaussianDiffusion under:
        lit_model.model

    Therefore each original key gets one outer prefix:
        betas                  -> model.betas
        model.init_conv.weight -> model.model.init_conv.weight
        backbone_net.xxx       -> model.backbone_net.xxx
        ctx_net.xxx            -> model.ctx_net.xxx

    This function only loads model weights. It does not restore optimizer,
    scheduler, epoch, or EMA state.
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise KeyError(
            f"Expected original DiffCast checkpoint with key 'model', "
            f"but got keys: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}"
        )

    raw_state = ckpt["model"]
    if not isinstance(raw_state, dict):
        raise TypeError(f"ckpt['model'] should be a state_dict, got {type(raw_state)}")

    non_tensor_keys = [k for k, v in raw_state.items() if not torch.is_tensor(v)]
    if non_tensor_keys:
        raise TypeError(f"ckpt['model'] contains non-tensor values: {non_tensor_keys[:20]}")

    load_state = {
        f"model.{_strip_module_prefix(key)}": value
        for key, value in raw_state.items()
    }

    missing, unexpected = lit_model.load_state_dict(load_state, strict=True)

    if missing or unexpected:
        raise RuntimeError(
            f"Original DiffCast checkpoint did not load cleanly. "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )

    step = ckpt.get("step", None)
    msg = f"Loaded original DiffCast checkpoint: {ckpt_path}"
    if step is not None:
        msg += f" at step={step}"
    msg += f", tensors={len(load_state)}"
    rank_zero_info(msg)


def load_native_weights(lit_model: pl.LightningModule, checkpoint_path: str) -> dict:
    """Load a converted full-model state without restoring optimizer state."""
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("native weights checkpoint must be a dictionary")
    state = payload.get("state_dict")
    if not isinstance(state, dict):
        raise KeyError("native weights checkpoint requires a state_dict")
    missing, unexpected = lit_model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            "native weights checkpoint did not load cleanly: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}"
        )
    rank_zero_info(
        "Loaded native weights checkpoint "
        f"{checkpoint_path}; legacy_epoch={payload.get('legacy_epoch')}, "
        f"legacy_step={payload.get('legacy_step')}"
    )
    return payload


def load_motion_finetune_checkpoint(
    lit_model: pl.LightningModule,
    checkpoint_path: str,
) -> dict[str, object]:
    """Load every shared tensor and allow only newly added motion parameters."""

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise TypeError("initialization checkpoint must be a Lightning state_dict")
    state = payload["state_dict"]
    missing, unexpected = lit_model.load_state_dict(state, strict=False)
    allowed_markers = (".motion_encoder.", ".motion_fusers.")
    invalid_missing = [
        key for key in missing if not any(marker in key for marker in allowed_markers)
    ]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "motion checkpoint initialization was not exact: "
            f"invalid_missing={invalid_missing[:8]}, unexpected={list(unexpected)[:8]}"
        )
    rank_zero_info(
        "Initialized motion_residual_dit from compatible Lightning checkpoint "
        f"{checkpoint_path}; shared_tensors={len(state)}, "
        f"new_motion_tensors={len(missing)}, source_epoch={payload.get('epoch')}, "
        f"source_step={payload.get('global_step')}"
    )
    return {
        "source_epoch": payload.get("epoch"),
        "source_step": payload.get("global_step"),
        "shared_tensors": len(state),
        "new_motion_tensors": len(missing),
    }


def load_deterministic_checkpoint(lit_model: pl.LightningModule, checkpoint_path: str) -> None:
    """Load either a migrated wrapper checkpoint or a bare deterministic state dict."""
    loader = getattr(lit_model.model, "load_deterministic_checkpoint", None)
    if callable(loader):
        loader(checkpoint_path)
        return

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("deterministic checkpoint must contain a state dictionary")
    state = payload.get("state_dict", payload.get("model", payload))
    if not isinstance(state, dict):
        raise TypeError("deterministic checkpoint state_dict must be a dictionary")
    normalized = {
        str(key).removeprefix("module.").removeprefix("model."): value
        for key, value in state.items()
        if torch.is_tensor(value)
    }
    missing, unexpected = lit_model.model.load_state_dict(normalized, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "deterministic checkpoint is incompatible with the selected backbone: "
            f"missing={list(missing)[:8]}, unexpected={list(unexpected)[:8]}"
        )
    rank_zero_info(
        f"Loaded bare deterministic checkpoint: {checkpoint_path}; "
        f"tensors={len(normalized)}"
    )


def apply_native_weights_spec(args) -> None:
    """Use a converted checkpoint's sidecar to reconstruct its model exactly."""
    if not args.weights:
        return
    checkpoint = Path(args.weights)
    sidecar = checkpoint.with_suffix(".json")
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
    spec = metadata.get("model_spec")
    if not isinstance(spec, dict):
        raise KeyError(f"native weights checkpoint has no model_spec: {checkpoint}")
    args.backbone = str(spec["backbone"])
    args.probabilistic = str(spec["probabilistic"])
    args.deterministic_params_json = json.dumps(
        spec.get("deterministic_params", {})
    )
    args.probabilistic_params_json = json.dumps(
        spec.get("probabilistic_params", {})
    )
    args.frames_in = int(spec["frames_in"])
    args.frames_out = int(spec["frames_out"])
    args.seq_len = args.frames_in + args.frames_out
    args.img_size = int(spec["img_size"])
    args.joint_training = bool(spec.get("joint_training", False))
    if args.joint_training:
        args.train_deterministic = True


def main():
    args = parse_args()
    apply_native_weights_spec(args)
    validate_args(args)
    model_img_size = resolve_model_image_size(args)
    if isinstance(model_img_size, tuple):
        resolved_h, resolved_w = model_img_size
    else:
        resolved_h = resolved_w = int(model_img_size)
    args.resolved_img_height = int(resolved_h)
    args.resolved_img_width = int(resolved_w)

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("medium")

    pl.seed_everything(args.seed, workers=True)

    parsed_devices = parse_devices(args.devices)
    if args.devices.lower() == "cpu":
        args.accelerator = "cpu"
    selected_device_count = num_selected_devices(parsed_devices)
    strategy = args.strategy
    if strategy == "auto" and args.accelerator != "cpu" and selected_device_count > 1:
        strategy = "ddp"

    if args.probabilistic == "none":
        model_tag = f"Single{args.backbone}"
    elif args.probabilistic == "diffcast":
        model_tag = f"Diff{args.backbone}"
    else:
        model_tag = f"{args.backbone}_{args.probabilistic}"
    exp_name = f"{model_tag}_{args.dataset}_{args.exp_note}"
    rank_zero_info(
        f"Resolved model image size: {args.resolved_img_height}x{args.resolved_img_width}"
    )

    # In test mode, do not create Exps_PL/<debug>/... just for logging.
    # Default test outputs go to test_outputs/<experiment_or_ckpt_name>/.
    if args.test:
        if args.resume is None and args.weights is None and args.deterministic_checkpoint is None:
            raise ValueError("--test requires --resume, --weights, or --deterministic_checkpoint")
        selected_checkpoint = args.resume or args.weights or args.deterministic_checkpoint
        ckpt_stem = Path(selected_checkpoint).stem
        default_test_dir = Path("test_outputs") / f"{model_tag}_{args.dataset}_{ckpt_stem}"
        test_save_dir = args.test_save_dir or str(default_test_dir)
        exp_dir = None
        ckpt_dir = None
    else:
        exp_dir = ensure_dir(Path(args.exp_dir) / exp_name)
        ckpt_dir = ensure_dir(exp_dir / "checkpoints")
        test_save_dir = args.test_save_dir or str(exp_dir / "test_samples")

    dm = RadarDataModule(
        dataset=args.dataset,
        data_path=args.data_path,
        img_size=model_img_size,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        window_stride=args.window_stride,
        downsample_factor=args.downsample_factor,
        data_fraction=args.data_fraction,
    )
    dm.setup()
    test_length = len(dm.test_dataset) if dm.test_dataset is not None else "unavailable"
    rank_zero_info(
        f"Data fraction: {args.data_fraction}; "
        f"split lengths train={len(dm.train_dataset)}, valid={len(dm.valid_dataset)}, test={test_length}"
    )
    if args.test and dm.test_dataset is None:
        raise ValueError("The selected Lianjiang data file has no test split yet.")

    lit_model = LitDiffCast(
        backbone=args.backbone,
        use_diff=args.use_diff,
        img_channel=args.img_channel,
        img_size=model_img_size,
        frames_in=args.frames_in,
        frames_out=args.frames_out,
        lr=args.lr,
        min_lr=args.min_lr,
        lr_beta1=args.lr_beta1,
        lr_beta2=args.lr_beta2,
        weight_decay=args.weight_decay,
        scheduler=args.scheduler,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        loss_alpha=args.loss_alpha,
        pixel_scale=dm.pixel_scale,
        thresholds=dm.thresholds,
        val_mode=args.val_mode,
        visual_save_fn=dm.visual_save_fn,
        test_save_dir=test_save_dir,
        test_save_limit=args.test_save_limit,
        test_regime_analysis=args.test_regime_analysis,
        seed=args.seed,
        run_hparams=vars(args),
        visualization_version=args.visualization_version,
        deterministic_params=args.deterministic_params,
        probabilistic_name=args.probabilistic,
        probabilistic_params=args.probabilistic_params,
        freeze_deterministic=not args.train_deterministic,
        joint_training=args.joint_training,
        deterministic_loss_weight=args.deterministic_loss_weight,
        probabilistic_loss_weight=args.probabilistic_loss_weight,
        probabilistic_sampling_steps=args.probabilistic_sampling_steps,
        deterministic_lr=args.deterministic_lr,
        probabilistic_lr=args.probabilistic_lr,
        joint_warmup_epochs=args.joint_warmup_epochs,
        torch_compile_enabled=args.torch_compile,
        torch_compile_backend=args.torch_compile_backend,
        torch_compile_mode=args.torch_compile_mode,
        torch_compile_scope=args.torch_compile_scope,
        torch_compile_fullgraph=args.torch_compile_fullgraph,
        torch_compile_dynamic=args.torch_compile_dynamic,
        inference_timing_warmup_batches=args.inference_timing_warmup_batches,
    )

    if args.deterministic_checkpoint:
        load_deterministic_checkpoint(lit_model, args.deterministic_checkpoint)
    if args.weights:
        load_native_weights(lit_model, args.weights)
    if args.initialize_from_checkpoint:
        load_motion_finetune_checkpoint(lit_model, args.initialize_from_checkpoint)

    if args.test:
        callbacks = []
        logger = False
        enable_checkpointing = False
    else:
        filename = "epoch={epoch:03d}-step={step}-" + args.monitor + "={" + args.monitor + ":.5f}"
        checkpoint_cb = ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="best_csi-" + filename,
            monitor=args.monitor,
            mode=args.monitor_mode,
            save_top_k=args.save_top_k,
            save_last=not args.enable_stability_guard,
            every_n_epochs=args.check_val_every_n_epoch,
            auto_insert_metric_name=False,
        )
        best_loss_cb = ModelCheckpoint(
            dirpath=str(ckpt_dir / "best_val_loss"),
            filename="best_loss-epoch={epoch:03d}-step={step}-val_loss={val_loss:.5f}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            save_last=False,
            every_n_epochs=args.check_val_every_n_epoch,
            auto_insert_metric_name=False,
        )
        lr_interval = "step" if args.max_steps > 0 else "epoch"
        lr_monitor = LearningRateMonitor(logging_interval=lr_interval)
        callbacks = [checkpoint_cb, best_loss_cb, lr_monitor]
        if args.enable_stability_guard:
            callbacks.insert(
                0,
                TrainingStabilityGuard(
                    event_path=ckpt_dir / "stability_events.jsonl",
                    last_good_path=ckpt_dir / "last_good" / "last.ckpt",
                    last_good_interval=args.last_good_interval,
                    loss_warmup_steps=args.loss_guard_warmup_steps,
                    short_window=args.loss_guard_short_window,
                    long_window=args.loss_guard_long_window,
                    loss_spike_factor=args.loss_guard_spike_factor,
                    loss_spike_patience=args.loss_guard_patience,
                    loss_check_interval=args.loss_guard_check_interval,
                ),
            )

        # DDP re-executes this entry point once per rank.  Letting each rank
        # auto-discover a logger version races on shared storage: one process
        # can attempt the first event write before another has finished making
        # the version directory.  Fix the version and create the paths before
        # constructing either logger so all ranks share one stable location.
        tb_version = 0
        csv_version = 0
        ensure_dir(exp_dir / "tb_logs" / f"version_{tb_version}")
        ensure_dir(exp_dir / "csv_logs" / f"version_{csv_version}")
        tb_logger = TensorBoardLogger(
            save_dir=str(exp_dir), name="tb_logs", version=tb_version
        )
        csv_logger = CSVLogger(
            save_dir=str(exp_dir), name="csv_logs", version=csv_version
        )
        logger = [tb_logger, csv_logger]
        enable_checkpointing = True

        callbacks.insert(
            0,
            RunSummaryCallback(
                summary_path=exp_dir / "run_summary.json",
                experiment={
                    "experiment_name": exp_name,
                    "backbone": args.backbone,
                    "probabilistic": args.probabilistic,
                    "dataset": args.dataset,
                    "data_path": args.data_path,
                    "seed": args.seed,
                    "precision": args.precision,
                    "devices": args.devices,
                    "batch_size_per_gpu": args.batch_size,
                    "max_steps": args.max_steps,
                    "max_epochs": args.max_epochs,
                    "joint_training": args.joint_training,
                    "joint_warmup_epochs": args.joint_warmup_epochs,
                    "probabilistic_params": args.probabilistic_params,
                    "torch_compile": args.torch_compile,
                    "torch_compile_backend": args.torch_compile_backend,
                    "torch_compile_mode": args.torch_compile_mode,
                    "torch_compile_scope": args.torch_compile_scope,
                    "torch_compile_fullgraph": args.torch_compile_fullgraph,
                    "torch_compile_dynamic": args.torch_compile_dynamic,
                },
                frames_in=args.frames_in,
                frames_out=args.frames_out,
                channels=args.img_channel,
                image_height=args.resolved_img_height,
                image_width=args.resolved_img_width,
                sampling_steps=(
                    args.probabilistic_sampling_steps
                    if args.probabilistic not in {"", "none"}
                    else None
                ),
        resume_path=args.resume or args.initialize_from_checkpoint,
                summary_interval_steps=args.summary_interval_steps,
                profile_flops=not args.skip_flops_profile,
                timing_warmup_steps=args.timing_warmup_steps,
                timing_sync_cuda=args.timing_sync_cuda,
            ),
        )

    trainer_max_epochs = -1 if args.max_steps > 0 else args.max_epochs
    if args.max_steps > 0:
        rank_zero_info(
            f"Training limit: {args.max_steps} optimizer steps; "
            f"{args.scheduler} scheduler updates every step."
        )

    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=parsed_devices,
        strategy=strategy,
        precision=args.precision,
        max_epochs=trainer_max_epochs,
        max_steps=args.max_steps,
        accumulate_grad_batches=args.grad_acc_step,
        gradient_clip_val=args.max_grad_norm,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=args.log_every_n_steps,
        enable_checkpointing=enable_checkpointing,
        enable_progress_bar=True,
        limit_test_batches=args.limit_test_batches if args.limit_test_batches is not None else 1.0,
    )

    if args.test:
        if args.weights:
            trainer.test(lit_model, datamodule=dm, ckpt_path=None)
            return
        if args.deterministic_checkpoint:
            # Native deterministic checkpoints are initialized into the new
            # framework model before test; they are not Lightning resume files.
            trainer.test(lit_model, datamodule=dm, ckpt_path=None)
            return

        resume_suffix = Path(args.resume).suffix.lower()

        if resume_suffix == ".ckpt":
            trainer.test(lit_model, datamodule=dm, ckpt_path=args.resume)
        elif args.probabilistic != "diffcast":
            raise ValueError(
                "Migrated probabilistic models are tested from Lightning .ckpt files. "
                "Use --deterministic_checkpoint only to initialize training."
            )
        elif resume_suffix in {".pt", ".pth"}:
            load_diffcast_official_checkpoint(lit_model, args.resume)
            trainer.test(lit_model, datamodule=dm, ckpt_path=None)
        else:
            rank_zero_warn(
                f"Unknown checkpoint suffix {resume_suffix!r}; "
                "treating it as an original DiffCast/PyTorch checkpoint."
            )
            load_diffcast_official_checkpoint(lit_model, args.resume)
            trainer.test(lit_model, datamodule=dm, ckpt_path=None)
        return

    if args.initialize_from_checkpoint is not None:
        trainer.fit(lit_model, datamodule=dm, ckpt_path=None)
    elif args.resume is not None and Path(args.resume).suffix.lower() in {".pt", ".pth"}:
        if args.probabilistic != "diffcast":
            raise ValueError(
                "Migrated probabilistic training resumes from Lightning .ckpt files. "
                "Use --deterministic_checkpoint for deterministic initialization."
            )
        rank_zero_warn(
            "Non-Lightning .pt/.pth passed to --resume during training. "
            "It will be loaded as model initialization only; optimizer/scheduler state will not be restored."
        )
        load_diffcast_official_checkpoint(lit_model, args.resume)
        trainer.fit(lit_model, datamodule=dm, ckpt_path=None)
    else:
        trainer.fit(lit_model, datamodule=dm, ckpt_path=args.resume)

if __name__ == "__main__":
    main()
