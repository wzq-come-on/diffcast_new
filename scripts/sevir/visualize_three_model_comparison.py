#!/usr/bin/env python3
"""Create aligned five-row SEVIR comparisons for SimVP, DiffCast, and DiT.

The script selects examples from the test ground truth before inference, so
all three models see exactly the same input windows.  Rain regimes use the
maximum future VIL value: light [16, 74), moderate [74, 160), heavy >=160.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from matplotlib import colors
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.sevir import SEVIRH5Dataset  # noqa: E402
from lightning_modules.lit_model import LitDiffCast  # noqa: E402
from train import load_deterministic_checkpoint, load_diffcast_official_checkpoint  # noqa: E402


VIL_COLORS = [
    "#000000", "#32cd32", "#16a516", "#087208", "#005500",
    "#ffff00", "#f5b000", "#f07800", "#e04400", "#b00000", "#e000e0",
]
VIL_BOUNDARIES = [0, 16, 31, 59, 74, 100, 133, 160, 181, 219, 255, 256]
VIL_TICKS = VIL_BOUNDARIES[:-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--simvp_checkpoint", required=True)
    parser.add_argument("--diffcast_checkpoint", required=True)
    parser.add_argument("--dit_checkpoint", required=True)
    parser.add_argument("--residual_stats", default="/test1/wzq/Weather/diffcast_new/artifacts/calibration/simvp_residual_stats_train_5to20_new_full.json")
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples_per_regime", type=int, default=3)
    parser.add_argument("--light_indices", default=None, help="Comma-separated test indices; overrides automatic light selection.")
    parser.add_argument("--moderate_indices", default=None, help="Comma-separated test indices; overrides automatic moderate selection.")
    parser.add_argument("--heavy_indices", default=None, help="Comma-separated test indices; overrides automatic heavy selection.")
    parser.add_argument("--batch_size", type=int, default=3)
    parser.add_argument("--diffcast_sampling_steps", type=int, default=20)
    return parser.parse_args()


def parse_indices(value: str | None) -> list[int] | None:
    if value is None:
        return None
    indices = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not indices:
        raise ValueError("Explicit index list cannot be empty")
    return indices


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)


def build_lit(*, use_diff: bool, probabilistic: str, args: argparse.Namespace) -> LitDiffCast:
    prob_params = {}
    if probabilistic == "temporal_residual_dit":
        prob_params = {
            "image_size": 128,
            "patch_size": 4,
            "hidden_size": 256,
            "depth": 8,
            "num_heads": 8,
            "mlp_ratio": 4.0,
            "high_frequency_channels": 48,
            "gradient_checkpointing": True,
            "diffusion_steps": 1000,
            "prediction_type": "v",
            "residual_stats_path": args.residual_stats,
            "x0_clip": 5.0,
            "x0_clip_quantile": 0.995,
            "high_frequency_loss_weight": 0.10,
            "intensity_loss_weight": 0.05,
            "intensity_threshold": 0.40,
            "intensity_temperature": 0.08,
        }
    return LitDiffCast(
        backbone="simvp",
        use_diff=use_diff,
        img_channel=1,
        img_size=128,
        frames_in=5,
        frames_out=20,
        lr=1e-4,
        min_lr=1e-6,
        lr_beta1=0.9,
        lr_beta2=0.999,
        weight_decay=0.0,
        scheduler="cosine",
        max_epochs=1,
        timesteps=1000,
        sampling_timesteps=(args.diffcast_sampling_steps if use_diff else 20),
        loss_alpha=0.5,
        pixel_scale=255.0,
        thresholds=[16, 74, 133, 160, 181, 219],
        test_save_limit=0,
        seed=args.seed,
        probabilistic_name=probabilistic,
        probabilistic_params=prob_params,
        freeze_deterministic=True,
        probabilistic_sampling_steps=20,
        run_hparams={"seed": args.seed},
    )


def load_model(kind: str, checkpoint: str, args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    if kind == "simvp":
        lit = build_lit(use_diff=False, probabilistic="none", args=args)
        load_deterministic_checkpoint(lit, checkpoint)
    elif kind == "diffcast":
        lit = build_lit(use_diff=True, probabilistic="none", args=args)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "state_dict" in payload:
            lit.load_state_dict(payload["state_dict"], strict=True)
        else:
            load_diffcast_official_checkpoint(lit, checkpoint)
    elif kind == "dit":
        lit = build_lit(use_diff=False, probabilistic="temporal_residual_dit", args=args)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        lit.load_state_dict(payload["state_dict"], strict=True)
    else:
        raise ValueError(kind)
    model = lit.model.to(device).eval()
    return model


@torch.inference_mode()
def predict(model: torch.nn.Module, batches: list[torch.Tensor], seed: int, device: torch.device) -> torch.Tensor:
    seed_everything(seed)
    outputs = []
    for batch in batches:
        history = batch[:, :5].to(device, non_blocking=True)
        if hasattr(model, "predict"):
            prediction, _ = model.predict(frames_in=history, compute_loss=False, T_out=20)
        else:
            prediction = model(history)
        outputs.append(prediction.detach().cpu().clamp(0.0, 1.0))
    return torch.cat(outputs, dim=0)


def choose_indices(dataset: SEVIRH5Dataset, count: int) -> tuple[dict[str, list[int]], dict[int, float]]:
    candidates = {"light": [], "moderate": [], "heavy": []}
    max_vil_by_index = {}
    target = {"light": 45.0, "moderate": 110.0, "heavy": 200.0}
    for index in range(len(dataset)):
        sequence = dataset[index].numpy()[:, 0]
        max_vil = float(sequence[5:].max() * 255.0)
        max_vil_by_index[index] = max_vil
        if 16.0 <= max_vil < 74.0:
            regime = "light"
        elif 74.0 <= max_vil < 160.0:
            regime = "moderate"
        elif max_vil >= 160.0:
            regime = "heavy"
        else:
            continue
        candidates[regime].append(index)

    selected = {}
    for regime, values in candidates.items():
        values.sort(key=lambda i: abs(max_vil_by_index[i] - target[regime]))
        selected[regime] = values[:count]
        if len(selected[regime]) < count:
            raise RuntimeError(
                f"Only {len(selected[regime])} samples available for {regime}; "
                f"requested {count}"
            )
    return selected, max_vil_by_index


def choose_explicit_indices(
    dataset: SEVIRH5Dataset,
    explicit: dict[str, list[int] | None],
) -> tuple[dict[str, list[int]], dict[int, float]]:
    selected: dict[str, list[int]] = {}
    max_vil_by_index: dict[int, float] = {}
    for regime, indices in explicit.items():
        if indices is None:
            raise ValueError(f"Explicit indices must be provided for all regimes; missing {regime}")
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate indices in {regime}: {indices}")
        for index in indices:
            if index < 0 or index >= len(dataset):
                raise IndexError(f"{regime} index {index} outside test set of size {len(dataset)}")
            sequence = dataset[index].numpy()[:, 0]
            max_vil = float(sequence[5:].max() * 255.0)
            if regime == "light" and not 16.0 <= max_vil < 74.0:
                raise ValueError(f"Index {index} has max VIL {max_vil:.1f}, not light")
            if regime == "moderate" and not 74.0 <= max_vil < 160.0:
                raise ValueError(f"Index {index} has max VIL {max_vil:.1f}, not moderate")
            if regime == "heavy" and max_vil < 160.0:
                raise ValueError(f"Index {index} has max VIL {max_vil:.1f}, not heavy")
            selected[regime] = list(indices)
            max_vil_by_index[index] = max_vil
    return selected, max_vil_by_index


def draw_comparison(history: np.ndarray, gt: np.ndarray, predictions: dict[str, np.ndarray], save_path: Path, title: str) -> None:
    history = np.clip(history, 0, 1) * 255.0
    gt = np.clip(gt, 0, 1) * 255.0
    pred = {key: np.clip(value, 0, 1) * 255.0 for key, value in predictions.items()}
    n_cols = 20
    cmap = colors.ListedColormap(VIL_COLORS)
    norm = colors.BoundaryNorm(VIL_BOUNDARIES, cmap.N, clip=True)
    fig, axes = plt.subplots(5, n_cols, figsize=(1.22 * n_cols, 6.8), squeeze=False)
    rows = [
        ("Input", history, 5),
        ("Ground Truth", gt, 20),
        ("SimVP", pred["simvp"], 20),
        ("SimVP + DiffCast", pred["diffcast"], 20),
        ("SimVP + DiT", pred["dit"], 20),
    ]
    for row_index, (label, sequence, length) in enumerate(rows):
        for col in range(n_cols):
            axis = axes[row_index, col]
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_aspect("equal")
            if col < length:
                axis.imshow(sequence[col], cmap=cmap, norm=norm, interpolation="nearest")
                axis.set_title((f"t-{5-col-1}" if row_index == 0 else f"t+{col+1}"), fontsize=7, pad=1)
            else:
                axis.axis("off")
        axes[row_index, 0].set_ylabel(label, fontsize=9, rotation=90, labelpad=8, va="center")
    fig.suptitle(title, fontsize=12, y=0.995)
    cax = fig.add_axes([0.91, 0.14, 0.014, 0.72])
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(mappable, cax=cax, ticks=VIL_TICKS)
    colorbar.set_label("VIL", fontsize=9)
    colorbar.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.045, right=0.895, top=0.95, bottom=0.03, wspace=0.015, hspace=0.22)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    dataset = SEVIRH5Dataset(args.data_path, split="test", img_size=128, seq_len=25)
    explicit = {
        "light": parse_indices(args.light_indices),
        "moderate": parse_indices(args.moderate_indices),
        "heavy": parse_indices(args.heavy_indices),
    }
    if any(value is not None for value in explicit.values()):
        selected, max_vil_by_index = choose_explicit_indices(dataset, explicit)
    else:
        selected, max_vil_by_index = choose_indices(dataset, args.samples_per_regime)
    indices = [index for regime in ("light", "moderate", "heavy") for index in selected[regime]]
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=device.type == "cuda")
    batches = [batch for batch in loader]

    models = {
        "simvp": load_model("simvp", args.simvp_checkpoint, args, device),
        "diffcast": load_model("diffcast", args.diffcast_checkpoint, args, device),
        "dit": load_model("dit", args.dit_checkpoint, args, device),
    }
    predictions = {
        name: predict(model, batches, args.seed, device)
        for name, model in models.items()
    }

    records = []
    offset = 0
    for regime in ("light", "moderate", "heavy"):
        regime_dir = output_dir / regime
        regime_dir.mkdir(parents=True, exist_ok=True)
        for local_index, dataset_index in enumerate(selected[regime]):
            sample = dataset[dataset_index].numpy()[:, 0]
            row_predictions = {
                name: values[offset + local_index].numpy()[:, 0]
                for name, values in predictions.items()
            }
            filename = f"{regime}-{local_index:02d}-dataset-{dataset_index:05d}.png"
            draw_comparison(
                sample[:5],
                sample[5:],
                row_predictions,
                regime_dir / filename,
                f"SEVIR {regime} | dataset index {dataset_index} | GT max VIL {max_vil_by_index[dataset_index]:.1f}",
            )
            records.append({
                "regime": regime,
                "dataset_index": dataset_index,
                "gt_max_vil": max_vil_by_index[dataset_index],
                "gt_area_fraction_ge16": float((sample[5:] * 255.0 >= 16.0).mean()),
                "gt_area_fraction_ge31": float((sample[5:] * 255.0 >= 31.0).mean()),
                "file": str(Path(regime) / filename),
            })
        offset += len(selected[regime])

    manifest = {
        "seed": args.seed,
        "definition": {"light": "[16,74)", "moderate": "[74,160)", "heavy": ">=160"},
        "selection": "explicit indices" if any(value is not None for value in explicit.values()) else "automatic max-VIL selection",
        "checkpoints": {
            "simvp": args.simvp_checkpoint,
            "diffcast": args.diffcast_checkpoint,
            "dit": args.dit_checkpoint,
        },
        "records": records,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
