#!/usr/bin/env python3
"""Render input/ground-truth contact sheets for manual SEVIR case selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors


VIL_COLORS = [
    "#000000", "#32cd32", "#16a516", "#087208", "#005500",
    "#ffff00", "#f5b000", "#f07800", "#e04400", "#b00000", "#e000e0",
]
VIL_BOUNDARIES = [0, 16, 31, 59, 74, 100, 133, 160, 181, 219, 255, 256]
VIL_TICKS = VIL_BOUNDARIES[:-1]


def parse_indices(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def render(data_path: str, output: str, light: str, moderate: str, heavy: str) -> None:
    groups = [
        ("light", parse_indices(light)),
        ("moderate", parse_indices(moderate)),
        ("heavy", parse_indices(heavy)),
    ]
    cmap = colors.ListedColormap(VIL_COLORS)
    norm = colors.BoundaryNorm(VIL_BOUNDARIES, cmap.N, clip=True)

    with h5py.File(data_path, "r") as handle:
        total = sum(len(indices) for _, indices in groups)
        fig, axes = plt.subplots(
            total * 2,
            20,
            figsize=(30, max(3.2, total * 1.35)),
            squeeze=False,
        )
        row = 0
        for regime, indices in groups:
            for index in indices:
                sequence = handle["test"][index]
                future = sequence[5:]
                max_vil = int(future.max())
                area16 = float((future >= 16).mean())
                area31 = float((future >= 31).mean())
                title = (
                    f"{regime} {index} | max={max_vil} | "
                    f"area>=16={area16:.3f} | area>=31={area31:.3f}"
                )
                for col in range(20):
                    axis = axes[row, col]
                    axis.imshow(sequence[col], cmap=cmap, norm=norm, interpolation="nearest")
                    axis.set_xticks([])
                    axis.set_yticks([])
                    if col < 5:
                        axis.set_title(f"t-{5 - col - 1}", fontsize=7, pad=1)
                axes[row, 0].set_ylabel("Input", fontsize=8)
                axes[row, 0].set_title(title, fontsize=8, loc="left", pad=8)

                for col in range(20):
                    axis = axes[row + 1, col]
                    axis.imshow(future[col], cmap=cmap, norm=norm, interpolation="nearest")
                    axis.set_xticks([])
                    axis.set_yticks([])
                    axis.set_title(f"t+{col + 1}", fontsize=7, pad=1)
                axes[row + 1, 0].set_ylabel("GT", fontsize=8)
                row += 2

        cax = fig.add_axes([0.92, 0.2, 0.012, 0.6])
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        colorbar = fig.colorbar(mappable, cax=cax, ticks=VIL_TICKS)
        colorbar.set_label("VIL", fontsize=9)
        colorbar.ax.tick_params(labelsize=7)
        fig.subplots_adjust(left=0.025, right=0.9, top=0.98, bottom=0.02, wspace=0.02, hspace=0.5)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--light", required=True)
    parser.add_argument("--moderate", required=True)
    parser.add_argument("--heavy", required=True)
    args = parser.parse_args()
    render(args.data_path, args.output, args.light, args.moderate, args.heavy)


if __name__ == "__main__":
    main()
