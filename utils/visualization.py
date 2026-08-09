from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

plt.switch_backend("agg")


HMF_COLORS = np.array([
    [82, 82, 82],
    [252, 141, 89],
    [255, 255, 191],
    [145, 191, 219],
]) / 255.0

# Match the discrete VIL palette used by the PhyRD paper visualizations. The
# color boundaries are in original 0--255 VIL units, not normalized values.
VIL_COLORS = [
    "#000000", "#32cd32", "#16a516", "#087208", "#005500",
    "#ffff00", "#f5b000", "#f07800", "#e04400", "#b00000", "#e000e0",
]
VIL_BOUNDARIES = [0, 16, 31, 59, 74, 100, 133, 160, 181, 219, 255, 256]
VIL_TICKS = VIL_BOUNDARIES[:-1]


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _squeeze_to_thw(x, name: str) -> np.ndarray:
    x = np.asarray(x).squeeze()
    if x.ndim != 3:
        raise ValueError(f"{name} should be [T,H,W] after squeeze, got shape={x.shape}")
    return x


def _auto_crop_slices(seqs: Sequence[Optional[np.ndarray]], eps: float = 1e-8, margin: int = 1):
    """Find a shared crop box from history/target frames to remove padded black borders."""
    mask = None
    for seq in seqs:
        if seq is None:
            continue
        if seq.ndim != 3:
            continue
        cur = np.any(np.abs(seq) > eps, axis=0)
        mask = cur if mask is None else (mask | cur)

    if mask is None or not np.any(mask):
        return slice(None), slice(None)

    ys, xs = np.where(mask)
    y0 = max(int(ys.min()) - margin, 0)
    y1 = min(int(ys.max()) + margin + 1, mask.shape[0])
    x0 = max(int(xs.min()) - margin, 0)
    x1 = min(int(xs.max()) + margin + 1, mask.shape[1])
    return slice(y0, y1), slice(x0, x1)


def _apply_crop(seq: Optional[np.ndarray], crop):
    if seq is None:
        return None
    ys, xs = crop
    return seq[:, ys, xs]


def _compact_hparams_text(metadata: Optional[dict]) -> str:
    if not metadata:
        return ""

    version = metadata.get("version", "")
    hparams = metadata.get("hparams", {}) or {}

    keys = [
        "dataset", "backbone", "use_diff",
        "frames_in", "frames_out",
        "timesteps", "sampling_timesteps",
        "loss_alpha", "seed",
    ]
    parts = []
    if version:
        parts.append(f"version={version}")
    for k in keys:
        if k in hparams:
            parts.append(f"{k}={hparams[k]}")
    return " | ".join(parts)


def vis_res(
    pred_seq,
    gt_seq,
    save_path,
    data_type: str = "vil",
    save_grays: bool = False,
    do_hmf: bool = False,
    save_colored: bool = False,
    save_gif: bool = False,
    pixel_scale: Optional[float] = None,
    thresholds: Optional[list] = None,
    gray2color=None,
    input_seq=None,
    residual_mode: str = "pred_minus_gt",
    metadata: Optional[dict] = None,
    auto_crop: bool = False,
):
    """Save one comparison image for one sample.

    Default output when save_path is a file path:
        sample-0000.png

    If save_path is a directory, it writes:
        save_path/all.png

    Layout:
        row 1: History
        row 2: Prediction
        row 3: Ground Truth
        row 4: Residual

    The residual row uses a separate diverging colorbar centered at 0.
    """
    save_path = Path(save_path)

    if save_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".svg"}:
        out_file = save_path
        out_file.parent.mkdir(parents=True, exist_ok=True)
        side_dir = out_file.parent
    else:
        side_dir = save_path
        side_dir.mkdir(parents=True, exist_ok=True)
        out_file = side_dir / "all.png"

    pred_seq = _squeeze_to_thw(_to_numpy(pred_seq), "pred_seq")
    gt_seq = _squeeze_to_thw(_to_numpy(gt_seq), "gt_seq")
    input_seq = None if input_seq is None else _squeeze_to_thw(_to_numpy(input_seq), "input_seq")

    if save_grays:
        # Optional debug output. Disabled in normal test visualization.
        gray_dir = side_dir / f"{out_file.stem}_gray_frames"
        (gray_dir / "pred").mkdir(parents=True, exist_ok=True)
        (gray_dir / "targets").mkdir(parents=True, exist_ok=True)
        if input_seq is not None:
            (gray_dir / "history").mkdir(parents=True, exist_ok=True)

        for i, (pred, gt) in enumerate(zip(pred_seq, gt_seq)):
            plt.imsave(gray_dir / "pred" / f"{i}.png", pred, cmap="gray", vmax=1.0, vmin=0.0)
            plt.imsave(gray_dir / "targets" / f"{i}.png", gt, cmap="gray", vmax=1.0, vmin=0.0)

        if input_seq is not None:
            for i, hist in enumerate(input_seq):
                plt.imsave(gray_dir / "history" / f"{i}.png", hist, cmap="gray", vmax=1.0, vmin=0.0)

    scale = float(pixel_scale) if pixel_scale is not None else 1.0

    hist_vis = None if input_seq is None else np.clip(input_seq, 0.0, 1.0) * scale
    pred_vis = np.clip(pred_seq, 0.0, 1.0) * scale
    gt_vis = np.clip(gt_seq, 0.0, 1.0) * scale

    # Keep padded black borders by default. Set auto_crop=True only if you
    # want to remove padding in visualization.
    if auto_crop:
        crop = _auto_crop_slices([hist_vis, gt_vis], eps=1e-8, margin=1)
        hist_vis = _apply_crop(hist_vis, crop)
        pred_vis = _apply_crop(pred_vis, crop)
        gt_vis = _apply_crop(gt_vis, crop)

    if residual_mode == "gt_minus_pred":
        residual = gt_vis - pred_vis
        residual_label = "Residual\n(GT - Pred)"
    else:
        residual = pred_vis - gt_vis
        residual_label = "Residual\n(Pred - GT)"

    # Optional legacy colored outputs. Disabled in normal test visualization.
    if data_type == "vil" and gray2color is not None and (save_colored or save_gif):
        pred_uint8 = np.clip(pred_vis, 0, 255).astype(np.uint8)
        gt_uint8 = np.clip(gt_vis, 0, 255).astype(np.uint8)
        hist_uint8 = None if hist_vis is None else np.clip(hist_vis, 0, 255).astype(np.uint8)

        colored_pred = np.array(
            [gray2color(pred_uint8[i], data_type=data_type) for i in range(len(pred_uint8))],
            dtype=np.float64,
        )
        colored_gt = np.array(
            [gray2color(gt_uint8[i], data_type=data_type) for i in range(len(gt_uint8))],
            dtype=np.float64,
        )
        colored_hist = None
        if hist_uint8 is not None:
            colored_hist = np.array(
                [gray2color(hist_uint8[i], data_type=data_type) for i in range(len(hist_uint8))],
                dtype=np.float64,
            )

        if save_colored:
            color_dir = side_dir / f"{out_file.stem}_colored_frames"
            (color_dir / "pred").mkdir(parents=True, exist_ok=True)
            (color_dir / "targets").mkdir(parents=True, exist_ok=True)
            if colored_hist is not None:
                (color_dir / "history").mkdir(parents=True, exist_ok=True)

            for i, (pred_c, gt_c) in enumerate(zip(colored_pred, colored_gt)):
                plt.imsave(color_dir / "pred" / f"{i}.png", pred_c)
                plt.imsave(color_dir / "targets" / f"{i}.png", gt_c)

            if colored_hist is not None:
                for i, hist_c in enumerate(colored_hist):
                    plt.imsave(color_dir / "history" / f"{i}.png", hist_c)

        if save_gif:
            try:
                from moviepy.editor import ImageSequenceClip

                clip = ImageSequenceClip(list((colored_pred * 255).astype(np.uint8)), fps=4)
                clip.write_gif(str(side_dir / f"{out_file.stem}_pred.gif"), fps=4, verbose=False)

                clip = ImageSequenceClip(list((colored_gt * 255).astype(np.uint8)), fps=4)
                clip.write_gif(str(side_dir / f"{out_file.stem}_targets.gif"), fps=4, verbose=False)

                if colored_hist is not None:
                    clip = ImageSequenceClip(list((colored_hist * 255).astype(np.uint8)), fps=4)
                    clip.write_gif(str(side_dir / f"{out_file.stem}_history.gif"), fps=4, verbose=False)
            except Exception as exc:
                print(f"[WARN] save_gif=True but gif generation failed: {exc}")

    n_hist = 0 if hist_vis is None else int(hist_vis.shape[0])
    n_pred = int(pred_vis.shape[0])
    n_gt = int(gt_vis.shape[0])
    n_res = int(residual.shape[0])
    n_cols = max(n_hist, n_pred, n_gt, n_res)

    history_titles = [f"t-{n_hist - i - 1}" for i in range(n_hist)]
    if n_hist > 0:
        history_titles[-1] = "t0"
    future_titles = [f"t+{i + 1}" for i in range(max(n_pred, n_gt, n_res))]

    fig_w = max(14.0, 1.58 * n_cols + 3.0)
    fig_h = 9.1
    fig, axes = plt.subplots(
        4,
        n_cols,
        figsize=(fig_w, fig_h),
        squeeze=False,
        constrained_layout=False,
    )

    for row in axes:
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            for spine in ax.spines.values():
                spine.set_visible(False)

    # A continuous "turbo" map makes low and heavy precipitation visually
    # ambiguous. Use the established VIL threshold palette instead.
    intensity_cmap = colors.ListedColormap(VIL_COLORS, name="sevir_vil")
    intensity_norm = colors.BoundaryNorm(
        VIL_BOUNDARIES,
        intensity_cmap.N,
        clip=True,
    )

    residual_abs = float(np.nanmax(np.abs(residual))) if residual.size > 0 else 1.0
    residual_abs = max(residual_abs, 1e-6)
    residual_cmap = "RdBu_r"
    residual_norm = colors.TwoSlopeNorm(
        vmin=-residual_abs,
        vcenter=0.0,
        vmax=residual_abs,
    )

    def draw_intensity_row(row_idx: int, seq, label: str, titles: list[str]):
        row_axes = axes[row_idx]
        mappable = None

        if seq is None:
            for ax in row_axes:
                ax.axis("off")
            return None

        for j in range(n_cols):
            ax = row_axes[j]
            if j < seq.shape[0]:
                mappable = ax.imshow(
                    seq[j],
                    cmap=intensity_cmap,
                    norm=intensity_norm,
                    interpolation="nearest",
                )
                if j < len(titles):
                    ax.set_title(titles[j], fontsize=10, pad=2)
            else:
                ax.axis("off")

        row_axes[0].set_ylabel(
            label,
            fontsize=12,
            rotation=90,
            labelpad=14,
            va="center",
        )
        return mappable

    m_int = draw_intensity_row(0, hist_vis, "History", history_titles)
    m_pred = draw_intensity_row(1, pred_vis, "Prediction", future_titles)
    m_gt = draw_intensity_row(2, gt_vis, "Ground Truth", future_titles)

    if m_int is None:
        m_int = m_pred if m_pred is not None else m_gt

    m_res = None
    for j in range(n_cols):
        ax = axes[3][j]
        if j < residual.shape[0]:
            m_res = ax.imshow(
                residual[j],
                cmap=residual_cmap,
                norm=residual_norm,
                interpolation="nearest",
            )
            if j < len(future_titles):
                ax.set_title(future_titles[j], fontsize=10, pad=2)
        else:
            ax.axis("off")

    axes[3][0].set_ylabel(
        residual_label,
        fontsize=12,
        rotation=90,
        labelpad=14,
        va="center",
    )

    fig.suptitle(
        "Sequence Comparison: History / Prediction / Ground Truth / Residual",
        fontsize=15,
        y=0.986,
    )

    meta_text = _compact_hparams_text(metadata)
    if meta_text:
        fig.text(
            0.055,
            0.015,
            meta_text,
            fontsize=8.5,
            ha="left",
            va="bottom",
        )

    plt.subplots_adjust(
        left=0.055,
        right=0.89,
        top=0.932,
        bottom=0.055 if not meta_text else 0.075,
        wspace=0.015,
        hspace=0.18,
    )

    if m_int is not None:
        cax1 = fig.add_axes([0.905, 0.34, 0.018, 0.54])
        cbar1 = fig.colorbar(m_int, cax=cax1, ticks=VIL_TICKS)
        cbar1.set_label("VIL", fontsize=11)
        cbar1.ax.tick_params(labelsize=8)

    if m_res is not None:
        cax2 = fig.add_axes([0.945, 0.11, 0.018, 0.18])
        cbar2 = fig.colorbar(m_res, cax=cax2)
        cbar2.set_label("Residual", fontsize=11)
        cbar2.ax.axhline(0.5, color="black", linewidth=0.8, alpha=0.7)

    fig.savefig(
        out_file,
        dpi=180,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)

    if do_hmf and thresholds is not None and len(thresholds) >= 3:
        threshold = thresholds[2]
        mask = np.zeros_like(gt_vis)
        mask[np.logical_and(gt_vis >= threshold, pred_vis >= threshold)] = 4
        mask[np.logical_and(gt_vis >= threshold, pred_vis < threshold)] = 3
        mask[np.logical_and(gt_vis < threshold, pred_vis >= threshold)] = 2
        mask[np.logical_and(gt_vis < threshold, pred_vis < threshold)] = 1
        grid_hmf = np.concatenate([i for i in mask], axis=-1)
        plt.imsave(
            side_dir / f"{out_file.stem}_hmf.png",
            grid_hmf,
            cmap=colors.ListedColormap(HMF_COLORS),
        )


def make_visual_save_fn(pixel_scale, thresholds, gray2color):
    return partial(
        vis_res,
        pixel_scale=pixel_scale,
        thresholds=thresholds,
        gray2color=gray2color,
    )
