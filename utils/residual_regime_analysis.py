"""Test-time diagnostics for deterministic-trend and residual-DiT forecasts."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


class ResidualRegimeAnalyzer:
    """Accumulate intensity- and high-frequency-conditioned test statistics.

    The analyzer deliberately keeps only scalar sums. A full SEVIR test export
    would otherwise require several gigabytes for deterministic, final, and
    ground-truth forecasts.
    """

    def __init__(self, *, value_scale: float, thresholds: Sequence[float]) -> None:
        if value_scale <= 0:
            raise ValueError("value_scale must be positive")
        normalized = tuple(sorted({float(value) for value in thresholds}))
        if not normalized or normalized[0] <= 0:
            raise ValueError("thresholds must be a non-empty sequence of positives")

        self.value_scale = float(value_scale)
        self.thresholds = normalized
        self._lower_bounds = (0.0, *normalized)
        self._upper_bounds = (*normalized, None)
        bin_count = len(self._lower_bounds)
        self._pixel_counts = [0] * bin_count
        self._trend_mae_sums = [0.0] * bin_count
        self._prediction_mae_sums = [0.0] * bin_count
        self._residual_abs_sums = [0.0] * bin_count
        self._trend_high_frequency_mae_sums = [0.0] * bin_count
        self._prediction_high_frequency_mae_sums = [0.0] * bin_count
        self._trend_csi_counts = {
            threshold: {"hits": 0, "misses": 0, "false_alarms": 0}
            for threshold in normalized
        }
        self._prediction_csi_counts = {
            threshold: {"hits": 0, "misses": 0, "false_alarms": 0}
            for threshold in normalized
        }
        self._sample_count = 0

    @staticmethod
    def _high_pass(video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5:
            raise ValueError("video must have [B,T,C,H,W]")
        batch, frames, channels, height, width = video.shape
        flattened = video.reshape(batch * frames, channels, height, width)
        return (flattened - F.avg_pool2d(flattened, 3, stride=1, padding=1)).reshape(
            batch, frames, channels, height, width
        )

    @staticmethod
    def _csi_counts(
        prediction: torch.Tensor, target: torch.Tensor, threshold: float
    ) -> dict[str, int]:
        predicted_event = prediction >= threshold
        target_event = target >= threshold
        return {
            "hits": int((predicted_event & target_event).sum().item()),
            "misses": int(((~predicted_event) & target_event).sum().item()),
            "false_alarms": int((predicted_event & (~target_event)).sum().item()),
        }

    @staticmethod
    def _mean(total: float, count: int) -> float | None:
        return None if count == 0 else total / count

    @staticmethod
    def _csi(counts: dict[str, int]) -> float | None:
        denominator = counts["hits"] + counts["misses"] + counts["false_alarms"]
        return None if denominator == 0 else counts["hits"] / denominator

    @staticmethod
    def _format_threshold(threshold: float) -> str:
        return str(int(threshold)) if threshold.is_integer() else format(threshold, "g")

    def update(
        self,
        *,
        target: torch.Tensor,
        prediction: torch.Tensor,
        trend: torch.Tensor,
    ) -> None:
        if target.shape != prediction.shape or target.shape != trend.shape:
            raise ValueError("target, prediction, and trend must have identical shapes")
        if target.ndim != 5:
            raise ValueError("target must have [B,T,C,H,W]")

        target_vil = target.detach().float().cpu().clamp(0.0, 1.0) * self.value_scale
        prediction_vil = (
            prediction.detach().float().cpu().clamp(0.0, 1.0) * self.value_scale
        )
        trend_vil = trend.detach().float().cpu().clamp(0.0, 1.0) * self.value_scale

        prediction_error = (prediction_vil - target_vil).abs()
        trend_error = (trend_vil - target_vil).abs()
        residual_magnitude = (prediction_vil - trend_vil).abs()
        target_high = self._high_pass(target_vil)
        prediction_high_error = (self._high_pass(prediction_vil) - target_high).abs()
        trend_high_error = (self._high_pass(trend_vil) - target_high).abs()

        for index, (lower, upper) in enumerate(
            zip(self._lower_bounds, self._upper_bounds)
        ):
            mask = target_vil >= lower
            if upper is not None:
                mask &= target_vil < upper
            count = int(mask.sum().item())
            self._pixel_counts[index] += count
            if count == 0:
                continue
            self._prediction_mae_sums[index] += float(prediction_error[mask].sum().item())
            self._trend_mae_sums[index] += float(trend_error[mask].sum().item())
            self._residual_abs_sums[index] += float(residual_magnitude[mask].sum().item())
            self._prediction_high_frequency_mae_sums[index] += float(
                prediction_high_error[mask].sum().item()
            )
            self._trend_high_frequency_mae_sums[index] += float(
                trend_high_error[mask].sum().item()
            )

        # Match the evaluator's integer VIL threshold semantics, while keeping
        # this lightweight diagnostic as a global pixel-level CSI statistic.
        target_int = target_vil.to(torch.int32)
        prediction_int = prediction_vil.to(torch.int32)
        trend_int = trend_vil.to(torch.int32)
        for threshold in self.thresholds:
            for aggregate, values in (
                (self._trend_csi_counts[threshold], self._csi_counts(trend_int, target_int, threshold)),
                (
                    self._prediction_csi_counts[threshold],
                    self._csi_counts(prediction_int, target_int, threshold),
                ),
            ):
                for name, value in values.items():
                    aggregate[name] += value

        self._sample_count += int(target.shape[0])

    def summary(self) -> dict[str, object]:
        bins: list[dict[str, object]] = []
        for index, (lower, upper) in enumerate(
            zip(self._lower_bounds, self._upper_bounds)
        ):
            count = self._pixel_counts[index]
            trend_mae = self._mean(self._trend_mae_sums[index], count)
            prediction_mae = self._mean(self._prediction_mae_sums[index], count)
            trend_high_frequency_mae = self._mean(
                self._trend_high_frequency_mae_sums[index], count
            )
            prediction_high_frequency_mae = self._mean(
                self._prediction_high_frequency_mae_sums[index], count
            )
            label = (
                f"[{self._format_threshold(lower)},{self._format_threshold(upper)})"
                if upper is not None
                else f">={self._format_threshold(lower)}"
            )
            bins.append(
                {
                    "range": label,
                    "lower_vil": lower,
                    "upper_vil": upper,
                    "pixel_count": count,
                    "trend_mae": trend_mae,
                    "final_prediction_mae": prediction_mae,
                    "mae_improvement": (
                        None
                        if trend_mae is None or prediction_mae is None
                        else trend_mae - prediction_mae
                    ),
                    "residual_abs_mean": self._mean(
                        self._residual_abs_sums[index], count
                    ),
                    "trend_high_frequency_mae": trend_high_frequency_mae,
                    "final_prediction_high_frequency_mae": prediction_high_frequency_mae,
                    "high_frequency_mae_improvement": (
                        None
                        if trend_high_frequency_mae is None
                        or prediction_high_frequency_mae is None
                        else trend_high_frequency_mae - prediction_high_frequency_mae
                    ),
                }
            )

        threshold_csi: list[dict[str, object]] = []
        for threshold in self.thresholds:
            trend_csi = self._csi(self._trend_csi_counts[threshold])
            prediction_csi = self._csi(self._prediction_csi_counts[threshold])
            threshold_csi.append(
                {
                    "threshold_vil": threshold,
                    "trend_pixel_csi": trend_csi,
                    "final_prediction_pixel_csi": prediction_csi,
                    "pixel_csi_improvement": (
                        None
                        if trend_csi is None or prediction_csi is None
                        else prediction_csi - trend_csi
                    ),
                }
            )

        return {
            "schema_version": "residual_regime_analysis_v1",
            "units": "VIL",
            "sample_count": self._sample_count,
            "comparison": (
                "deterministic trend and final residual-DiT prediction from the same checkpoint; "
                "positive improvement favors the final residual-DiT prediction"
            ),
            "csi_note": "global unpooled pixel CSI for diagnostic comparison, not the report metric",
            "intensity_bins": bins,
            "threshold_pixel_csi": threshold_csi,
        }
