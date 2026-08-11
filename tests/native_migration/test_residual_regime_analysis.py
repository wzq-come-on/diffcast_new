from __future__ import annotations

import math

import torch

from utils.residual_regime_analysis import ResidualRegimeAnalyzer


def test_residual_regime_analysis_reports_intensity_and_high_frequency_gains() -> None:
    analyzer = ResidualRegimeAnalyzer(value_scale=255.0, thresholds=[16, 74])
    target = torch.zeros(1, 1, 1, 4, 4)
    target[0, 0, 0, 1, 1] = 80.0 / 255.0
    trend = torch.zeros_like(target)
    prediction = target.clone()

    analyzer.update(target=target, prediction=prediction, trend=trend)
    result = analyzer.summary()

    bins = {entry["range"]: entry for entry in result["intensity_bins"]}
    strong = bins[">=74"]
    assert strong["pixel_count"] == 1
    assert math.isclose(float(strong["trend_mae"]), 80.0, abs_tol=1e-5)
    assert math.isclose(float(strong["final_prediction_mae"]), 0.0, abs_tol=1e-5)
    assert math.isclose(float(strong["mae_improvement"]), 80.0, abs_tol=1e-5)
    assert strong["high_frequency_mae_improvement"] is not None
    assert strong["high_frequency_mae_improvement"] > 0.0

    csi = {entry["threshold_vil"]: entry for entry in result["threshold_pixel_csi"]}
    assert math.isclose(float(csi[16.0]["trend_pixel_csi"]), 0.0, abs_tol=1e-8)
    assert math.isclose(
        float(csi[16.0]["final_prediction_pixel_csi"]), 1.0, abs_tol=1e-8
    )
