from __future__ import annotations

import numpy as np

from utils.metrics import Evaluator


def test_evaluator_reports_csi_for_each_threshold() -> None:
    evaluator = Evaluator(
        seq_len=2,
        value_scale=255.0,
        thresholds=[16, 74],
        use_lpips=False,
    )
    true = np.zeros((1, 2, 1, 16, 16), dtype=np.float32)
    pred = np.zeros_like(true)

    # Threshold 16: two hits, one miss, and one false alarm -> CSI = 0.5.
    # Threshold 74: one hit and no errors -> CSI = 1.0.
    true[0, :, 0, 0, 0] = 17.0 / 255.0
    pred[0, :, 0, 0, 0] = 17.0 / 255.0
    true[0, :, 0, 0, 1] = 75.0 / 255.0
    pred[0, :, 0, 0, 1] = 75.0 / 255.0
    true[0, :, 0, 0, 2] = 17.0 / 255.0
    pred[0, :, 0, 0, 3] = 17.0 / 255.0

    evaluator.evaluate(true, pred)
    result = evaluator.done()

    np.testing.assert_allclose(result['csi16'], 0.5)
    np.testing.assert_allclose(result['csi74'], 1.0)
    np.testing.assert_allclose(result['csi'], 0.75)
