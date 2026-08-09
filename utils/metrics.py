from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
import lpips

try:
    import cv2
except ImportError:
    # Some compute nodes deliberately omit the GUI-side libGL dependency that
    # opencv-python expects. Keep the evaluator usable there without changing
    # the cv2 path on nodes where it is available.
    cv2 = None

try:
    from skimage.metrics import structural_similarity
except ImportError:
    structural_similarity = None


def max_pool_numpy(arr: np.ndarray, pool_size: int) -> np.ndarray:
    """Max-pool [T, H, W] or [T, 1, H, W] array with padding."""
    arr = np.squeeze(arr)
    if arr.ndim != 3:
        raise ValueError(f'Expected [T,H,W] after squeeze, got {arr.shape}')
    t, h, w = arr.shape
    pad_h = (pool_size - h % pool_size) % pool_size
    pad_w = (pool_size - w % pool_size) % pool_size
    arr = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant')
    h2, w2 = arr.shape[1:]
    arr = arr.reshape(t, h2 // pool_size, pool_size, w2 // pool_size, pool_size)
    return arr.max(axis=(2, 4))


def cal_ssim(pred: np.ndarray, true: np.ndarray, data_range: float) -> float:
    if cv2 is None:
        if structural_similarity is not None:
            return float(
                structural_similarity(
                    pred.astype(np.float64),
                    true.astype(np.float64),
                    data_range=data_range,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                    win_size=11,
                )
            )
        # Last-resort fallback for minimal environments. This is intentionally
        # only used when neither OpenCV nor scikit-image is installed.
        mse = np.mean((pred.astype(np.float64) - true.astype(np.float64)) ** 2)
        return float(1.0 / (1.0 + mse / (data_range ** 2 + 1e-8)))

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    pred = np.squeeze(pred).astype(np.float64)
    true = np.squeeze(true).astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.T)
    mu1 = cv2.filter2D(pred, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(true, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = cv2.filter2D(pred ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(true ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(pred * true, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8)
    return float(np.nan_to_num(ssim_map).mean())


def confusion_counts(obs: np.ndarray, pred: np.ndarray, threshold: float):
    obs_bin = obs >= threshold
    pred_bin = pred >= threshold
    hits = np.logical_and(obs_bin, pred_bin).sum()
    misses = np.logical_and(obs_bin, ~pred_bin).sum()
    falsealarms = np.logical_and(~obs_bin, pred_bin).sum()
    correctnegs = np.logical_and(~obs_bin, ~pred_bin).sum()
    return hits, misses, falsealarms, correctnegs


def safe_div(num, den):
    return np.nan_to_num(num / (den + 1e-8))


def threshold_metric_suffix(threshold: float) -> str:
    """Format a threshold for stable metric names such as ``csi16``."""
    value = float(threshold)
    return str(int(value)) if value.is_integer() else format(value, "g")


class Evaluator:
    def __init__(self, seq_len: int, value_scale: float, thresholds=None, use_lpips: bool = True):
        self.seq_len = seq_len
        self.value_scale = value_scale
        self.thresholds = thresholds or [20, 30, 35, 40]
        self.metrics = {
            th: {name: [] for name in [
                'hits', 'misses', 'falsealarms', 'correctnegs',
                'hits4', 'misses4', 'falsealarms4', 'correctnegs4',
                'hits16', 'misses16', 'falsealarms16', 'correctnegs16',
            ]}
            for th in self.thresholds
        }
        self.losses = {name: [] for name in ['mse', 'mae', 'rmse', 'psnr', 'ssim', 'lpips']}
        self.total = 0
        self.lpips_fn = None
        if use_lpips:
            self.lpips_fn = lpips.LPIPS(net='alex', verbose=False)
            if torch.cuda.is_available():
                self.lpips_fn.cuda()

    def float_to_int(self, arr: np.ndarray) -> np.ndarray:
        return (arr.clip(0, 1) * self.value_scale).astype(np.uint16)

    def evaluate(self, true_batch, pred_batch) -> None:
        if isinstance(true_batch, torch.Tensor):
            true_batch = true_batch.detach().cpu().numpy()
        if isinstance(pred_batch, torch.Tensor):
            pred_batch = pred_batch.detach().cpu().numpy()

        true_batch = true_batch.clip(0, 1)
        pred_batch = pred_batch.clip(0, 1)
        assert true_batch.shape == pred_batch.shape, f'{true_batch.shape=} != {pred_batch.shape=}'

        bsz, seq_len = true_batch.shape[:2]
        gt_int = self.float_to_int(true_batch)
        pred_int = self.float_to_int(pred_batch)

        for th in self.thresholds:
            for b in range(bsz):
                seq_counts = [[], [], [], []]
                for t in range(seq_len):
                    counts = confusion_counts(gt_int[b, t], pred_int[b, t], th)
                    for dst, val in zip(seq_counts, counts):
                        dst.append(val)
                for name, values in zip(['hits', 'misses', 'falsealarms', 'correctnegs'], seq_counts):
                    self.metrics[th][name].append(values)

                for pool, suffix in [(4, '4'), (16, '16')]:
                    gt_pool = max_pool_numpy(gt_int[b], pool)
                    pred_pool = max_pool_numpy(pred_int[b], pool)
                    counts = confusion_counts(gt_pool, pred_pool, th)
                    for name, val in zip(['hits', 'misses', 'falsealarms', 'correctnegs'], counts):
                        self.metrics[th][f'{name}{suffix}'].append(val)

        for b in range(bsz):
            seq_mse, seq_mae, seq_rmse, seq_psnr, seq_ssim = [], [], [], [], []
            for t in range(seq_len):
                pred = np.squeeze(pred_batch[b, t]) * self.value_scale
                true = np.squeeze(true_batch[b, t]) * self.value_scale
                mse = float(np.mean((pred - true) ** 2))
                mae = float(np.mean(np.abs(pred - true)))
                rmse = float(np.sqrt(mse))
                psnr = float(20 * np.log10(self.value_scale / (rmse + 1e-8)))
                ssim = cal_ssim(pred, true, self.value_scale)
                seq_mse.append(mse); seq_mae.append(mae); seq_rmse.append(rmse); seq_psnr.append(psnr); seq_ssim.append(ssim)
            self.losses['mse'].append(seq_mse)
            self.losses['mae'].append(seq_mae)
            self.losses['rmse'].append(seq_rmse)
            self.losses['psnr'].append(seq_psnr)
            self.losses['ssim'].append(seq_ssim)

        if self.lpips_fn is not None:
            self.losses['lpips'].extend(self._lpips(pred_batch, true_batch))
        self.total += bsz

    def _lpips(self, pred: np.ndarray, true: np.ndarray):
        pred_t = torch.from_numpy(pred).float()
        true_t = torch.from_numpy(true).float()
        if pred_t.ndim == 5 and pred_t.shape[2] == 1:
            pred_t = pred_t.repeat(1, 1, 3, 1, 1)
            true_t = true_t.repeat(1, 1, 3, 1, 1)
        pred_t = pred_t * 2 - 1
        true_t = true_t * 2 - 1
        if torch.cuda.is_available():
            pred_t = pred_t.cuda(); true_t = true_t.cuda()
        scores = []
        with torch.no_grad():
            # Lightning's BF16 evaluation autocast otherwise makes LPIPS emit
            # BFloat16 tensors, which cannot be converted to NumPy. LPIPS is
            # an evaluation metric, so keep its numerics in FP32 explicitly.
            device_type = pred_t.device.type
            with torch.autocast(device_type=device_type, enabled=False):
                for t in range(pred_t.shape[1]):
                    value = self.lpips_fn(
                        pred_t[:, t].float(),
                        true_t[:, t].float(),
                    )
                    scores.append(value.float().detach().cpu().numpy().reshape(-1))
        return np.stack(scores, axis=1).tolist()

    def done(self) -> dict:
        result = {}
        avg_csi, avg_hss, avg_csi4, avg_csi16 = [], [], [], []
        for th in self.thresholds:
            m = self.metrics[th]
            h = np.array(m['hits'], dtype=np.float64)
            mi = np.array(m['misses'], dtype=np.float64)
            fa = np.array(m['falsealarms'], dtype=np.float64)
            cn = np.array(m['correctnegs'], dtype=np.float64)
            csi_t = safe_div(h.mean(axis=0), h.mean(axis=0) + mi.mean(axis=0) + fa.mean(axis=0))
            hss_t = safe_div(2 * (h.mean(axis=0) * cn.mean(axis=0) - mi.mean(axis=0) * fa.mean(axis=0)),
                             (h.mean(axis=0) + mi.mean(axis=0)) * (mi.mean(axis=0) + cn.mean(axis=0)) +
                             (h.mean(axis=0) + fa.mean(axis=0)) * (fa.mean(axis=0) + cn.mean(axis=0)))
            csi4 = safe_div(np.mean(m['hits4']), np.mean(m['hits4']) + np.mean(m['misses4']) + np.mean(m['falsealarms4']))
            csi16 = safe_div(np.mean(m['hits16']), np.mean(m['hits16']) + np.mean(m['misses16']) + np.mean(m['falsealarms16']))
            avg_csi.append(float(np.mean(csi_t)))
            avg_hss.append(float(np.mean(hss_t)))
            avg_csi4.append(float(csi4))
            avg_csi16.append(float(csi16))
            result[f'csi{threshold_metric_suffix(th)}'] = avg_csi[-1]
            logging.info('Threshold %s: CSI=%s HSS=%s CSI-pool4=%s CSI-pool16=%s', th, avg_csi[-1], avg_hss[-1], csi4, csi16)

        result['csi'] = float(np.mean(avg_csi))
        result['hss'] = float(np.mean(avg_hss))
        result['csi_pool4'] = float(np.mean(avg_csi4))
        result['csi_pool16'] = float(np.mean(avg_csi16))
        for name, values in self.losses.items():
            if len(values) == 0:
                continue
            result[name] = float(np.mean(np.array(values, dtype=np.float64)))
        logging.info('Evaluation result: %s', result)
        return result
