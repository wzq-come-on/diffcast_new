from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pytorch_lightning as pl

from datasets.factory import build_dataloaders, DatasetBundle


class RadarDataModule(pl.LightningDataModule):
    """LightningDataModule for DiffCast radar datasets.

    It reuses datasets.factory.build_dataloaders(), so each returned batch keeps
    the same shape used by the original code: [B, T, C, H, W].
    """

    def __init__(
        self,
        dataset: str,
        data_path: str,
        img_size: int | tuple[int, int] | None,
        seq_len: int,
        batch_size: int,
        num_workers: int,
        window_stride: int = 5,
        downsample_factor: int = 5,
        data_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.data_path = data_path
        self.img_size = img_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.window_stride = window_stride
        self.downsample_factor = downsample_factor
        self.data_fraction = float(data_fraction)
        self.bundle: Optional[DatasetBundle] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if self.bundle is not None:
            return
        self.bundle = build_dataloaders(
            dataset=self.dataset,
            data_path=self.data_path,
            img_size=self.img_size,
            seq_len=self.seq_len,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            grad_acc_step=1,
            window_stride=self.window_stride,
            downsample_factor=self.downsample_factor,
            data_fraction=self.data_fraction,
        )

    @property
    def pixel_scale(self) -> float:
        assert self.bundle is not None, "Call setup() before reading pixel_scale."
        return self.bundle.pixel_scale

    @property
    def thresholds(self) -> list:
        assert self.bundle is not None, "Call setup() before reading thresholds."
        return self.bundle.thresholds

    @property
    def visual_save_fn(self):
        assert self.bundle is not None, "Call setup() before reading visual_save_fn."
        return self.bundle.visual_save_fn

    @property
    def train_dataset(self):
        assert self.bundle is not None
        return self.bundle.train_data

    @property
    def valid_dataset(self):
        assert self.bundle is not None
        return self.bundle.valid_data

    @property
    def test_dataset(self):
        assert self.bundle is not None
        return self.bundle.test_data

    def train_dataloader(self):
        assert self.bundle is not None
        return self.bundle.train_loader

    def val_dataloader(self):
        assert self.bundle is not None
        return self.bundle.valid_loader

    def test_dataloader(self):
        assert self.bundle is not None
        return self.bundle.test_loader
