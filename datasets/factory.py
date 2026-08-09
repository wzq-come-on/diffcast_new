from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import h5py
import torch
from torch.utils.data import DataLoader, Subset

from utils.visualization import make_visual_save_fn


@dataclass
class DatasetBundle:
    train_loader: object
    valid_loader: object
    test_loader: object
    visual_save_fn: Callable
    pixel_scale: float
    thresholds: list
    train_data: object | None = None
    valid_data: object | None = None
    test_data: object | None = None


def _standard_loaders(
    train_data,
    valid_data,
    test_data,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=persistent_workers,
        prefetch_factor=2 if persistent_workers else None,
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=persistent_workers,
        prefetch_factor=2 if persistent_workers else None,
    )
    test_loader = None
    if test_data is not None:
        test_loader = DataLoader(
            test_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent_workers,
            prefetch_factor=2 if persistent_workers else None,
        )
    return train_loader, valid_loader, test_loader


def _fraction_subset(data, fraction: float):
    if data is None:
        return None
    if fraction >= 1.0:
        return data

    length = len(data)
    keep = max(1, int(round(length * fraction)))
    if keep >= length:
        return data

    if keep == 1:
        indices = [0]
    else:
        indices = torch.linspace(0, length - 1, steps=keep).round().long().unique().tolist()
        for candidate in range(length):
            if len(indices) >= keep:
                break
            if candidate not in indices:
                indices.append(candidate)
        indices = sorted(indices[:keep])
    return Subset(data, indices)


def build_dataloaders(
    dataset: str,
    data_path: str,
    img_size: int | tuple[int, int] | None,
    seq_len: int,
    batch_size: int,
    num_workers: int,
    grad_acc_step: int = 1,
    window_stride: int = 5,
    downsample_factor: int = 5,
    data_fraction: float = 1.0,
) -> DatasetBundle:
    """Build train / valid / test dataloaders.

    Returned batches are always [B, T, C, H, W].
    """
    name = dataset.lower()
    if not (0.0 < data_fraction <= 1.0):
        raise ValueError(f"data_fraction must be in (0, 1], got {data_fraction}")
    if img_size is None and name != "lianjiang":
        img_size = 128

    if name == "cikm":
        from .cikm import CIKMDataset, PIXEL_SCALE, THRESHOLDS, gray2color

        train_data = CIKMDataset(data_path, split="train", img_size=img_size)
        valid_data = CIKMDataset(data_path, split="valid", img_size=img_size)
        test_data = CIKMDataset(data_path, split="test", img_size=img_size)
        train_loader, valid_loader, test_loader = _standard_loaders(
            train_data, valid_data, test_data, batch_size, num_workers
        )

    elif name == "shanghai":
        from .shanghai import ShanghaiDataset, PIXEL_SCALE, THRESHOLDS, gray2color

        train_data = ShanghaiDataset(data_path, split="train", img_size=img_size)
        valid_data = ShanghaiDataset(data_path, split="valid", img_size=img_size)
        test_data = ShanghaiDataset(data_path, split="test", img_size=img_size)
        train_loader, valid_loader, test_loader = _standard_loaders(
            train_data, valid_data, test_data, batch_size, num_workers
        )

    elif name in {"meteo", "meteonet"}:
        from .meteonet import MeteoNetDataset, PIXEL_SCALE, THRESHOLDS, gray2color

        train_data = MeteoNetDataset(data_path, split="train", img_size=img_size)
        valid_data = MeteoNetDataset(data_path, split="valid", img_size=img_size)
        test_data = MeteoNetDataset(data_path, split="test", img_size=img_size)
        train_loader, valid_loader, test_loader = _standard_loaders(
            train_data, valid_data, test_data, batch_size, num_workers
        )

    elif name == "sevir":
        from .sevir import SEVIRH5Dataset, PIXEL_SCALE, THRESHOLDS, gray2color

        train_data = SEVIRH5Dataset(data_path, split="train", img_size=img_size, seq_len=seq_len)
        valid_data = SEVIRH5Dataset(data_path, split="valid", img_size=img_size, seq_len=seq_len)
        test_data = SEVIRH5Dataset(data_path, split="test", img_size=img_size, seq_len=seq_len)
        train_loader, valid_loader, test_loader = _standard_loaders(
            train_data, valid_data, test_data, batch_size, num_workers
        )

    elif name == "lianjiang":
        from .lianjiang import LianjiangH5Dataset, PIXEL_SCALE, THRESHOLDS, gray2color

        train_data = LianjiangH5Dataset(
            data_path,
            split="train",
            img_size=img_size,
            seq_len=seq_len,
            window_stride=window_stride,
            downsample_factor=downsample_factor,
        )
        valid_data = LianjiangH5Dataset(
            data_path,
            split="valid",
            img_size=img_size,
            seq_len=seq_len,
            window_stride=window_stride,
            downsample_factor=downsample_factor,
        )
        with h5py.File(train_data.data_path, "r") as hf:
            has_test_split = "test" in hf
        test_data = None
        if has_test_split:
            test_data = LianjiangH5Dataset(
                data_path,
                split="test",
                img_size=img_size,
                seq_len=seq_len,
                window_stride=window_stride,
                downsample_factor=downsample_factor,
            )
        train_loader, valid_loader, test_loader = _standard_loaders(
            train_data, valid_data, test_data, batch_size, num_workers
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    train_data = _fraction_subset(train_data, data_fraction)
    valid_data = _fraction_subset(valid_data, data_fraction)
    test_data = _fraction_subset(test_data, data_fraction)
    train_loader, valid_loader, test_loader = _standard_loaders(
        train_data, valid_data, test_data, batch_size, num_workers
    )

    visual_save_fn = make_visual_save_fn(
        pixel_scale=PIXEL_SCALE,
        thresholds=THRESHOLDS,
        gray2color=gray2color,
    )

    return DatasetBundle(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        visual_save_fn=visual_save_fn,
        pixel_scale=PIXEL_SCALE,
        thresholds=list(THRESHOLDS),
        train_data=train_data,
        valid_data=valid_data,
        test_data=test_data,
    )
