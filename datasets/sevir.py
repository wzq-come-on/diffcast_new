from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import h5py
import numpy as np
import torch
from matplotlib import colors
from torch.utils.data import Dataset

from .tensor_transforms import resize_last2

SplitName = Literal["train", "valid", "test"]


class SEVIRH5Dataset(Dataset):
    """SEVIR VIL 25-frame H5 dataset.

    Expected H5 structure produced by make_sevir_vil25_h5.py:

        train: [N_train, 25, H, W], uint8
        valid: [N_valid, 25, H, W], uint8
        test:  [N_test,  25, H, W], uint8

    The data stored in H5 is NOT normalized. It is raw uint8 VIL.

    Returned tensor:
        [T, 1, img_size, img_size], float32, value range [0, 1]

    Usage:
        DiffCast paper setting:
            frames_in=5, frames_out=20, seq_len=25
            x = seq[:5], y = seq[5:25]

        Original SEVIR nowcasting setting:
            frames_in=13, frames_out=12, seq_len=25
            x = seq[:13], y = seq[13:25]
            Note: current DiffCast residual segmentation requires
                  frames_out % frames_in == 0, so 13->12 is not suitable
                  for DiffCast diffusion without changing that logic.
    """

    def __init__(
        self,
        data_path: str,
        split: SplitName = "train",
        img_size: int = 128,
        seq_len: int = 25,
    ) -> None:
        super().__init__()
        self.data_path = Path(data_path).expanduser().resolve()
        self.split = split
        self.img_size = int(img_size)
        self.seq_len = int(seq_len)

        if not self.data_path.exists():
            raise FileNotFoundError(f"SEVIR h5 file not found: {self.data_path}")

        with h5py.File(self.data_path, "r") as f:
            self._validate_h5(f)
            self.length = int(f[self.split].shape[0])
            self.raw_seq_len = int(f[self.split].shape[1])
            self.raw_h = int(f[self.split].shape[2])
            self.raw_w = int(f[self.split].shape[3])

        if self.seq_len > self.raw_seq_len:
            raise ValueError(
                f"Requested seq_len={self.seq_len}, but H5 split {self.split!r} "
                f"only has {self.raw_seq_len} frames per sample."
            )

        self._h5: Optional[h5py.File] = None

    def _validate_h5(self, f: h5py.File) -> None:
        if self.split not in f:
            raise KeyError(
                f"Split {self.split!r} not found in {self.data_path}. "
                f"Available keys: {list(f.keys())}"
            )
        if f[self.split].ndim != 4:
            raise ValueError(
                f"Expected f[{self.split!r}] shape [N,T,H,W], "
                f"got {f[self.split].shape}"
            )

    @property
    def h5(self) -> h5py.File:
        # Lazy open: each DataLoader worker owns its own HDF5 handle.
        if self._h5 is None:
            self._h5 = h5py.File(self.data_path, "r")
        return self._h5

    def close(self) -> None:
        if self._h5 is not None:
            try:
                self._h5.close()
            except Exception:
                pass
            self._h5 = None

    def __getstate__(self):
        # Avoid sharing an HDF5 file handle across DataLoader worker processes.
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self):
        self.close()

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> torch.Tensor:
        if index < 0 or index >= self.length:
            raise IndexError(index)

        arr = self.h5[self.split][index]  # [25,H,W], uint8
        if self.seq_len != arr.shape[0]:
            arr = arr[: self.seq_len]

        frames = torch.from_numpy(np.asarray(arr)).float()  # [T,H,W], [0,255]

        # Resize/downscale on read. If H5 is already img_size, this is a no-op.
        if self.img_size > 0:
            frames = resize_last2(frames, (self.img_size, self.img_size), mode="bilinear")

        frames = frames.div(255.0).clamp_(0.0, 1.0).unsqueeze(1)  # [T,1,H,W]
        return frames


# Keep the name SEVIRTorchDataset for compatibility with older imports.
SEVIRTorchDataset = SEVIRH5Dataset


PIXEL_SCALE = 255.0
THRESHOLDS = [16, 74, 133, 160, 181, 219]

COLOR_MAP = np.array([
    [0, 0, 0],
    [0.30196078431372547, 0.30196078431372547, 0.30196078431372547],
    [0.1568627450980392, 0.7450980392156863, 0.1568627450980392],
    [0.09803921568627451, 0.5882352941176471, 0.09803921568627451],
    [0.0392156862745098, 0.4117647058823529, 0.0392156862745098],
    [0.0392156862745098, 0.29411764705882354, 0.0392156862745098],
    [0.9607843137254902, 0.9607843137254902, 0.0],
    [0.9294117647058824, 0.6745098039215687, 0.0],
    [0.9411764705882353, 0.43137254901960786, 0.0],
    [0.6274509803921569, 0.0, 0.0],
    [0.9058823529411765, 0.0, 1.0],
])

BOUNDS = [0.0, 16.0, 31.0, 59.0, 74.0, 100.0, 133.0, 160.0, 181.0, 219.0, PIXEL_SCALE]


def gray2color(image, *args, **kwargs):
    cmap = colors.ListedColormap(COLOR_MAP)
    norm = colors.BoundaryNorm(BOUNDS, cmap.N)
    return cmap(norm(image))
