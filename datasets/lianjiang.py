from __future__ import annotations

import glob
from pathlib import Path
from typing import Literal, Optional

import h5py
import numpy as np
import torch
from matplotlib import colors
from torch.utils.data import Dataset

from .tensor_transforms import resize_last2

SplitName = Literal["train", "valid", "test"]

PIXEL_SCALE = 70.0
THRESHOLDS = [20, 30, 35, 40, 45, 50]

COLOR_MAP = np.array([
    [0, 0, 0, 0],
    [0, 236, 236, 255],
    [1, 160, 246, 255],
    [1, 0, 246, 255],
    [0, 239, 0, 255],
    [0, 200, 0, 255],
    [0, 144, 0, 255],
    [255, 255, 0, 255],
    [231, 192, 0, 255],
    [255, 144, 2, 255],
    [255, 0, 0, 255],
    [166, 0, 0, 255],
    [101, 0, 0, 255],
    [255, 0, 255, 255],
    [153, 85, 201, 255],
    [255, 255, 255, 255],
]) / 255.0

BOUNDS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]


def resolve_h5_path(data_path: str | Path) -> Path:
    path = Path(data_path).expanduser()
    if path.exists():
        return path.resolve()
    text = str(path)
    if any(ch in text for ch in "*?[]"):
        matches = sorted(Path(m).resolve() for m in glob.glob(text))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise FileNotFoundError(
                f"Lianjiang data pattern matched multiple files: {text} -> {matches}"
            )
    return path.resolve()


def _pair_or_none(size: int | tuple[int, int] | None) -> Optional[tuple[int, int]]:
    if size is None:
        return None
    if isinstance(size, int):
        if size <= 0:
            return None
        return size, size
    target_h, target_w = int(size[0]), int(size[1])
    if target_h <= 0 or target_w <= 0:
        return None
    return target_h, target_w


def _window_starts(raw_seq_len: int, seq_len: int, stride: int) -> list[int]:
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if stride <= 0:
        raise ValueError(f"window_stride must be positive, got {stride}")
    if raw_seq_len < seq_len:
        raise ValueError(f"raw_seq_len={raw_seq_len} is shorter than seq_len={seq_len}")
    starts = list(range(0, raw_seq_len - seq_len + 1, stride))
    if not starts:
        raise ValueError(
            f"No windows for raw_seq_len={raw_seq_len}, seq_len={seq_len}, stride={stride}"
        )
    return starts


class LianjiangH5Dataset(Dataset):
    """Lianjiang radar HDF5 dataset described by inspection.json.

    Expected H5 structure:
        train: [N_train, 41, 901, 1101], float32 dBZ
        valid: [N_valid, 41, 901, 1101], float32 dBZ
        test:  [N_test,  41, 901, 1101], float32 dBZ

    The root attributes report layout=NTHW, normalized=false, and values
    clamped to [0, 70]. Each raw 41-frame sequence is exposed as multiple
    DiffCast-style 25-frame windows using stride=5:
        0:25, 5:30, 10:35, 15:40

    Returned tensor:
        [25, 1, H/5, W/5], float32, value range [0, 1] by default.
    """

    def __init__(
        self,
        data_path: str,
        split: SplitName = "train",
        img_size: int | tuple[int, int] | None = None,
        seq_len: int = 25,
        window_stride: int = 5,
        downsample_factor: int = 5,
    ) -> None:
        super().__init__()
        self.data_path = resolve_h5_path(data_path)
        self.split = split
        self.seq_len = int(seq_len)
        self.window_stride = int(window_stride)
        self.downsample_factor = int(downsample_factor)

        if self.downsample_factor <= 0:
            raise ValueError(f"downsample_factor must be positive, got {downsample_factor}")
        if not self.data_path.exists():
            raise FileNotFoundError(f"Lianjiang h5 file not found: {self.data_path}")

        with h5py.File(self.data_path, "r") as f:
            self._validate_h5(f)
            ds = f[self.split]
            self.raw_length = int(ds.shape[0])
            self.raw_seq_len = int(ds.shape[1])
            self.raw_h = int(ds.shape[2])
            self.raw_w = int(ds.shape[3])
            self.root_layout = str(f.attrs.get("layout", "NTHW"))
            self.is_preprocessed = bool(f.attrs.get("lianjiang_preprocessed", False))

        if self.is_preprocessed:
            if self.raw_seq_len != self.seq_len:
                raise ValueError(
                    f"Preprocessed Lianjiang H5 should have T={self.seq_len}, "
                    f"got {self.raw_seq_len} in split {self.split!r}"
                )
            self.window_starts = [0]
        else:
            self.window_starts = _window_starts(
                raw_seq_len=self.raw_seq_len,
                seq_len=self.seq_len,
                stride=self.window_stride,
            )
        self.windows_per_sequence = len(self.window_starts)
        self.length = self.raw_length * self.windows_per_sequence

        requested_size = _pair_or_none(img_size)
        if requested_size is None:
            if self.is_preprocessed:
                requested_size = (self.raw_h, self.raw_w)
            else:
                requested_size = (
                    max(1, self.raw_h // self.downsample_factor),
                    max(1, self.raw_w // self.downsample_factor),
                )
        self.target_size = requested_size

        self._h5: Optional[h5py.File] = None

    def _validate_h5(self, f: h5py.File) -> None:
        if self.split not in f:
            raise KeyError(
                f"Split {self.split!r} not found in {self.data_path}. "
                f"Available keys: {list(f.keys())}"
            )
        ds = f[self.split]
        if ds.ndim != 4:
            raise ValueError(f"Expected f[{self.split!r}] shape [N,T,H,W], got {ds.shape}")
        layout = str(f.attrs.get("layout", "NTHW"))
        if layout != "NTHW":
            raise ValueError(
                f"Lianjiang loader expects root attr layout='NTHW', got {layout!r}"
            )

    @property
    def h5(self) -> h5py.File:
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
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self):
        self.close()

    def __len__(self) -> int:
        return self.length

    def _map_index(self, index: int) -> tuple[int, int, int]:
        if index < 0 or index >= self.length:
            raise IndexError(index)
        raw_index = index // self.windows_per_sequence
        window_index = index % self.windows_per_sequence
        start = self.window_starts[window_index]
        return raw_index, window_index, start

    def __getitem__(self, index: int) -> torch.Tensor:
        raw_index, _, start = self._map_index(index)
        end = start + self.seq_len
        arr = self.h5[self.split][raw_index, start:end, :, :]  # [T,H,W], float32 dBZ

        frames = torch.from_numpy(np.asarray(arr, dtype=np.float32)).float()
        frames = resize_last2(frames, self.target_size, mode="bilinear")
        frames = frames.div(PIXEL_SCALE).clamp_(0.0, 1.0).unsqueeze(1)
        return frames

    def get_window_info(self, index: int) -> dict:
        raw_index, window_index, start = self._map_index(index)
        meta_index = raw_index
        if self.is_preprocessed and f"{self.split}_meta" in self.h5:
            meta = self.h5[f"{self.split}_meta"]
            meta_index = index
            if "raw_index" in meta:
                raw_index = int(meta["raw_index"][index])
            if "window_index" in meta:
                window_index = int(meta["window_index"][index])
            if "window_start" in meta:
                start = int(meta["window_start"][index])
            if "window_end" in meta:
                end = int(meta["window_end"][index])
            else:
                end = int(start + self.seq_len)
        else:
            end = int(start + self.seq_len)
        return {
            "split": self.split,
            "sample_index": int(index),
            "meta_index": int(meta_index),
            "raw_index": int(raw_index),
            "window_index": int(window_index),
            "window_start": int(start),
            "window_end": int(end),
        }


def gray2color(image, *args, **kwargs):
    cmap = colors.ListedColormap(COLOR_MAP)
    norm = colors.BoundaryNorm(BOUNDS, cmap.N)
    return cmap(norm(image))
