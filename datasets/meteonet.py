from __future__ import annotations
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from matplotlib import colors
from torch.utils.data import Dataset
from .tensor_transforms import resize_last2

PIXEL_SCALE = 90.0
THRESHOLDS = [12, 18, 24, 32]
COLOR_MAP = [
    'lavender', 'indigo', 'mediumblue', 'dodgerblue', 'skyblue', 'cyan',
    'olivedrab', 'lime', 'greenyellow', 'orange', 'red', 'magenta', 'pink',
]
BOUNDS = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, PIXEL_SCALE]


class MeteoNetDataset(Dataset):
    """MeteoNet radar HDF5 dataset.

    Supports the original project format with root groups train/test/val and
    root length keys like train_len/test_len/val_len. The original code mapped
    val to test; this version first tries a real val/valid split and only falls
    back to test when no validation split exists.

    Returned tensor: [T, 1, img_size, img_size], float32 in roughly [0, 1].
    Values are divided by PIXEL_SCALE=90, matching the original loader.
    """

    def __init__(self, data_path: str, split: Literal['train', 'valid', 'val', 'test'] = 'train', img_size: int = 128):
        super().__init__()
        self.data_path = Path(data_path).expanduser().resolve()
        self.requested_split = split
        self.img_size = img_size

        if not self.data_path.exists():
            raise FileNotFoundError(f'MeteoNet h5 file not found: {self.data_path}')

        with h5py.File(self.data_path, 'r') as f:
            self.split = self._resolve_split(f, split)
            self.length = self._read_length(f, self.split)

    @staticmethod
    def _resolve_split(f: h5py.File, split: str) -> str:
        candidates = [split]
        if split == 'valid':
            candidates += ['val']
        if split == 'val':
            candidates += ['valid']
        for cand in candidates:
            if cand in f:
                return cand
        if split in {'valid', 'val'} and 'test' in f:
            return 'test'
        raise KeyError(f'Cannot resolve split {split!r}. Found root keys: {list(f.keys())}')

    @staticmethod
    def _read_length(f: h5py.File, split: str) -> int:
        for key in (f'{split}_len',):
            if key in f:
                return int(f[key][()])
        group = f[split]
        if isinstance(group, h5py.Group) and 'all_len' in group:
            return int(group['all_len'][()])
        keys = [k for k in group.keys() if k != 'all_len']
        return len(keys)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> torch.Tensor:
        if index < 0 or index >= self.length:
            raise IndexError(index)
        with h5py.File(self.data_path, 'r') as f:
            group = f[self.split]
            key = str(index)
            if key not in group:
                key = f'sample_{index + 1}'
            if key not in group:
                raise KeyError(f'Sample key not found for index {index} under split {self.split!r}')
            arr = group[key][()]

        frames = torch.from_numpy(arr).float().squeeze()     # [T, H, W]
        frames = frames.div(PIXEL_SCALE)
        frames = resize_last2(frames, (self.img_size, self.img_size))
        return frames.unsqueeze(1)


def gray2color(image, *args, **kwargs):
    cmap = colors.ListedColormap(COLOR_MAP)
    norm = colors.BoundaryNorm(BOUNDS, cmap.N)
    return cmap(norm(image))
