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
THRESHOLDS = [20, 30, 35, 40]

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

BOUNDS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, PIXEL_SCALE]


class ShanghaiDataset(Dataset):
    """Shanghai radar HDF5 dataset.

    Expected structures supported:
      1) Original project format:
         f['train'][str(index)] and f['train']['all_len'];
         f['test'][str(index)] and f['test']['all_len'].
         The original loader maps validation to test when no val split exists.
      2) Optional explicit validation format:
         f['val'] or f['valid'] with all_len / *_len.

    Returned tensor: [T, 1, img_size, img_size], float32 in [0, 1].
    """

    def __init__(self, data_path: str, split: Literal['train', 'valid', 'val', 'test'] = 'train', img_size: int = 128):
        super().__init__()
        self.data_path = Path(data_path).expanduser().resolve()
        self.requested_split = split
        self.img_size = img_size

        if not self.data_path.exists():
            raise FileNotFoundError(f'Shanghai h5 file not found: {self.data_path}')

        with h5py.File(self.data_path, 'r') as f:
            self.split = self._resolve_split(f, split)
            self.length = self._read_length(f, self.split)

    @staticmethod
    def _resolve_split(f: h5py.File, split: str) -> str:
        if split in f:
            return split
        if split == 'valid' and 'val' in f:
            return 'val'
        if split == 'val' and 'valid' in f:
            return 'valid'
        # Original Shanghai preprocessing only creates train/test.
        if split in {'valid', 'val'} and 'test' in f:
            return 'test'
        raise KeyError(f'Cannot resolve split {split!r}. Found root keys: {list(f.keys())}')

    @staticmethod
    def _read_length(f: h5py.File, split: str) -> int:
        group = f[split]
        if isinstance(group, h5py.Group) and 'all_len' in group:
            return int(group['all_len'][()])
        for key in (f'{split}_len', 'all_len'):
            if key in f:
                return int(f[key][()])
        # fallback: count numeric sample keys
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
        frames = frames.div(255.0)
        frames = resize_last2(frames, (self.img_size, self.img_size))
        return frames.unsqueeze(1)


def gray2color(image, *args, **kwargs):
    cmap = colors.ListedColormap(COLOR_MAP)
    norm = colors.BoundaryNorm(BOUNDS, cmap.N)
    return cmap(norm(image))
