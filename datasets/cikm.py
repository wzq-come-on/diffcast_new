from __future__ import annotations
from pathlib import Path
from typing import Literal, Optional

import h5py
import numpy as np
import torch
from matplotlib import colors
from torch.utils.data import Dataset
from .tensor_transforms import center_crop_or_pad_last2

SplitName = Literal['train', 'valid', 'test']


class CIKMDataset(Dataset):
    """CIKM radar echo dataset backed by the author-provided HDF5 file.

    Expected HDF5 structure:
        root keys: train, valid, test, train_len, valid_len, test_len
        each sample: f[split]['sample_1'], f[split]['sample_2'], ...
        raw sample shape: [T, H, W], usually [15, 101, 101]
        raw value range: [0, 255]

    Returned tensor:
        [T, 1, img_size, img_size], float32, value range [0, 1]

    Note:
        torchvision.transforms.CenterCrop pads with 0 when target size is larger
        than the source size. Thus 101x101 -> 128x128 keeps the original radar
        area centered and pads black borders; it is not interpolation resize.
    """

    def __init__(self, data_path: str, split: SplitName = 'train', img_size: int = 128):
        super().__init__()
        self.data_path = Path(data_path).expanduser().resolve()
        self.split = split
        self.img_size = img_size

        if not self.data_path.exists():
            raise FileNotFoundError(f'CIKM h5 file not found: {self.data_path}')

        with h5py.File(self.data_path, 'r') as f:
            self._validate_h5(f)
            self.length = int(f[f'{split}_len'][()])

    def _validate_h5(self, f: h5py.File) -> None:
        required = [self.split, f'{self.split}_len']
        missing = [k for k in required if k not in f]
        if missing:
            raise KeyError(f'Missing keys in {self.data_path}: {missing}. Found: {list(f.keys())}')

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> torch.Tensor:
        if index < 0 or index >= self.length:
            raise IndexError(index)

        with h5py.File(self.data_path, 'r') as f:
            group = f[self.split]
            # Author CIKM file normally uses sample_1, sample_2, ...
            key = f'sample_{index + 1}'
            if key not in group:
                # A fallback for regenerated files that use numeric 0-based keys.
                alt_key = str(index)
                if alt_key in group:
                    key = alt_key
                else:
                    raise KeyError(f'Neither {key!r} nor {alt_key!r} found under split {self.split!r}')
            arr = group[key][()]

        frames = torch.from_numpy(arr).float()          # [T, H, W]
        frames = center_crop_or_pad_last2(frames, (self.img_size, self.img_size))  # [T, img_size, img_size]
        frames = frames.div(255.0).unsqueeze(1)         # [T, 1, H, W]
        return frames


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


def gray2color(image, *args, **kwargs):
    cmap = colors.ListedColormap(COLOR_MAP)
    norm = colors.BoundaryNorm(BOUNDS, cmap.N)
    return cmap(norm(image))
