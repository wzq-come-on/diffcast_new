from __future__ import annotations

from typing import Tuple
import torch
import torch.nn.functional as F


def _pair(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, int):
        return size, size
    return int(size[0]), int(size[1])


def resize_last2(x: torch.Tensor, size: int | tuple[int, int], mode: str = 'bilinear') -> torch.Tensor:
    """Resize the last two dimensions of a tensor.

    Works for [T,H,W], [B,T,H,W], [T,C,H,W], [B,T,C,H,W], etc.
    """
    target_h, target_w = _pair(size)
    orig_shape = x.shape
    if len(orig_shape) < 3:
        raise ValueError(f'Expected tensor with at least 3 dims, got {orig_shape}')
    h, w = orig_shape[-2], orig_shape[-1]
    if h == target_h and w == target_w:
        return x
    flat = x.reshape(-1, 1, h, w).float()
    if mode in {'linear', 'bilinear', 'bicubic', 'trilinear'}:
        out = F.interpolate(flat, size=(target_h, target_w), mode=mode, align_corners=False)
    else:
        out = F.interpolate(flat, size=(target_h, target_w), mode=mode)
    return out.reshape(*orig_shape[:-2], target_h, target_w)


def center_crop_or_pad_last2(x: torch.Tensor, size: int | tuple[int, int]) -> torch.Tensor:
    """Center crop or zero-pad the last two dims to target size.

    This mirrors torchvision CenterCrop behavior when target is larger than source:
    zero pad first, then crop center.
    """
    target_h, target_w = _pair(size)
    h, w = x.shape[-2], x.shape[-1]

    pad_h = max(target_h - h, 0)
    pad_w = max(target_w - w, 0)
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
        h, w = x.shape[-2], x.shape[-1]

    top = max((h - target_h) // 2, 0)
    left = max((w - target_w) // 2, 0)
    return x[..., top:top + target_h, left:left + target_w]
