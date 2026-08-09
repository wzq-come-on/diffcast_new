#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
import torch.nn.functional as F

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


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
            raise FileNotFoundError(f"Pattern matched multiple files: {text} -> {matches}")
    return path.resolve()


def get_window_starts(raw_len: int, seq_len: int, stride: int) -> list[int]:
    if raw_len < seq_len:
        raise ValueError(f"raw_len={raw_len} is shorter than seq_len={seq_len}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    starts = list(range(0, raw_len - seq_len + 1, stride))
    if not starts:
        raise ValueError(f"No windows for raw_len={raw_len}, seq_len={seq_len}, stride={stride}")
    return starts


def resolve_target_size(
    raw_h: int,
    raw_w: int,
    downsample_factor: int,
    img_height: Optional[int],
    img_width: Optional[int],
) -> tuple[int, int]:
    if (img_height is None) ^ (img_width is None):
        raise ValueError("--img_height and --img_width must be provided together")
    if img_height is not None:
        if img_height <= 0 or img_width <= 0:
            raise ValueError("--img_height/--img_width must be positive")
        return int(img_height), int(img_width)
    if downsample_factor <= 0:
        raise ValueError("--downsample_factor must be positive")
    return max(1, raw_h // downsample_factor), max(1, raw_w // downsample_factor)


def resize_thw(frames: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    if frames.ndim != 3:
        raise ValueError(f"Expected [T,H,W], got {frames.shape}")
    target_h, target_w = target_size
    if frames.shape[-2:] == (target_h, target_w):
        return np.ascontiguousarray(frames, dtype=np.float32)
    x = torch.from_numpy(frames.astype(np.float32, copy=False)).unsqueeze(1)
    y = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return np.ascontiguousarray(y.squeeze(1).cpu().numpy(), dtype=np.float32)


def create_split_dataset(
    hf: h5py.File,
    name: str,
    total_len: int,
    sample_shape: tuple[int, int, int],
    dtype: str,
    chunk_samples: int,
    compression: Optional[str],
) -> h5py.Dataset:
    kwargs = dict(
        shape=(total_len, *sample_shape),
        maxshape=(total_len, *sample_shape),
        dtype=np.dtype(dtype),
        chunks=(max(1, int(chunk_samples)), *sample_shape),
    )
    if compression and compression.lower() != "none":
        kwargs["compression"] = compression
    return hf.create_dataset(name, **kwargs)


def write_meta(
    src: h5py.File,
    dst: h5py.File,
    split: str,
    n_raw: int,
    window_starts: list[int],
    seq_len: int,
    chunk_samples: int,
    compression: Optional[str],
) -> None:
    n_windows = len(window_starts)
    total = n_raw * n_windows
    group_name = f"{split}_meta"
    group = dst.create_group(group_name)
    group.attrs["aligned_to"] = split
    group.attrs["description"] = f"metadata arrays aligned with {split}[i]"

    meta_chunk = min(total, max(1024, int(chunk_samples)))
    meta_kwargs = dict(shape=(total,), maxshape=(total,), chunks=(meta_chunk,))
    if compression and compression.lower() != "none":
        meta_kwargs["compression"] = compression

    raw_index = np.repeat(np.arange(n_raw, dtype=np.int64), n_windows)
    window_index = np.tile(np.arange(n_windows, dtype=np.int64), n_raw)
    starts = np.tile(np.asarray(window_starts, dtype=np.int64), n_raw)
    ends = starts + int(seq_len)

    group.create_dataset("raw_index", data=raw_index, **meta_kwargs)
    group.create_dataset("window_index", data=window_index, **meta_kwargs)
    group.create_dataset("window_start", data=starts, **meta_kwargs)
    group.create_dataset("window_end", data=ends, **meta_kwargs)

    if group_name not in src:
        return

    source_group = src[group_name]
    reserved = {"raw_index", "window_index", "window_start", "window_end"}
    str_dtype = h5py.string_dtype(encoding="utf-8")

    for key, ds in source_group.items():
        if not hasattr(ds, "shape") or len(ds.shape) != 1 or int(ds.shape[0]) != n_raw:
            continue
        out_key = f"source_{key}" if key in reserved else key
        if ds.dtype.kind in {"S", "O", "U"}:
            values = ds.asstr()[:]
            repeated = np.repeat(values.astype(object), n_windows)
            group.create_dataset(out_key, data=repeated, dtype=str_dtype, **meta_kwargs)
        else:
            values = ds[:]
            repeated = np.repeat(values, n_windows)
            group.create_dataset(out_key, data=repeated, dtype=values.dtype, **meta_kwargs)


def iter_range(n: int, desc: str):
    values = range(n)
    if tqdm is None:
        return values
    return tqdm(values, desc=desc)


def write_split(
    src: h5py.File,
    dst: h5py.File,
    split: str,
    target_size: tuple[int, int],
    seq_len: int,
    window_starts: list[int],
    dtype: str,
    chunk_samples: int,
    compression: Optional[str],
) -> None:
    if split not in src:
        raise KeyError(f"Missing split {split!r} in input. Available keys: {list(src.keys())}")

    src_ds = src[split]
    if src_ds.ndim != 4:
        raise ValueError(f"Expected {split} shape [N,T,H,W], got {src_ds.shape}")

    n_raw, raw_len, _, _ = map(int, src_ds.shape)
    n_windows = len(window_starts)
    total = n_raw * n_windows
    sample_shape = (seq_len, *target_size)

    print("-" * 100)
    print(f"[{split}] raw={src_ds.shape}, windows_per_sequence={n_windows}, output={(total, *sample_shape)}")

    out_ds = create_split_dataset(
        hf=dst,
        name=split,
        total_len=total,
        sample_shape=sample_shape,
        dtype=dtype,
        chunk_samples=chunk_samples,
        compression=compression,
    )

    out_pos = 0
    for raw_index in iter_range(n_raw, desc=f"preprocess {split}"):
        raw = np.asarray(src_ds[raw_index], dtype=np.float32)  # [41,H,W]
        small = resize_thw(raw, target_size)
        for start in window_starts:
            end = start + seq_len
            if end > raw_len:
                raise ValueError(f"Bad window {start}:{end} for raw_len={raw_len}")
            out_ds[out_pos] = small[start:end].astype(dtype, copy=False)
            out_pos += 1

    dst.create_dataset(f"{split}_len", data=int(total))
    write_meta(
        src=src,
        dst=dst,
        split=split,
        n_raw=n_raw,
        window_starts=window_starts,
        seq_len=seq_len,
        chunk_samples=chunk_samples,
        compression=compression,
    )

    print(f"[{split}] wrote {out_pos} windows, chunks={out_ds.chunks}, compression={out_ds.compression}")


def copy_source_attrs(src: h5py.File, dst: h5py.File) -> None:
    for key, value in src.attrs.items():
        try:
            dst.attrs[f"source_{key}"] = value
        except TypeError:
            dst.attrs[f"source_{key}"] = str(value)


def inspect_output(path: Path) -> None:
    print("=" * 100)
    print("Output:", path)
    with h5py.File(path, "r") as hf:
        print("attrs:")
        for key, value in hf.attrs.items():
            print(f"  {key}: {value}")
        print("datasets:")
        for key, obj in hf.items():
            if isinstance(obj, h5py.Group):
                print(f"  {key}/ fields={list(obj.keys())}")
            else:
                print(f"  {key}: shape={obj.shape}, dtype={obj.dtype}, chunks={obj.chunks}, compression={obj.compression}")
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess compressed Lianjiang NTHW H5 into DiffCast 25-frame downsampled windows."
    )
    parser.add_argument("--input_h5", type=str, required=True)
    parser.add_argument("--output_h5", type=str, required=True)
    parser.add_argument("--splits", type=str, default="train,valid,test")
    parser.add_argument("--seq_len", type=int, default=25)
    parser.add_argument("--window_stride", type=int, default=5)
    parser.add_argument("--downsample_factor", type=int, default=5)
    parser.add_argument("--img_height", type=int, default=None)
    parser.add_argument("--img_width", type=int, default=None)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--chunk_samples", type=int, default=1)
    parser.add_argument("--compression", type=str, default="none", choices=["none", "lzf", "gzip"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_h5 = resolve_h5_path(args.input_h5)
    output_h5 = Path(args.output_h5).expanduser().resolve()
    if output_h5.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists, pass --overwrite to replace: {output_h5}")
    output_h5.parent.mkdir(parents=True, exist_ok=True)

    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    compression = None if args.compression == "none" else args.compression

    with h5py.File(input_h5, "r") as src:
        first_split = splits[0]
        if first_split not in src:
            raise KeyError(f"First split {first_split!r} not found in input")
        first_shape = src[first_split].shape
        if len(first_shape) != 4:
            raise ValueError(f"Expected [N,T,H,W], got {first_shape}")
        _, raw_len, raw_h, raw_w = map(int, first_shape)

        target_size = resolve_target_size(
            raw_h=raw_h,
            raw_w=raw_w,
            downsample_factor=args.downsample_factor,
            img_height=args.img_height,
            img_width=args.img_width,
        )
        window_starts = get_window_starts(
            raw_len=raw_len,
            seq_len=args.seq_len,
            stride=args.window_stride,
        )

        print("=" * 100)
        print("Lianjiang preprocessing")
        print("input_h5          :", input_h5)
        print("output_h5         :", output_h5)
        print("splits            :", splits)
        print("raw shape sample  :", first_shape)
        print("target_size       :", target_size)
        print("seq_len           :", args.seq_len)
        print("window_stride     :", args.window_stride)
        print("window_starts     :", window_starts)
        print("dtype             :", args.dtype)
        print("compression       :", args.compression)
        print("=" * 100)

        with h5py.File(output_h5, "w") as dst:
            copy_source_attrs(src, dst)
            dst.attrs["layout"] = "NTHW"
            dst.attrs["lianjiang_preprocessed"] = True
            dst.attrs["source_h5"] = str(input_h5)
            dst.attrs["data_type"] = str(src.attrs.get("data_type", "reflectivity_dBZ"))
            dst.attrs["normalized"] = False
            dst.attrs["dtype"] = args.dtype
            dst.attrs["seq_len"] = int(args.seq_len)
            dst.attrs["raw_event_len"] = int(raw_len)
            dst.attrs["window_stride"] = int(args.window_stride)
            dst.attrs["window_starts"] = ",".join(str(x) for x in window_starts)
            dst.attrs["downsample_factor"] = int(args.downsample_factor)
            dst.attrs["img_height"] = int(target_size[0])
            dst.attrs["img_width"] = int(target_size[1])
            dst.attrs["pixel_scale"] = 70.0
            dst.attrs["sample_order"] = "raw sequence major, then window_start order"

            for split in splits:
                write_split(
                    src=src,
                    dst=dst,
                    split=split,
                    target_size=target_size,
                    seq_len=args.seq_len,
                    window_starts=window_starts,
                    dtype=args.dtype,
                    chunk_samples=args.chunk_samples,
                    compression=compression,
                )

    inspect_output(output_h5)


if __name__ == "__main__":
    main()
