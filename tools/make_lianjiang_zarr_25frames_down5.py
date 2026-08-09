#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import zarr

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def get_by_path(group, path: str):
    obj = group
    for part in path.strip("/").split("/"):
        obj = obj[part]
    return obj


def get_window_starts(raw_len: int, seq_len: int, stride: int) -> list[int]:
    if raw_len < seq_len:
        raise ValueError(f"raw_len={raw_len} is shorter than seq_len={seq_len}")
    if stride <= 0:
        raise ValueError(f"window_stride must be positive, got {stride}")
    starts = list(range(0, raw_len - seq_len + 1, stride))
    if not starts:
        raise ValueError(
            f"No windows for raw_len={raw_len}, seq_len={seq_len}, stride={stride}"
        )
    return starts


def evenly_spaced_indices(length: int, fraction: float) -> np.ndarray:
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"data_fraction must be in (0, 1], got {fraction}")
    if fraction >= 1.0:
        return np.arange(length, dtype=np.int64)
    keep = max(1, int(round(length * fraction)))
    indices = np.rint(np.linspace(0, length - 1, num=keep)).astype(np.int64)
    indices = np.unique(indices)
    if len(indices) != keep:
        used = set(indices.tolist())
        missing = [i for i in range(length) if i not in used]
        indices = np.sort(
            np.concatenate([indices, np.asarray(missing[: keep - len(indices)])])
        )
    return indices[:keep]


def resolve_target_size(
    raw_h: int,
    raw_w: int,
    downsample_factor: int,
    img_height: Optional[int],
    img_width: Optional[int],
) -> tuple[int, int]:
    if (img_height is None) != (img_width is None):
        raise ValueError("--img_height and --img_width must be provided together")
    if img_height is not None:
        if img_height <= 0 or img_width <= 0:
            raise ValueError("--img_height/--img_width must be positive")
        return int(img_height), int(img_width)
    if downsample_factor <= 0:
        raise ValueError("--downsample_factor must be positive")
    return raw_h // downsample_factor, raw_w // downsample_factor


def resize_thw(frames: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    if frames.ndim != 3:
        raise ValueError(f"Expected [T,H,W], got {frames.shape}")
    if frames.shape[-2:] == target_size:
        return np.ascontiguousarray(frames, dtype=np.float32)
    x = torch.from_numpy(frames.astype(np.float32, copy=False)).unsqueeze(1)
    y = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
    return np.ascontiguousarray(y.squeeze(1).numpy(), dtype=np.float32)


def h5_dataset_kwargs(
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    compression: Optional[str],
) -> dict:
    kwargs = {"shape": shape, "maxshape": shape, "chunks": chunks}
    if compression is not None:
        kwargs["compression"] = compression
    return kwargs


def as_h5_strings(values: np.ndarray) -> np.ndarray:
    result = []
    for value in values.reshape(-1):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        result.append(str(value))
    return np.asarray(result, dtype=object)


def write_metadata(
    src_root,
    dst: h5py.File,
    split: str,
    source_indices: np.ndarray,
    window_starts: list[int],
    seq_len: int,
    compression: Optional[str],
) -> None:
    n_windows = len(window_starts)
    total = len(source_indices) * n_windows
    group = dst.create_group(f"{split}_meta")
    group.attrs["aligned_to"] = split
    group.attrs["description"] = f"metadata arrays aligned with {split}[i]"
    kwargs = h5_dataset_kwargs(
        shape=(total,),
        chunks=(min(total, 1024),),
        compression=compression,
    )

    raw_index = np.repeat(source_indices.astype(np.int64), n_windows)
    selected_index = np.repeat(
        np.arange(len(source_indices), dtype=np.int64), n_windows
    )
    window_index = np.tile(np.arange(n_windows, dtype=np.int64), len(source_indices))
    starts = np.tile(np.asarray(window_starts, dtype=np.int64), len(source_indices))

    group.create_dataset("raw_index", data=raw_index, dtype=np.int64, **kwargs)
    group.create_dataset(
        "selected_index", data=selected_index, dtype=np.int64, **kwargs
    )
    group.create_dataset("window_index", data=window_index, dtype=np.int64, **kwargs)
    group.create_dataset("window_start", data=starts, dtype=np.int64, **kwargs)
    group.create_dataset(
        "window_end", data=starts + int(seq_len), dtype=np.int64, **kwargs
    )

    try:
        source_meta = get_by_path(src_root, "data/meta")
    except KeyError:
        return

    reserved = {
        "raw_index",
        "selected_index",
        "window_index",
        "window_start",
        "window_end",
    }
    string_dtype = h5py.string_dtype(encoding="utf-8")
    for key in sorted(source_meta.array_keys()):
        array = source_meta[key]
        if len(array.shape) != 1 or int(array.shape[0]) < int(source_indices[-1]) + 1:
            continue
        out_key = f"source_{key}" if key in reserved else key
        values = np.asarray(array.oindex[source_indices])
        repeated = np.repeat(values, n_windows)
        if repeated.dtype.kind in {"O", "S", "U"}:
            repeated = as_h5_strings(repeated)
            group.create_dataset(
                out_key, data=repeated, dtype=string_dtype, **kwargs
            )
        else:
            group.create_dataset(
                out_key, data=repeated, dtype=repeated.dtype, **kwargs
            )


def write_split(
    zarr_path: Path,
    dst: h5py.File,
    split: str,
    radar_key: str,
    seq_len: int,
    window_starts: list[int],
    target_size: tuple[int, int],
    data_fraction: float,
    limit_raw_samples: int,
    dtype: str,
    chunk_samples: int,
    compression: Optional[str],
) -> None:
    src_root = zarr.open_group(str(zarr_path), mode="r")
    radar = get_by_path(src_root, radar_key)
    if len(radar.shape) != 4:
        raise ValueError(f"Expected {radar_key} [N,T,H,W], got {radar.shape}")

    source_indices = evenly_spaced_indices(int(radar.shape[0]), data_fraction)
    if limit_raw_samples > 0:
        source_indices = source_indices[:limit_raw_samples]
    n_windows = len(window_starts)
    total = len(source_indices) * n_windows
    sample_shape = (seq_len, *target_size)
    ds_kwargs = h5_dataset_kwargs(
        shape=(total, *sample_shape),
        chunks=(max(1, chunk_samples), *sample_shape),
        compression=compression,
    )
    out = dst.create_dataset(split, dtype=np.dtype(dtype), **ds_kwargs)

    print(
        f"[{split}] source={radar.shape}, selected_raw={len(source_indices)}, "
        f"windows_per_raw={n_windows}, output={out.shape}"
    )
    iterator = source_indices
    if tqdm is not None:
        iterator = tqdm(source_indices, desc=f"preprocess {split}")
    out_pos = 0
    for source_index in iterator:
        raw = np.asarray(radar[int(source_index)], dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError(f"{split}[{source_index}] contains NaN or Inf")
        small = resize_thw(raw, target_size)
        for start in window_starts:
            out[out_pos] = small[start : start + seq_len].astype(dtype, copy=False)
            out_pos += 1

    dst.create_dataset(f"{split}_len", data=int(total))
    write_metadata(
        src_root=src_root,
        dst=dst,
        split=split,
        source_indices=source_indices,
        window_starts=window_starts,
        seq_len=seq_len,
        compression=compression,
    )
    dst.attrs[f"source_{split}_zarr"] = str(zarr_path)
    dst.attrs[f"source_{split}_raw_count"] = int(radar.shape[0])
    dst.attrs[f"selected_{split}_raw_count"] = int(len(source_indices))
    dst.attrs[f"source_{split}_attrs_json"] = json.dumps(
        dict(src_root.attrs), ensure_ascii=True, sort_keys=True
    )


def inspect_output(path: Path) -> None:
    print("=" * 100)
    print("Output:", path)
    with h5py.File(path, "r") as hf:
        for key, value in hf.attrs.items():
            print(f"  attr {key}: {value}")
        for key, obj in hf.items():
            if isinstance(obj, h5py.Group):
                print(f"  {key}/ fields={list(obj.keys())}")
            else:
                print(
                    f"  {key}: shape={obj.shape}, dtype={obj.dtype}, "
                    f"chunks={obj.chunks}, compression={obj.compression}"
                )
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a DiffCast H5 from only data/radar_reflectivity in separate "
            "Lianjiang train/valid Zarr stores."
        )
    )
    parser.add_argument("--train_zarr", type=Path, required=True)
    parser.add_argument("--valid_zarr", type=Path, required=True)
    parser.add_argument("--output_h5", type=Path, required=True)
    parser.add_argument("--radar_key", default="data/radar_reflectivity")
    parser.add_argument("--seq_len", type=int, default=25)
    parser.add_argument("--window_stride", type=int, default=5)
    parser.add_argument("--downsample_factor", type=int, default=5)
    parser.add_argument("--img_height", type=int)
    parser.add_argument("--img_width", type=int)
    parser.add_argument("--data_fraction", type=float, default=1.0)
    parser.add_argument("--limit_raw_samples", type=int, default=0)
    parser.add_argument(
        "--dtype", choices=["float16", "float32"], default="float16"
    )
    parser.add_argument("--chunk_samples", type=int, default=1)
    parser.add_argument(
        "--compression", choices=["none", "lzf", "gzip"], default="none"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for path in (args.train_zarr, args.valid_zarr):
        if not path.is_dir():
            raise FileNotFoundError(path)
    output_h5 = args.output_h5.expanduser().resolve()
    if output_h5.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output_h5}")
    output_h5.parent.mkdir(parents=True, exist_ok=True)

    train_root = zarr.open_group(str(args.train_zarr), mode="r")
    train_radar = get_by_path(train_root, args.radar_key)
    _, raw_len, raw_h, raw_w = map(int, train_radar.shape)
    target_size = resolve_target_size(
        raw_h,
        raw_w,
        args.downsample_factor,
        args.img_height,
        args.img_width,
    )
    window_starts = get_window_starts(
        raw_len, args.seq_len, args.window_stride
    )
    compression = None if args.compression == "none" else args.compression

    print("=" * 100)
    print("Lianjiang Zarr radar-only preprocessing")
    print("train_zarr       :", args.train_zarr)
    print("valid_zarr       :", args.valid_zarr)
    print("radar_key        :", args.radar_key)
    print("source_shape     :", train_radar.shape)
    print("target_size      :", target_size)
    print("window_starts    :", window_starts)
    print("data_fraction    :", args.data_fraction)
    print("dtype/compression:", args.dtype, args.compression)
    print("=" * 100)

    with h5py.File(output_h5, "w") as dst:
        dst.attrs["layout"] = "NTHW"
        dst.attrs["lianjiang_preprocessed"] = True
        dst.attrs["source_format"] = "zarr"
        dst.attrs["source_radar_key"] = args.radar_key
        dst.attrs["variables_used"] = "radar_reflectivity"
        dst.attrs["data_type"] = "reflectivity_dBZ"
        dst.attrs["normalized"] = False
        dst.attrs["pixel_scale"] = 70.0
        dst.attrs["dtype"] = args.dtype
        dst.attrs["seq_len"] = int(args.seq_len)
        dst.attrs["raw_event_len"] = int(raw_len)
        dst.attrs["window_stride"] = int(args.window_stride)
        dst.attrs["window_starts"] = ",".join(map(str, window_starts))
        dst.attrs["downsample_factor"] = int(args.downsample_factor)
        dst.attrs["img_height"] = int(target_size[0])
        dst.attrs["img_width"] = int(target_size[1])
        dst.attrs["data_fraction"] = float(args.data_fraction)
        dst.attrs["sample_order"] = (
            "evenly selected source sequence major, then window_start order"
        )
        for split, path in (
            ("train", args.train_zarr),
            ("valid", args.valid_zarr),
        ):
            write_split(
                zarr_path=path.resolve(),
                dst=dst,
                split=split,
                radar_key=args.radar_key,
                seq_len=args.seq_len,
                window_starts=window_starts,
                target_size=target_size,
                data_fraction=args.data_fraction,
                limit_raw_samples=args.limit_raw_samples,
                dtype=args.dtype,
                chunk_samples=args.chunk_samples,
                compression=compression,
            )

    inspect_output(output_h5)


if __name__ == "__main__":
    main()
