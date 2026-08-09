#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone SEVIR VIL preprocessing with original DiffCast date split,
plus per-window metadata for later event-level evaluation.

Compared with make_sevir_vil25_h5_diffcast.py, this version still writes:
    train: [N_train, 25, H, W], uint8
    valid: [N_valid, 25, H, W], uint8
    test : [N_test,  25, H, W], uint8

and additionally writes metadata groups:
    train_meta/*, valid_meta/*, test_meta/*

Each metadata dataset has length N_split and is exactly aligned with the
corresponding split dataset. For example, train[i] corresponds to all fields
in train_meta/*[i].

Important metadata fields:
    sevir_id              CATALOG.csv id, e.g. S696651 / R180...; stable event key
    catalog_event_id      CATALOG.csv event_id if present; may be empty for random events
    time_utc              event reference time from CATALOG.csv
    center_lat/lon        simple center of ll/ur latitude/longitude box
    llcrnrlat/llcrnrlon   lower-left corner latitude/longitude
    urcrnrlat/urcrnrlon   upper-right corner latitude/longitude
    window_start/end      frame indices within the original 49-frame SEVIR event
    window_start/end_time_utc  derived from minute_offsets when available

Default date split follows original DiffCast loader:
    train: time_utc <= 2019-01-01
    valid: 2019-01-01 < time_utc <= 2019-10-01
    test : time_utc > 2019-10-01

Default window_mode is diffcast_stride5 to match DiffCast:
    0:25, 5:30, 10:35, 15:40, 20:45
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

try:
    import cv2
except Exception:
    cv2 = None

try:
    from PIL import Image
except Exception:
    Image = None


def parse_date(s: Optional[str]) -> Optional[dt.datetime]:
    if s is None or str(s).lower() in {"none", "null", ""}:
        return None
    text = str(s)
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Invalid date format: {s}. Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS.")


def resize_frames_uint8(seq_thw: np.ndarray, img_size: int) -> np.ndarray:
    """Resize [T,H,W] uint8 sequence to [T,img_size,img_size]."""
    if img_size is None or img_size <= 0:
        return np.ascontiguousarray(seq_thw, dtype=np.uint8)

    t, h, w = seq_thw.shape
    if h == img_size and w == img_size:
        return np.ascontiguousarray(seq_thw, dtype=np.uint8)

    out = np.empty((t, img_size, img_size), dtype=np.uint8)

    if cv2 is not None:
        interpolation = cv2.INTER_AREA if img_size < max(h, w) else cv2.INTER_LINEAR
        for i in range(t):
            out[i] = cv2.resize(seq_thw[i], (img_size, img_size), interpolation=interpolation)
        return out

    if Image is not None:
        resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
        for i in range(t):
            out[i] = np.asarray(
                Image.fromarray(seq_thw[i]).resize((img_size, img_size), resample=resample),
                dtype=np.uint8,
            )
        return out

    raise ImportError("Need cv2 or PIL for resizing. Install opencv-python-headless, or set --img_size 0.")


def _as_str(value: Any) -> str:
    """Convert catalog values to stable UTF-8 strings, preserving missing as empty."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def _as_float(value: Any) -> float:
    if value is None:
        return np.nan
    try:
        if pd.isna(value):
            return np.nan
    except Exception:
        pass
    return float(value)


def _parse_minute_offsets(value: Any) -> list[int]:
    text = _as_str(value)
    if not text:
        return []
    try:
        return [int(float(x)) for x in text.split(":") if x != ""]
    except Exception:
        return []


def _time_from_offset(time_utc: Any, minute_offset: Optional[int]) -> str:
    if minute_offset is None:
        return ""
    if pd.isna(time_utc):
        return ""
    t = pd.Timestamp(time_utc).to_pydatetime()
    return (t + dt.timedelta(minutes=int(minute_offset))).strftime("%Y-%m-%d %H:%M:%S")


def load_vil_samples(
    catalog: str,
    start_date: Optional[dt.datetime],
    end_date: Optional[dt.datetime],
    require_no_missing: bool = True,
    sort_by_time: bool = True,
) -> pd.DataFrame:
    """Load VIL-only event rows from CATALOG.csv with DiffCast-style date boundary."""
    cat = pd.read_csv(catalog, parse_dates=["time_utc"], low_memory=False)

    if start_date is not None:
        cat = cat[cat.time_utc > start_date]
    if end_date is not None:
        cat = cat[cat.time_utc <= end_date]

    cat = cat[cat.img_type == "vil"]

    if require_no_missing:
        cat = cat[cat.pct_missing == 0]

    # VIL-only: one row per event id. This matches the original script behavior.
    cat = cat.groupby("id").filter(lambda x: x.shape[0] == 1)

    required = ["id", "file_name", "file_index", "time_utc"]
    missing_required = [c for c in required if c not in cat.columns]
    if missing_required:
        raise KeyError(f"CATALOG.csv missing required columns: {missing_required}")

    optional = [
        "minute_offsets",
        "episode_id", "event_id", "event_type",
        "llcrnrlat", "llcrnrlon", "urcrnrlat", "urcrnrlon",
        "proj", "height_m", "width_m", "size_x", "size_y",
    ]
    for col in optional:
        if col not in cat.columns:
            cat[col] = np.nan

    needed = required + optional
    samples = cat[needed].copy()
    if sort_by_time:
        samples = samples.sort_values("time_utc").reset_index(drop=True)
    else:
        samples = samples.sort_values(["file_name", "file_index"]).reset_index(drop=True)
    return samples


class SEVIRVILSequence:
    """Minimal VIL-only SEVIR reader.

    Returned batch:
        [vil] where vil shape is [B,H,W,49], dtype uint8
    """

    def __init__(
        self,
        samples: pd.DataFrame,
        sevir_data_home: str,
        batch_size: int = 16,
        sort_by_file: bool = True,
        verbose: bool = False,
    ) -> None:
        self.sevir_data_home = str(sevir_data_home)
        self.batch_size = int(batch_size)
        self.verbose = bool(verbose)
        self._hdf_files: Dict[str, h5py.File] = {}

        samples = samples.copy()
        samples["event_order_in_split"] = np.arange(len(samples), dtype=np.int64)
        if sort_by_file:
            # Changes only write order for faster raw-HDF5 reads.
            # Split membership is decided by date before this step.
            samples = samples.sort_values(["file_name", "file_index"]).reset_index(drop=True)
        else:
            samples = samples.reset_index(drop=True)
        self.samples = samples

    def __len__(self) -> int:
        return int(math.ceil(len(self.samples) / float(self.batch_size)))

    def close(self) -> None:
        for _, hf in list(self._hdf_files.items()):
            try:
                hf.close()
            except Exception:
                pass
        self._hdf_files = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _open_file(self, file_name: str) -> h5py.File:
        if file_name not in self._hdf_files:
            path = os.path.join(self.sevir_data_home, file_name)
            if self.verbose:
                print(f"Opening HDF5 file: {path}")
            self._hdf_files[file_name] = h5py.File(path, "r")
        return self._hdf_files[file_name]

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self):
            raise IndexError(f"batch idx={idx} out of range [0, {len(self)})")

        batch = self.samples.iloc[idx * self.batch_size:(idx + 1) * self.batch_size].copy()
        if len(batch) == 0:
            raise IndexError(f"empty batch at idx={idx}")

        arrs = []
        for _, row in batch.iterrows():
            file_name = row["file_name"]
            file_index = int(row["file_index"])

            hf = self._open_file(file_name)
            if "vil" not in hf:
                raise KeyError(f"HDF5 file {file_name} has no dataset named 'vil'")

            vil = hf["vil"][file_index:file_index + 1, :, :, :]  # [1,H,W,49]
            if vil.shape[-1] != 49:
                raise ValueError(f"Expected 49 frames, got shape={vil.shape} in {file_name}")

            arrs.append(vil[0])

        return [np.stack(arrs, axis=0).astype(np.uint8, copy=False)], batch  # [B,H,W,49]


def get_window_starts(window_mode: str, seq_len: int, raw_len: int, stride: int) -> list[int]:
    if window_mode == "nowcast3":
        starts = [0, 12, 24]
    elif window_mode == "diffcast_stride5":
        starts = list(range(0, raw_len - seq_len + 1, stride))
    else:
        raise ValueError(f"Unknown window_mode: {window_mode}")

    for s in starts:
        if s < 0 or s + seq_len > raw_len:
            raise ValueError(f"Invalid window start {s} for raw_len={raw_len}, seq_len={seq_len}")
    return starts


def split_49_to_25_with_metadata(
    vil_batch: np.ndarray,
    batch_rows: pd.DataFrame,
    img_size: int,
    window_starts: list[int],
    seq_len: int = 25,
) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Convert [B,H,W,49] events into event-major [B*num_windows,25,H,W] sequences.

    Output order is:
        event_0 window_0, event_0 window_1, ..., event_1 window_0, ...

    This makes all windows belonging to the same SEVIR event contiguous and aligns
    every metadata field with the returned sequence array.
    """
    if vil_batch.ndim != 4:
        raise ValueError(f"Expected vil_batch [B,H,W,T], got {vil_batch.shape}")

    b, h, w, t = vil_batch.shape
    if t != 49:
        raise ValueError(f"Expected 49 frames, got T={t}, shape={vil_batch.shape}")
    if len(batch_rows) != b:
        raise ValueError(f"batch_rows length {len(batch_rows)} does not match vil batch size {b}")

    seqs: list[np.ndarray] = []
    meta: Dict[str, list[Any]] = {
        "sevir_id": [],
        "catalog_event_id": [],
        "episode_id": [],
        "event_type": [],
        "time_utc": [],
        "file_name": [],
        "file_index": [],
        "event_order_in_split": [],
        "window_index": [],
        "window_start": [],
        "window_end": [],
        "window_start_offset_min": [],
        "window_end_offset_min": [],
        "window_center_offset_min": [],
        "window_start_time_utc": [],
        "window_end_time_utc": [],
        "llcrnrlat": [],
        "llcrnrlon": [],
        "urcrnrlat": [],
        "urcrnrlon": [],
        "center_lat": [],
        "center_lon": [],
        "height_m": [],
        "width_m": [],
        "size_x": [],
        "size_y": [],
        "proj": [],
    }

    rows = batch_rows.reset_index(drop=True)
    for i, row in rows.iterrows():
        offsets = _parse_minute_offsets(row.get("minute_offsets", ""))
        ll_lat = _as_float(row.get("llcrnrlat"))
        ll_lon = _as_float(row.get("llcrnrlon"))
        ur_lat = _as_float(row.get("urcrnrlat"))
        ur_lon = _as_float(row.get("urcrnrlon"))
        center_lat = np.nanmean([ll_lat, ur_lat]) if not (np.isnan(ll_lat) and np.isnan(ur_lat)) else np.nan
        center_lon = np.nanmean([ll_lon, ur_lon]) if not (np.isnan(ll_lon) and np.isnan(ur_lon)) else np.nan

        for win_idx, start in enumerate(window_starts):
            end_exclusive = start + seq_len
            win = vil_batch[i, :, :, start:end_exclusive]  # [H,W,25]
            seq_thw = np.transpose(win, (2, 0, 1))  # [25,H,W]
            seq_thw = resize_frames_uint8(seq_thw, img_size=img_size)
            seqs.append(seq_thw)

            start_offset = offsets[start] if len(offsets) > start else None
            end_offset = offsets[end_exclusive - 1] if len(offsets) >= end_exclusive else None
            if start_offset is None or end_offset is None:
                center_offset = None
            else:
                center_offset = int(round((int(start_offset) + int(end_offset)) / 2.0))

            meta["sevir_id"].append(_as_str(row.get("id")))
            meta["catalog_event_id"].append(_as_str(row.get("event_id")))
            meta["episode_id"].append(_as_str(row.get("episode_id")))
            meta["event_type"].append(_as_str(row.get("event_type")))
            meta["time_utc"].append(_as_str(row.get("time_utc")))
            meta["file_name"].append(_as_str(row.get("file_name")))
            meta["file_index"].append(int(row.get("file_index")))
            meta["event_order_in_split"].append(int(row.get("event_order_in_split", -1)))
            meta["window_index"].append(int(win_idx))
            meta["window_start"].append(int(start))
            meta["window_end"].append(int(end_exclusive))
            meta["window_start_offset_min"].append(-999999 if start_offset is None else int(start_offset))
            meta["window_end_offset_min"].append(-999999 if end_offset is None else int(end_offset))
            meta["window_center_offset_min"].append(-999999 if center_offset is None else int(center_offset))
            meta["window_start_time_utc"].append(_time_from_offset(row.get("time_utc"), start_offset))
            meta["window_end_time_utc"].append(_time_from_offset(row.get("time_utc"), end_offset))
            meta["llcrnrlat"].append(ll_lat)
            meta["llcrnrlon"].append(ll_lon)
            meta["urcrnrlat"].append(ur_lat)
            meta["urcrnrlon"].append(ur_lon)
            meta["center_lat"].append(float(center_lat))
            meta["center_lon"].append(float(center_lon))
            meta["height_m"].append(_as_float(row.get("height_m")))
            meta["width_m"].append(_as_float(row.get("width_m")))
            meta["size_x"].append(-1 if pd.isna(row.get("size_x")) else int(row.get("size_x")))
            meta["size_y"].append(-1 if pd.isna(row.get("size_y")) else int(row.get("size_y")))
            meta["proj"].append(_as_str(row.get("proj")))

    seq_arr = np.ascontiguousarray(np.stack(seqs, axis=0), dtype=np.uint8)
    meta_arr: Dict[str, np.ndarray] = {}
    string_keys = {
        "sevir_id", "catalog_event_id", "episode_id", "event_type", "time_utc",
        "file_name", "window_start_time_utc", "window_end_time_utc", "proj",
    }
    int_keys = {
        "file_index", "event_order_in_split", "window_index", "window_start", "window_end",
        "window_start_offset_min", "window_end_offset_min", "window_center_offset_min",
        "size_x", "size_y",
    }
    for key, values in meta.items():
        if key in string_keys:
            meta_arr[key] = np.asarray(values, dtype=object)
        elif key in int_keys:
            meta_arr[key] = np.asarray(values, dtype=np.int64)
        else:
            meta_arr[key] = np.asarray(values, dtype=np.float64)

    return seq_arr, meta_arr


def create_dataset(
    hf: h5py.File,
    name: str,
    sample_shape: Tuple[int, int, int],
    chunk_samples: int,
    compression: Optional[str],
):
    if name in hf:
        del hf[name]

    kwargs = dict(
        shape=(0, *sample_shape),
        maxshape=(None, *sample_shape),
        dtype=np.uint8,
        chunks=(max(1, int(chunk_samples)), *sample_shape),
    )

    if compression is not None and compression.lower() != "none":
        kwargs["compression"] = compression

    return hf.create_dataset(name, **kwargs)


def append_to_dataset(ds: h5py.Dataset, arr: np.ndarray) -> None:
    old_n = ds.shape[0]
    new_n = old_n + arr.shape[0]
    ds.resize((new_n, *ds.shape[1:]))
    ds[old_n:new_n] = arr


def create_meta_group(
    hf: h5py.File,
    split_name: str,
    meta_arr: Dict[str, np.ndarray],
    chunk_samples: int,
    compression: Optional[str],
) -> h5py.Group:
    group_name = f"{split_name}_meta"
    if group_name in hf:
        del hf[group_name]
    g = hf.create_group(group_name)
    str_dtype = h5py.string_dtype(encoding="utf-8")

    for key, arr in meta_arr.items():
        arr = np.asarray(arr)
        kwargs = dict(shape=(0,), maxshape=(None,), chunks=(max(1, int(chunk_samples)),))
        if compression is not None and compression.lower() != "none":
            kwargs["compression"] = compression
        if arr.dtype == object:
            g.create_dataset(key, dtype=str_dtype, **kwargs)
        else:
            g.create_dataset(key, dtype=arr.dtype, **kwargs)
    return g


def append_to_meta_group(g: h5py.Group, meta_arr: Dict[str, np.ndarray]) -> None:
    for key, arr in meta_arr.items():
        ds = g[key]
        arr = np.asarray(arr)
        old_n = ds.shape[0]
        new_n = old_n + arr.shape[0]
        ds.resize((new_n,))
        ds[old_n:new_n] = arr


def write_split(
    hf: h5py.File,
    split_name: str,
    seq: SEVIRVILSequence,
    img_size: int,
    chunk_samples: int,
    compression: Optional[str],
    window_starts: list[int],
    seq_len: int,
) -> None:
    event_count = len(seq.samples)
    print(f"\n[{split_name}] events: {event_count}")
    print(f"[{split_name}] batches: {len(seq)}")
    print(f"[{split_name}] windows per event: {len(window_starts)}")
    print(f"[{split_name}] expected 25-frame sequences: {event_count * len(window_starts)}")

    if len(seq) <= 0:
        print(f"[{split_name}] empty split, skipped.")
        return

    ds = None
    meta_group = None
    total_written = 0

    for batch_idx in tqdm(range(len(seq)), desc=f"writing {split_name}"):
        X, batch_rows = seq[batch_idx]
        vil_batch = X[0]  # [B,H,W,49]
        seqs_25, meta_arr = split_49_to_25_with_metadata(
            vil_batch,
            batch_rows=batch_rows,
            img_size=img_size,
            window_starts=window_starts,
            seq_len=seq_len,
        )

        if ds is None:
            ds = create_dataset(
                hf=hf,
                name=split_name,
                sample_shape=seqs_25.shape[1:],
                chunk_samples=chunk_samples,
                compression=compression,
            )
            meta_group = create_meta_group(
                hf=hf,
                split_name=split_name,
                meta_arr=meta_arr,
                chunk_samples=chunk_samples,
                compression=compression,
            )
            meta_group.attrs["aligned_to"] = split_name
            meta_group.attrs["description"] = f"metadata arrays aligned with {split_name}[i]"

        append_to_dataset(ds, seqs_25)
        append_to_meta_group(meta_group, meta_arr)
        total_written += int(seqs_25.shape[0])

    if f"{split_name}_len" in hf:
        del hf[f"{split_name}_len"]
    hf.create_dataset(f"{split_name}_len", data=total_written)

    print(f"[{split_name}] wrote {total_written} sequences")
    print(f"[{split_name}] final shape: {hf[split_name].shape}, dtype={hf[split_name].dtype}, chunks={hf[split_name].chunks}")
    print(f"[{split_name}_meta] fields: {list(hf[f'{split_name}_meta'].keys())}")


def inspect_output(output_path: Path) -> None:
    print("=" * 100)
    print(f"Output H5: {output_path}")
    with h5py.File(output_path, "r") as hf:
        print("Attributes:")
        for k, v in hf.attrs.items():
            print(f"  {k}: {v}")
        print("Datasets / groups:")
        for k in hf.keys():
            obj = hf[k]
            if isinstance(obj, h5py.Group):
                print(f"  {k}/ group fields={list(obj.keys())}")
                for sub in list(obj.keys())[:6]:
                    ds = obj[sub]
                    preview = ds[:3]
                    print(f"    {sub}: shape={ds.shape}, dtype={ds.dtype}, preview={preview}")
            elif hasattr(obj, "shape"):
                print(f"  {k}: shape={obj.shape}, dtype={obj.dtype}, chunks={obj.chunks}, compression={obj.compression}")
            else:
                print(f"  {k}: {obj[()]}")
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess SEVIR VIL into 25-frame H5 using original DiffCast date split, with metadata."
    )
    parser.add_argument("--sevir_data", type=str, default="/test1/xinqu/data/sevir/OpenScienceLab___SEVIR/raw/SEVIR/data")
    parser.add_argument("--sevir_catalog", type=str, default="/test1/xinqu/data/sevir/OpenScienceLab___SEVIR/raw/SEVIR/CATALOG.csv")
    parser.add_argument("--output_dir", type=str, default="/test1/wzq/data/sevir_5to20")
    parser.add_argument("--output_name", type=str, default="sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=0, help="Use 0 to keep original 384x384.")
    parser.add_argument("--chunk_samples", type=int, default=1)
    parser.add_argument("--compression", type=str, default="none", choices=["none", "lzf", "gzip"])
    parser.add_argument("--keep_missing", action="store_true")
    parser.add_argument("--no_sort_by_file", action="store_true")

    parser.add_argument("--seq_len", type=int, default=25)
    parser.add_argument("--raw_len", type=int, default=49)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument(
        "--window_mode",
        type=str,
        default="diffcast_stride5",
        choices=["nowcast3", "diffcast_stride5"],
        help=(
            "diffcast_stride5 uses starts 0,5,10,15,20 like original DiffCast stride=5. "
            "nowcast3 keeps 0:25,12:37,24:49 windows."
        ),
    )

    # Original DiffCast date split.
    parser.add_argument("--train_start", type=str, default=None)
    parser.add_argument("--train_end", type=str, default="2019-01-01")
    parser.add_argument("--valid_start", type=str, default="2019-01-01")
    parser.add_argument("--valid_end", type=str, default="2019-10-01")
    parser.add_argument("--test_start", type=str, default="2019-10-01")
    parser.add_argument("--test_end", type=str, default=None)

    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / args.output_name

    window_starts = get_window_starts(
        window_mode=args.window_mode,
        seq_len=args.seq_len,
        raw_len=args.raw_len,
        stride=args.stride,
    )

    split_dates = {
        "train": (parse_date(args.train_start), parse_date(args.train_end)),
        "valid": (parse_date(args.valid_start), parse_date(args.valid_end)),
        "test":  (parse_date(args.test_start),  parse_date(args.test_end)),
    }

    print("=" * 100)
    print("SEVIR VIL preprocessing with original DiffCast date split + metadata")
    print(f"sevir_data       : {args.sevir_data}")
    print(f"sevir_catalog    : {args.sevir_catalog}")
    print(f"output_path      : {output_path}")
    print(f"normalization    : NONE")
    print(f"dtype            : uint8")
    print(f"img_size         : {args.img_size if args.img_size > 0 else 'original'}")
    print(f"compression      : {args.compression}")
    print(f"chunk_samples    : {args.chunk_samples}")
    print(f"window_mode      : {args.window_mode}")
    print(f"window_starts    : {window_starts}")
    print("date boundaries  : start uses >, end uses <=")
    for k, v in split_dates.items():
        print(f"  {k}: start={v[0]}, end={v[1]}")
    print("=" * 100)

    split_tables = {}
    for split_name, (start_date, end_date) in split_dates.items():
        table = load_vil_samples(
            catalog=args.sevir_catalog,
            start_date=start_date,
            end_date=end_date,
            require_no_missing=not args.keep_missing,
            sort_by_time=True,
        )
        split_tables[split_name] = table
        print(f"[split table] {split_name}: events={len(table)}, final sequences={len(table) * len(window_starts)}")

    with h5py.File(output_path, "w") as hf:
        hf.attrs["layout"] = "NTHW"
        hf.attrs["seq_len"] = int(args.seq_len)
        hf.attrs["raw_event_len"] = int(args.raw_len)
        hf.attrs["data_type"] = "vil"
        hf.attrs["normalized"] = False
        hf.attrs["dtype"] = "uint8"
        hf.attrs["img_size"] = int(args.img_size)
        hf.attrs["split_method"] = "original_diffcast_date"
        hf.attrs["date_rule"] = "start_date exclusive, end_date inclusive"
        hf.attrs["train_start"] = str(split_dates["train"][0])
        hf.attrs["train_end"] = str(split_dates["train"][1])
        hf.attrs["valid_start"] = str(split_dates["valid"][0])
        hf.attrs["valid_end"] = str(split_dates["valid"][1])
        hf.attrs["test_start"] = str(split_dates["test"][0])
        hf.attrs["test_end"] = str(split_dates["test"][1])
        hf.attrs["window_mode"] = args.window_mode
        hf.attrs["window_starts"] = ",".join(map(str, window_starts))
        hf.attrs["metadata_layout"] = "<split>_meta/<field>, aligned by sample index with <split>[i]"
        hf.attrs["sample_order"] = "event-major: all windows of one event are written consecutively"
        hf.attrs["can_use_13_to_12"] = "IN=seq[:13], OUT=seq[13:25]"
        hf.attrs["can_use_5_to_20"] = "IN=seq[:5], OUT=seq[5:25]"

        for split_name, samples in split_tables.items():
            print("-" * 100)
            print(f"Building split={split_name}")
            seq = SEVIRVILSequence(
                samples=samples,
                sevir_data_home=args.sevir_data,
                batch_size=args.batch_size,
                sort_by_file=not args.no_sort_by_file,
                verbose=False,
            )

            write_split(
                hf=hf,
                split_name=split_name,
                seq=seq,
                img_size=args.img_size,
                chunk_samples=args.chunk_samples,
                compression=args.compression,
                window_starts=window_starts,
                seq_len=args.seq_len,
            )
            seq.close()

    inspect_output(output_path)


if __name__ == "__main__":
    main()
