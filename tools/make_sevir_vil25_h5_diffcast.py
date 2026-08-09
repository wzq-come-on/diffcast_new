#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone SEVIR VIL preprocessing with the original DiffCast date split.

Original DiffCast SEVIR date split:
    train: start_date=None,          end_date=2019-01-01
    valid: start_date=2019-01-01,   end_date=2019-10-01
    test : start_date=2019-10-01,   end_date=None

The filtering boundary follows the original DiffCast loader:
    if start_date is not None: time_utc >  start_date
    if end_date   is not None: time_utc <= end_date

Default output:
    /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date.h5

Output H5 layout:
    train: [N_train, 25, H, W], uint8
    valid: [N_valid, 25, H, W], uint8
    test : [N_test,  25, H, W], uint8

No normalization is applied. Data remains raw uint8 VIL.

Window modes:
    nowcast3:
        0:25, 12:37, 24:49
        This is the 3-window style you used before. It can support both:
            13 -> 12: seq[:13], seq[13:25]
             5 -> 20: seq[:5],  seq[5:25]

    diffcast_stride5:
        0:25, 5:30, 10:35, 15:40, 20:45
        This is closer to original DiffCast SEVIRTorchDataset with
        seq_len=25, stride=5, raw_seq_len=49.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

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
    # Supports both YYYY-MM-DD and full timestamp.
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

    # VIL-only: one row per event id.
    cat = cat.groupby("id").filter(lambda x: x.shape[0] == 1)

    needed = ["id", "file_name", "file_index", "time_utc"]
    missing = [c for c in needed if c not in cat.columns]
    if missing:
        raise KeyError(f"CATALOG.csv missing columns: {missing}")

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
        if sort_by_file:
            # This changes only write order inside the split for faster raw-HDF5 reads.
            # Split membership is already decided by date before this step.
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

        batch = self.samples.iloc[idx * self.batch_size:(idx + 1) * self.batch_size]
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

        return [np.stack(arrs, axis=0).astype(np.uint8, copy=False)]  # [B,H,W,49]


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


def split_49_to_25(
    vil_batch: np.ndarray,
    img_size: int,
    window_starts: list[int],
    seq_len: int = 25,
) -> np.ndarray:
    """Convert [B,H,W,49] events into [B*num_windows,25,H,W] sequences."""
    if vil_batch.ndim != 4:
        raise ValueError(f"Expected vil_batch [B,H,W,T], got {vil_batch.shape}")

    b, h, w, t = vil_batch.shape
    if t != 49:
        raise ValueError(f"Expected 49 frames, got T={t}, shape={vil_batch.shape}")

    seqs = []
    for start in window_starts:
        win = vil_batch[..., start:start + seq_len]  # [B,H,W,25]
        for i in range(win.shape[0]):
            seq_thw = np.transpose(win[i], (2, 0, 1))  # [25,H,W]
            seq_thw = resize_frames_uint8(seq_thw, img_size=img_size)
            seqs.append(seq_thw)

    return np.ascontiguousarray(np.stack(seqs, axis=0), dtype=np.uint8)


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
    total_written = 0

    for batch_idx in tqdm(range(len(seq)), desc=f"writing {split_name}"):
        X = seq[batch_idx]
        vil_batch = X[0]  # [B,H,W,49]
        seqs_25 = split_49_to_25(
            vil_batch,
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

        append_to_dataset(ds, seqs_25)
        total_written += int(seqs_25.shape[0])

    if f"{split_name}_len" in hf:
        del hf[f"{split_name}_len"]
    hf.create_dataset(f"{split_name}_len", data=total_written)

    print(f"[{split_name}] wrote {total_written} sequences")
    print(f"[{split_name}] final shape: {hf[split_name].shape}, dtype={hf[split_name].dtype}, chunks={hf[split_name].chunks}")


def inspect_output(output_path: Path) -> None:
    print("=" * 100)
    print(f"Output H5: {output_path}")
    with h5py.File(output_path, "r") as hf:
        print("Attributes:")
        for k, v in hf.attrs.items():
            print(f"  {k}: {v}")
        print("Datasets:")
        for k in hf.keys():
            obj = hf[k]
            if hasattr(obj, "shape"):
                print(f"  {k}: shape={obj.shape}, dtype={obj.dtype}, chunks={obj.chunks}, compression={obj.compression}")
            else:
                print(f"  {k}: {obj[()]}")
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess SEVIR VIL into 25-frame H5 using original DiffCast date split."
    )
    parser.add_argument("--sevir_data", type=str, default="/test1/xinqu/data/sevir/OpenScienceLab___SEVIR/raw/SEVIR/data")
    parser.add_argument("--sevir_catalog", type=str, default="/test1/xinqu/data/sevir/OpenScienceLab___SEVIR/raw/SEVIR/CATALOG.csv")
    parser.add_argument("--output_dir", type=str, default="/test1/wzq/data/sevir_5to20")
    parser.add_argument("--output_name", type=str, default="sevir_vil_25frames_raw_384_diffcast_date.h5")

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
        default="nowcast3",
        choices=["nowcast3", "diffcast_stride5"],
        help=(
            "nowcast3 keeps your previous 0:25,12:37,24:49 windows. "
            "diffcast_stride5 uses starts 0,5,10,15,20 like original DiffCast stride=5."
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
    print("SEVIR VIL preprocessing with original DiffCast date split")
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
