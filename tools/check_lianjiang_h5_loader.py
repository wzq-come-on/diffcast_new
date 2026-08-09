#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the Lianjiang H5 DiffCast loader.")
    parser.add_argument("--h5_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="train", choices=["train", "valid", "test"])
    parser.add_argument("--seq_len", type=int, default=25)
    parser.add_argument("--window_stride", type=int, default=5)
    parser.add_argument("--downsample_factor", type=int, default=5)
    parser.add_argument("--img_height", type=int, default=None)
    parser.add_argument("--img_width", type=int, default=None)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))

    from datasets.lianjiang import LianjiangH5Dataset, PIXEL_SCALE, THRESHOLDS

    img_size = None
    if args.img_height is not None or args.img_width is not None:
        if args.img_height is None or args.img_width is None:
            raise ValueError("--img_height and --img_width must be provided together")
        img_size = (args.img_height, args.img_width)

    ds = LianjiangH5Dataset(
        args.h5_path,
        split=args.split,
        img_size=img_size,
        seq_len=args.seq_len,
        window_stride=args.window_stride,
        downsample_factor=args.downsample_factor,
    )
    x = ds[args.index]
    print("dataset        : LianjiangH5Dataset")
    print("h5_path        :", ds.data_path)
    print("split          :", ds.split)
    print("preprocessed   :", ds.is_preprocessed)
    print("raw shape      :", (ds.raw_length, ds.raw_seq_len, ds.raw_h, ds.raw_w))
    print("target size    :", ds.target_size)
    print("window starts  :", ds.window_starts)
    print("stored samples :", ds.raw_length)
    print("loader length  :", len(ds))
    print("sample index   :", args.index)
    print("sample info    :", ds.get_window_info(args.index))
    print("sample shape   :", tuple(x.shape))
    print("sample min/max :", float(x.min()), float(x.max()))
    print("pixel_scale    :", PIXEL_SCALE)
    print("thresholds     :", THRESHOLDS)
    print("5->20          :", tuple(x[:5].shape), tuple(x[5:25].shape))
    ds.close()


if __name__ == "__main__":
    main()
