#!/usr/bin/env python3
import argparse
import h5py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import SEVIRH5Dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("h5_path")
    parser.add_argument("--split", default="train", choices=["train", "valid", "test"])
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--seq_len", type=int, default=25)
    args = parser.parse_args()

    with h5py.File(args.h5_path, "r") as f:
        print("H5:", args.h5_path)
        print("keys:", list(f.keys()))
        for k in ["train", "valid", "test"]:
            if k in f:
                print(k, f[k].shape, f[k].dtype, "chunks=", f[k].chunks, "compression=", f[k].compression)
        print("attrs:")
        for k, v in f.attrs.items():
            print(" ", k, "=", v)

    ds = SEVIRH5Dataset(args.h5_path, split=args.split, img_size=args.img_size, seq_len=args.seq_len)
    x = ds[0]
    print("dataset length:", len(ds))
    print("sample:", tuple(x.shape), x.dtype, "min=", float(x.min()), "max=", float(x.max()))
    print("5->20:", tuple(x[:5].shape), tuple(x[5:25].shape))
    print("13->12:", tuple(x[:13].shape), tuple(x[13:25].shape))

if __name__ == "__main__":
    main()
