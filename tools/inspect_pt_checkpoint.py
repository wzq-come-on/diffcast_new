#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inspect a PyTorch .pt/.pth checkpoint.

Examples:
    python tools/inspect_pt_checkpoint.py /test1/lengrui/diffcast/data/diffcast_phydnet_sevir128.pt

    python tools/inspect_pt_checkpoint.py /path/to/model.pt --save_keys /tmp/keys.txt

What it prints:
    1. checkpoint object type
    2. top-level keys
    3. tensor/dict/list structure summary
    4. candidate state_dict keys such as model / ema / state_dict
    5. first N tensor keys with shape/dtype/numel
    6. common prefix statistics
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import torch


def is_tensor_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and len(obj) > 0 and all(torch.is_tensor(v) for v in obj.values())


def tensor_summary(x: torch.Tensor) -> str:
    return f"Tensor(shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}, numel={x.numel()})"


def summarize_obj(obj: Any, name: str = "ckpt", depth: int = 0, max_depth: int = 3, max_items: int = 20) -> None:
    indent = "  " * depth

    if torch.is_tensor(obj):
        print(f"{indent}{name}: {tensor_summary(obj)}")
        return

    if isinstance(obj, dict):
        print(f"{indent}{name}: dict(len={len(obj)})")
        if depth >= max_depth:
            print(f"{indent}  ...")
            return

        for i, (k, v) in enumerate(obj.items()):
            if i >= max_items:
                print(f"{indent}  ... {len(obj) - max_items} more items")
                break

            if torch.is_tensor(v):
                print(f"{indent}  {k}: {tensor_summary(v)}")
            elif isinstance(v, dict):
                tensor_count = sum(1 for vv in v.values() if torch.is_tensor(vv))
                print(f"{indent}  {k}: dict(len={len(v)}, tensor_values={tensor_count})")
                if depth + 1 < max_depth:
                    summarize_obj(v, name=str(k), depth=depth + 1, max_depth=max_depth, max_items=max_items)
            elif isinstance(v, (list, tuple)):
                print(f"{indent}  {k}: {type(v).__name__}(len={len(v)})")
                if depth + 1 < max_depth:
                    summarize_obj(v, name=str(k), depth=depth + 1, max_depth=max_depth, max_items=max_items)
            else:
                print(f"{indent}  {k}: {type(v).__name__} = {repr(v)[:200]}")
        return

    if isinstance(obj, (list, tuple)):
        print(f"{indent}{name}: {type(obj).__name__}(len={len(obj)})")
        if depth >= max_depth:
            print(f"{indent}  ...")
            return

        for i, v in enumerate(obj[:max_items]):
            summarize_obj(v, name=f"[{i}]", depth=depth + 1, max_depth=max_depth, max_items=max_items)
        if len(obj) > max_items:
            print(f"{indent}  ... {len(obj) - max_items} more items")
        return

    print(f"{indent}{name}: {type(obj).__name__} = {repr(obj)[:200]}")


def find_state_dict_candidates(ckpt: Any) -> dict[str, dict[str, torch.Tensor]]:
    """Find common places where model weights may be stored."""
    candidates: dict[str, dict[str, torch.Tensor]] = {}

    if is_tensor_dict(ckpt):
        candidates["<root>"] = ckpt
        return candidates

    if not isinstance(ckpt, dict):
        return candidates

    common_keys = [
        "model",
        "state_dict",
        "model_state_dict",
        "ema",
        "ema_model",
        "net",
        "network",
        "module",
    ]

    for key in common_keys:
        value = ckpt.get(key)
        if is_tensor_dict(value):
            candidates[key] = value

    # One-level nested search.
    for k1, v1 in ckpt.items():
        if not isinstance(v1, dict):
            continue
        for k2, v2 in v1.items():
            if is_tensor_dict(v2):
                candidates[f"{k1}.{k2}"] = v2

    return candidates


def prefix_stats(keys: list[str], levels: int = 3) -> None:
    print("\n[prefix statistics]")
    for level in range(1, levels + 1):
        c = Counter(".".join(k.split(".")[:level]) for k in keys)
        print(f"  level {level}:")
        for prefix, count in c.most_common(20):
            print(f"    {prefix}: {count}")


def print_state_dict_detail(name: str, state: dict[str, torch.Tensor], max_keys: int, save_keys_path: Path | None = None) -> None:
    keys = list(state.keys())
    total_numel = sum(v.numel() for v in state.values() if torch.is_tensor(v))
    total_mb = sum(v.numel() * v.element_size() for v in state.values() if torch.is_tensor(v)) / 1024 / 1024

    print("\n" + "=" * 100)
    print(f"[state_dict candidate] {name}")
    print(f"tensor count: {len(keys)}")
    print(f"total numel: {total_numel}")
    print(f"approx tensor memory: {total_mb:.2f} MB")

    print("\n[first tensor keys]")
    for k in keys[:max_keys]:
        v = state[k]
        print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}, numel={v.numel()}")

    prefix_stats(keys)

    if save_keys_path is not None:
        with open(save_keys_path, "a", encoding="utf-8") as f:
            f.write("=" * 100 + "\n")
            f.write(f"[state_dict candidate] {name}\n")
            f.write(f"tensor count: {len(keys)}\n")
            f.write(f"total numel: {total_numel}\n")
            for k in keys:
                v = state[k]
                f.write(f"{k}\tshape={tuple(v.shape)}\tdtype={v.dtype}\tnumel={v.numel()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a PyTorch .pt/.pth checkpoint.")
    parser.add_argument("pt_path", type=str, default="/test1/lengrui/diffcast/data/diffcast_phydnet_sevir128.pt")
    parser.add_argument("--max_depth", type=int, default=3)
    parser.add_argument("--max_items", type=int, default=30)
    parser.add_argument("--max_keys", type=int, default=80)
    parser.add_argument("--save_keys", type=str, default=None, help="Optional txt path to save all candidate state_dict keys.")
    args = parser.parse_args()

    pt_path = Path(args.pt_path).expanduser().resolve()
    if not pt_path.exists():
        raise FileNotFoundError(pt_path)

    print("=" * 100)
    print(f"Loading checkpoint: {pt_path}")
    print("=" * 100)

    ckpt = torch.load(str(pt_path), map_location="cpu")

    print("\n[overall object summary]")
    summarize_obj(ckpt, name="ckpt", max_depth=args.max_depth, max_items=args.max_items)

    if isinstance(ckpt, dict):
        print("\n[top-level keys]")
        for k in ckpt.keys():
            v = ckpt[k]
            if torch.is_tensor(v):
                desc = tensor_summary(v)
            elif isinstance(v, dict):
                tensor_values = sum(1 for vv in v.values() if torch.is_tensor(vv))
                desc = f"dict(len={len(v)}, tensor_values={tensor_values})"
            elif isinstance(v, (list, tuple)):
                desc = f"{type(v).__name__}(len={len(v)})"
            else:
                desc = f"{type(v).__name__}: {repr(v)[:100]}"
            print(f"  {k}: {desc}")

    save_keys_path = Path(args.save_keys).expanduser().resolve() if args.save_keys else None
    if save_keys_path is not None:
        save_keys_path.parent.mkdir(parents=True, exist_ok=True)
        save_keys_path.write_text("", encoding="utf-8")

    candidates = find_state_dict_candidates(ckpt)

    if not candidates:
        print("\nNo tensor state_dict candidate found.")
    else:
        print("\n[state_dict candidates found]")
        for name in candidates.keys():
            print(f"  {name}")

        for name, state in candidates.items():
            print_state_dict_detail(
                name=name,
                state=state,
                max_keys=args.max_keys,
                save_keys_path=save_keys_path,
            )

    if save_keys_path is not None:
        print(f"\nSaved all candidate keys to: {save_keys_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
