#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export trained DiffCast/PhyDNet SEVIR forecasts to the unified standard format.

Standard output per event:
  <prediction_root>/<model_name>/<event_id>/forecast.npz
  <prediction_root>/<model_name>/<event_id>/metadata.csv

This script uses the SEVIR meta H5 only for event lookup and metadata.
It reads the original 49-frame VIL event from the raw SEVIR HDF5 file
recorded by meta['file_name'] and meta['file_index'], because the DiffCast
25-frame window H5 does not contain frames 45..48, while the 180-min target
needs frame index 48 when init is at 60 min.

Rolling logic for a 5-min-frame model trained with frames_in=5, frames_out=20:
  raw event frames: indices 0..48, 5 min interval
  init frame: index 12 (60 min)
  first context: indices 8..12 -> predict 13..32
  second context: indices 28..32 (predicted) -> predict 33..52
  save pred at indices 14,16,...,48 -> leads 10,20,...,180 min

Saved values are raw VIL values in float32, not normalized.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import os
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


DEFAULT_EVENT_IDS = [
    "S826945", "S828427", "S828580", "S829112", "S835153", "S836997",
    "S837177", "S840965", "S841387", "S841431", "S842181", "S842458",
    "S844082", "S844704", "S845840", "S847538", "S847775", "S848045",
    "S848127", "S849513", "S850648", "S850854", "S850936", "S851856",
    "S852247", "S853914", "S854006", "S856048", "S857519", "S858186",
]


# ----------------------------- basic utilities -----------------------------


def parse_event_ids(text: Optional[str], event_ids_file: Optional[str]) -> List[str]:
    if event_ids_file:
        with open(event_ids_file, "r", encoding="utf-8") as f:
            ids = []
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                ids.extend([x.strip() for x in line.replace(",", "\n").splitlines() if x.strip()])
            return ids
    if text:
        return [x.strip() for x in text.split(",") if x.strip()]
    return list(DEFAULT_EVENT_IDS)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_time_utc(value: str) -> datetime:
    text = str(value)
    # h5py asstr can return strings like "2019-10-01 00:00:00".
    # pandas handles both normal timestamp strings and ISO strings.
    return pd.to_datetime(text).to_pydatetime()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ----------------------------- image resizing ------------------------------


def resize_thw(frames_thw: np.ndarray, size: int, mode: str = "bilinear") -> np.ndarray:
    """Resize [T,H,W] float/uint frames to [T,size,size] using torch."""
    if frames_thw.ndim != 3:
        raise ValueError(f"Expected [T,H,W], got {frames_thw.shape}")
    if size <= 0:
        return frames_thw
    t, h, w = frames_thw.shape
    if h == size and w == size:
        return frames_thw
    x = torch.from_numpy(frames_thw.astype(np.float32, copy=False)).unsqueeze(1)  # [T,1,H,W]
    if mode == "area":
        y = F.interpolate(x, size=(size, size), mode="area")
    else:
        y = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return y.squeeze(1).cpu().numpy()


def resize_pred_to_save(pred_5min_128: np.ndarray, save_size: int) -> np.ndarray:
    """pred_5min_128 is [T,H,W] in [0,1]. Return raw VIL [T,save_size,save_size]."""
    pred_raw = np.clip(pred_5min_128, 0.0, 1.0).astype(np.float32) * 255.0
    if save_size > 0 and pred_raw.shape[-1] != save_size:
        pred_raw = resize_thw(pred_raw, save_size, mode="bilinear")
    return np.clip(pred_raw, 0.0, 255.0).astype(np.float32)


# ---------------------------- SEVIR meta/raw I/O ---------------------------


def build_event_index(meta_h5_path: Path, split: str) -> Dict[str, np.ndarray]:
    """Return event_id -> sample indices in <split> from <split>_meta/sevir_id."""
    with h5py.File(meta_h5_path, "r") as hf:
        meta = hf[f"{split}_meta"]
        ids = meta["sevir_id"].asstr()[:]
    out: Dict[str, List[int]] = {}
    for i, sid in enumerate(ids):
        out.setdefault(str(sid), []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def get_event_meta(meta_h5_path: Path, split: str, event_id: str) -> Tuple[np.ndarray, Dict[str, object]]:
    """Find all window indices for an event and return representative metadata."""
    with h5py.File(meta_h5_path, "r") as hf:
        meta = hf[f"{split}_meta"]
        sevir_ids = meta["sevir_id"].asstr()[:]
        idx = np.where(sevir_ids == event_id)[0]
        if len(idx) == 0:
            raise KeyError(f"event_id={event_id} not found in {split}_meta/sevir_id")

        # Sort by window_start so indices are 0:25, 5:30, ...
        order = np.argsort(meta["window_start"][idx])
        idx = idx[order]
        i0 = int(idx[0])

        def get_str(name: str) -> str:
            return str(meta[name].asstr()[i0])

        def get_num(name: str) -> float:
            return float(meta[name][i0])

        info = {
            "sevir_id": get_str("sevir_id"),
            "time_utc": get_str("time_utc"),
            "file_name": get_str("file_name"),
            "file_index": int(meta["file_index"][i0]),
            "lat_min": min(get_num("llcrnrlat"), get_num("urcrnrlat")),
            "lat_max": max(get_num("llcrnrlat"), get_num("urcrnrlat")),
            "lon_min": min(get_num("llcrnrlon"), get_num("urcrnrlon")),
            "lon_max": max(get_num("llcrnrlon"), get_num("urcrnrlon")),
            "center_lat": get_num("center_lat"),
            "center_lon": get_num("center_lon"),
            "window_starts": meta["window_start"][idx].astype(int).tolist(),
            "window_ends": meta["window_end"][idx].astype(int).tolist(),
            "meta_indices": idx.astype(int).tolist(),
        }
        return idx, info


def load_raw_vil_49(sevir_data_root: Path, file_name: str, file_index: int) -> np.ndarray:
    """Load one raw SEVIR VIL event as [49,H,W] uint8/float array."""
    raw_path = sevir_data_root / file_name
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw SEVIR HDF5 not found: {raw_path}")
    with h5py.File(raw_path, "r") as hf:
        if "vil" not in hf:
            raise KeyError(f"{raw_path} does not contain dataset 'vil'")
        arr = hf["vil"][file_index]  # [H,W,49]
    if arr.ndim != 3 or arr.shape[-1] != 49:
        raise ValueError(f"Expected raw VIL [H,W,49], got {arr.shape} from {raw_path}, index={file_index}")
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)  # [49,H,W]


# ------------------------------ model loading ------------------------------


def add_project_to_path(project_root: Path) -> None:
    project_root = project_root.resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


def set_device_attr_for_stateful_modules(module: torch.nn.Module, device: torch.device) -> None:
    for m in module.modules():
        if hasattr(m, "device"):
            try:
                m.device = device
            except Exception:
                pass


def build_lit_model(args: argparse.Namespace):
    """Build LitDiffCast using the current project code."""
    add_project_to_path(Path(args.project_root))
    from lightning_modules.lit_model import LitDiffCast  # imported after sys.path update

    candidate_kwargs = dict(
        backbone=args.backbone,
        use_diff=args.use_diff,
        img_channel=1,
        img_size=args.img_size,
        frames_in=args.frames_in,
        frames_out=args.frames_out,
        lr=1e-4,
        min_lr=1e-6,
        lr_beta1=0.9,
        lr_beta2=0.999,
        weight_decay=0.0,
        scheduler="constant",
        max_epochs=1,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        loss_alpha=args.loss_alpha,
        pixel_scale=255.0,
        thresholds=[16, 74, 133, 160, 181, 219],
        val_mode="sample",
        test_save_dir="unused",
        test_save_limit=0,
        seed=args.seed,
        run_hparams={},
        visualization_version="standard_export",
        objective=args.objective,
    )
    sig = inspect.signature(LitDiffCast.__init__)
    kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    lit = LitDiffCast(**kwargs)
    return lit


def normalize_state_dict_for_lit(sd: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
    """Return candidate state_dict variants for robust loading."""
    variants = []
    variants.append(sd)

    # If raw model keys do not have Lightning's 'model.' prefix, add it.
    if not all(k.startswith("model.") for k in sd.keys()):
        variants.append({("model." + k if not k.startswith("model.") else k): v for k, v in sd.items()})

    # If keys have common wrappers, strip them.
    for prefix in ["module.", "net.", "model.module."]:
        if any(k.startswith(prefix) for k in sd.keys()):
            stripped = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}
            variants.append(stripped)
            variants.append({("model." + k if not k.startswith("model.") else k): v for k, v in stripped.items()})

    # Deduplicate by first few keys.
    out = []
    seen = set()
    for v in variants:
        key_sig = tuple(list(v.keys())[:5])
        if key_sig not in seen:
            out.append(v)
            seen.add(key_sig)
    return out


def extract_checkpoint_state(ckpt_obj, use_ema: bool = False) -> Dict[str, torch.Tensor]:
    """Extract a likely model state_dict from Lightning or non-Lightning checkpoint."""
    if not isinstance(ckpt_obj, dict):
        raise TypeError(f"Checkpoint object is not a dict: {type(ckpt_obj)}")

    if use_ema:
        for key in ["ema", "ema_model", "model_ema"]:
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                maybe = ckpt_obj[key]
                if "state_dict" in maybe and isinstance(maybe["state_dict"], dict):
                    return maybe["state_dict"]
                return maybe

    if "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
        return ckpt_obj["state_dict"]
    if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        return ckpt_obj["model"]
    if "net" in ckpt_obj and isinstance(ckpt_obj["net"], dict):
        return ckpt_obj["net"]

    # Some torch.save(model.state_dict()) files are directly dict[str,Tensor].
    if all(isinstance(k, str) for k in ckpt_obj.keys()) and any(torch.is_tensor(v) for v in ckpt_obj.values()):
        return ckpt_obj

    raise KeyError(f"Cannot find state_dict/model/net in checkpoint keys: {list(ckpt_obj.keys())[:20]}")


def load_checkpoint_flexible(lit: torch.nn.Module, ckpt_path: Path, device: torch.device, use_ema: bool = False) -> None:
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    sd = extract_checkpoint_state(ckpt, use_ema=use_ema)

    best = None
    best_loaded = -1
    best_result = None
    for cand in normalize_state_dict_for_lit(sd):
        try:
            missing, unexpected = lit.load_state_dict(cand, strict=False)
            model_keys = set(lit.state_dict().keys())
            loaded = sum(1 for k in cand.keys() if k in model_keys and tuple(cand[k].shape) == tuple(lit.state_dict()[k].shape))
            if loaded > best_loaded:
                best_loaded = loaded
                best = cand
                best_result = (missing, unexpected)
        except Exception:
            continue

    if best is None:
        raise RuntimeError(f"Failed to load checkpoint with any known key variant: {ckpt_path}")

    missing, unexpected = lit.load_state_dict(best, strict=False)
    print(f"[CKPT] loaded {best_loaded} tensors from {ckpt_path}")
    print(f"[CKPT] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    if len(missing) > 0:
        print("[CKPT] first missing:", list(missing)[:10])
    if len(unexpected) > 0:
        print("[CKPT] first unexpected:", list(unexpected)[:10])

    lit.to(device)
    lit.eval()
    set_device_attr_for_stateful_modules(lit, device)


# ---------------------------- rolling prediction ---------------------------


def predict_20(model, context_5_raw_384: np.ndarray, args: argparse.Namespace, device: torch.device) -> np.ndarray:
    """Input [5,H,W] raw VIL, return [20,img_size,img_size] in [0,1]."""
    if context_5_raw_384.shape[0] != args.frames_in:
        raise ValueError(f"Expected {args.frames_in} context frames, got {context_5_raw_384.shape}")

    # Downsample to model resolution and normalize to [0,1].
    ctx = resize_thw(context_5_raw_384.astype(np.float32), args.img_size, mode="bilinear")
    ctx = np.clip(ctx / 255.0, 0.0, 1.0).astype(np.float32)
    x = torch.from_numpy(ctx).unsqueeze(0).unsqueeze(2).to(device)  # [1,T,1,H,W]

    with torch.no_grad():
        pred, _ = model.model.predict(frames_in=x, compute_loss=False, T_out=args.frames_out)
    pred_np = pred.detach().float().cpu().clamp(0.0, 1.0).numpy()[0, :, 0]  # [20,H,W]
    return pred_np.astype(np.float32)


def rolling_forecast_event(raw_49_thw: np.ndarray, model, args: argparse.Namespace, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return standard input/truth/pred arrays in raw VIL float32 at save_size.

    input: [7,save_size,save_size] frames indices 0,2,...,12
    truth: [18,save_size,save_size] frames indices 14,16,...,48
    pred : [18,save_size,save_size] rolling model prediction for indices 14,16,...,48
    """
    if raw_49_thw.shape[0] != 49:
        raise ValueError(f"Expected raw event [49,H,W], got {raw_49_thw.shape}")

    save_size = int(args.save_size)
    input_indices = list(range(0, 13, 2))      # 0,2,4,6,8,10,12
    truth_indices = list(range(14, 49, 2))     # 14,16,...,48
    needed_max = max(truth_indices)

    # Standard input/truth are raw VIL values at 384x384.
    input_raw = raw_49_thw[input_indices].astype(np.float32)
    truth_raw = raw_49_thw[truth_indices].astype(np.float32)
    if save_size > 0 and input_raw.shape[-1] != save_size:
        input_raw = resize_thw(input_raw, save_size, mode="bilinear")
        truth_raw = resize_thw(truth_raw, save_size, mode="bilinear")
    input_raw = np.clip(input_raw, 0.0, 255.0).astype(np.float32)
    truth_raw = np.clip(truth_raw, 0.0, 255.0).astype(np.float32)

    # timeline stores raw VIL frames at model output resolution for rolling contexts.
    # For observed frames 0..12, resize them to model resolution.
    observed_0_12 = resize_thw(raw_49_thw[:13].astype(np.float32), args.img_size, mode="bilinear")
    timeline: Dict[int, np.ndarray] = {i: observed_0_12[i].astype(np.float32) for i in range(13)}

    next_start = 13
    while next_start <= needed_max:
        ctx_indices = list(range(next_start - args.frames_in, next_start))
        if any(i not in timeline for i in ctx_indices):
            raise RuntimeError(f"Missing context frames for rolling prediction: {ctx_indices}")
        ctx_raw_model_res = np.stack([timeline[i] for i in ctx_indices], axis=0)  # raw VIL at img_size

        pred_20_norm = predict_20(model, ctx_raw_model_res, args, device)  # [20,img_size,img_size], [0,1]
        pred_20_raw_model_res = np.clip(pred_20_norm * 255.0, 0.0, 255.0).astype(np.float32)

        for j in range(args.frames_out):
            frame_idx = next_start + j
            timeline[frame_idx] = pred_20_raw_model_res[j]
        next_start += args.frames_out

    # Pick 10-min interval frames from 5-min rolling timeline and upsample to save_size.
    pred_5min_raw = np.stack([timeline[i] for i in truth_indices], axis=0).astype(np.float32)
    if save_size > 0 and pred_5min_raw.shape[-1] != save_size:
        pred_raw = resize_thw(pred_5min_raw, save_size, mode="bilinear")
    else:
        pred_raw = pred_5min_raw
    pred_raw = np.clip(pred_raw, 0.0, 255.0).astype(np.float32)

    return input_raw, truth_raw, pred_raw


# ------------------------------ output writer ------------------------------


def write_standard_output(
    output_root: Path,
    model_name: str,
    event_id: str,
    event_meta: Dict[str, object],
    input_arr: np.ndarray,
    truth_arr: np.ndarray,
    pred_arr: np.ndarray,
) -> None:
    event_dir = output_root / model_name / event_id
    event_dir.mkdir(parents=True, exist_ok=True)

    # Required npz fields are input/truth/pred. Extra minute arrays are useful and harmless.
    np.savez_compressed(
        event_dir / "forecast.npz",
        input=input_arr.astype(np.float32),
        truth=truth_arr.astype(np.float32),
        pred=pred_arr.astype(np.float32),
        input_minutes=np.asarray([-60, -50, -40, -30, -20, -10, 0], dtype=np.int16),
        lead_minutes=np.arange(10, 181, 10, dtype=np.int16),
    )

    base_time = parse_time_utc(str(event_meta["time_utc"]))
    init_time = base_time + timedelta(minutes=60)
    end_time = init_time + timedelta(minutes=180)

    row = {
        "model_name": model_name,
        "event_id": event_id,
        "init_utc": init_time.strftime("%Y-%m-%d %H:%M:%S"),
        "forecast_end_utc": end_time.strftime("%Y-%m-%d %H:%M:%S"),
        "lat_min": event_meta["lat_min"],
        "lat_max": event_meta["lat_max"],
        "lon_min": event_meta["lon_min"],
        "lon_max": event_meta["lon_max"],
        "input_count": int(input_arr.shape[0]),
        "pred_count": int(pred_arr.shape[0]),
        "input_interval_min": 10,
        "pred_interval_min": 10,
        "height": int(pred_arr.shape[1]),
        "width": int(pred_arr.shape[2]),
    }

    with open(event_dir / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


# ----------------------------------- main -----------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Export DiffCast SEVIR predictions to standard forecast.npz + metadata.csv format.")
    p.add_argument("--project_root", type=str, default="/test1/lengrui/diffcast", help="Project root containing train.py/lightning_modules/models.")
    p.add_argument("--ckpt", type=str, required=True, help="Trained checkpoint path.")
    p.add_argument("--meta_h5", type=str, default="/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5")
    p.add_argument("--sevir_data", type=str, default="/test1/xinqu/data/sevir/OpenScienceLab___SEVIR/raw/SEVIR/data")
    p.add_argument("--output_root", type=str, default="/test1/xinqu/linjing_rain_forecast")
    p.add_argument("--model_name", type=str, default="DiffCast")
    p.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"])

    p.add_argument("--event_ids", type=str, default=None, help="Comma-separated event ids. Default uses the 30 ids in the standard document.")
    p.add_argument("--event_ids_file", type=str, default=None, help="Optional txt file, one event id per line or comma-separated.")

    p.add_argument("--backbone", type=str, default="phydnet", choices=["phydnet", "simvp"])
    p.add_argument("--use_diff", action="store_true", help="Use DiffCast wrapper. Omit for single backbone.")
    p.add_argument("--objective", type=str, default="pred_noise", choices=["pred_noise", "pred_v", "pred_x0"])
    p.add_argument("--frames_in", type=int, default=5)
    p.add_argument("--frames_out", type=int, default=20)
    p.add_argument("--img_size", type=int, default=128, help="Model resolution.")
    p.add_argument("--save_size", type=int, default=384, help="Standard output spatial size.")
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--sampling_timesteps", type=int, default=250)
    p.add_argument("--loss_alpha", type=float, default=0.5)
    p.add_argument("--use_ema", action="store_true", help="Try to load EMA state if checkpoint contains it.")

    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="Only print matched event metadata; do not run model.")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    meta_h5 = Path(args.meta_h5)
    sevir_data = Path(args.sevir_data)
    output_root = Path(args.output_root)
    event_ids = parse_event_ids(args.event_ids, args.event_ids_file)

    print("=" * 100)
    print("Export standard SEVIR forecasts")
    print("project_root:", args.project_root)
    print("ckpt        :", args.ckpt)
    print("meta_h5     :", meta_h5)
    print("sevir_data  :", sevir_data)
    print("output_root :", output_root)
    print("model_name  :", args.model_name)
    print("split       :", args.split)
    print("events      :", len(event_ids))
    print("rolling     : init index 12, contexts 8:13 then 28:33, save 14,16,...,48")
    print("=" * 100)

    if not meta_h5.exists():
        raise FileNotFoundError(meta_h5)

    # Build/load model unless dry-run.
    lit = None
    if not args.dry_run:
        lit = build_lit_model(args)
        load_checkpoint_flexible(lit, Path(args.ckpt), device=device, use_ema=args.use_ema)

    ok, skipped = 0, 0
    for n, event_id in enumerate(event_ids, start=1):
        event_dir = output_root / args.model_name / event_id
        if (event_dir / "forecast.npz").exists() and (event_dir / "metadata.csv").exists() and not args.overwrite:
            print(f"[{n:02d}/{len(event_ids)}] skip existing {event_id}: {event_dir}")
            skipped += 1
            continue

        try:
            idx, info = get_event_meta(meta_h5, args.split, event_id)
            print(f"[{n:02d}/{len(event_ids)}] {event_id}: meta_indices={info['meta_indices']}, window_starts={info['window_starts']}")
            print(f"    raw={info['file_name']} index={info['file_index']} time={info['time_utc']} center=({info['center_lat']:.4f},{info['center_lon']:.4f})")

            if args.dry_run:
                ok += 1
                continue

            raw_49 = load_raw_vil_49(sevir_data, str(info["file_name"]), int(info["file_index"]))
            input_arr, truth_arr, pred_arr = rolling_forecast_event(raw_49, lit, args, device)
            write_standard_output(output_root, args.model_name, event_id, info, input_arr, truth_arr, pred_arr)
            print(f"    saved: {event_dir / 'forecast.npz'}  input={input_arr.shape} truth={truth_arr.shape} pred={pred_arr.shape}")
            ok += 1
        except Exception as e:
            print(f"[ERROR] {event_id}: {repr(e)}")
            skipped += 1

    print("=" * 100)
    print(f"done. ok={ok}, skipped_or_failed={skipped}")
    print("=" * 100)


if __name__ == "__main__":
    main()
