#!/usr/bin/env bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_new
cd "$ROOT"
export PYTHONPATH=.:/test1/wzq/envs/simvp/lib/python3.10/site-packages
exec /test1/wzq/envs/PhyRD/bin/python train.py \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --weights "$ROOT/artifacts/migrated/dit_old_csi_0.285699_auxgate_nogc_init.weights.ckpt" \
  --data_fraction 0.005 \
  --batch_size 16 \
  --max_steps 10 \
  --lr 2e-4 \
  --min_lr 2e-4 \
  --scheduler constant \
  --probabilistic_sampling_steps 2 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --num_workers 4 \
  --devices 4 \
  --precision bf16-mixed \
  --seed 42 \
  --exp_note dit_auxgate_nogc_perf_smoke_20260810 \
  --skip_flops_profile \
  2>&1 | tee "$ROOT/artifacts/runs/m1_auxgate_nogc_perf_smoke_20260810.log"
