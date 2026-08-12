#!/usr/bin/env bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_new
cd "$ROOT"
export PYTHONPATH=.:/test1/wzq/envs/simvp/lib/python3.10/site-packages
exec /test1/wzq/envs/PhyRD/bin/python train.py \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --weights "$ROOT/artifacts/migrated/dit_old_csi_0.285699.weights.ckpt" \
  --test \
  --data_fraction 0.05 \
  --batch_size 16 \
  --probabilistic_sampling_steps 20 \
  --devices 4 \
  --precision bf16-mixed \
  --num_workers 4 \
  --seed 42 \
  --test_save_limit 16 \
  --test_save_dir "$ROOT/test_outputs/m0_pair05_seed42_b16" \
  --skip_flops_profile \
  2>&1 | tee "$ROOT/artifacts/runs/m0_pair05_seed42_b16.log"
