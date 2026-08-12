#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=/test1/wzq/Weather/diffcast_new
cd /test1/wzq/Weather/diffcast_new
OUT=artifacts/torch_profiler_module_time_30855_microbackward
mkdir -p "$OUT"

/test1/wzq/envs/PhyRD/bin/python scripts/profile_module_compute_microbackward.py \
  --model phydnet \
  --checkpoint /test1/wzq/Weather/PhyDNet/save/sevir_5to20_v2_corrected/phydnet_sevir_5in20out_best_upto200.pth \
  --batch_size 16 --warmup_steps 2 --profile_steps 1 \
  --output_dir "$OUT/phydnet_batch16" \
  > "$OUT/phydnet_batch16.log" 2>&1

/test1/wzq/envs/PhyRD/bin/python scripts/profile_module_compute_microbackward.py \
  --model simvp \
  --checkpoint /test1/wzq/Weather/diffcast_new/artifacts/pretrained/simvp_bilinear_v10_baseline_best.ckpt \
  --batch_size 16 --warmup_steps 2 --profile_steps 1 \
  --output_dir "$OUT/simvp_batch16" \
  > "$OUT/simvp_batch16.log" 2>&1
