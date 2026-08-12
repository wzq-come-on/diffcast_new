#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=/test1/wzq/Weather/diffcast_new
cd /test1/wzq/Weather/diffcast_new
OUT=artifacts/torch_profiler_module_time_30855
mkdir -p "$OUT"

/test1/wzq/envs/PhyRD/bin/python scripts/profile_deterministic_modules.py \
  --project_root /test1/wzq/Weather/diffcast_new \
  --model phydnet \
  --checkpoint /test1/wzq/Weather/PhyDNet/save/sevir_5to20_v2_corrected/phydnet_sevir_5in20out_best_upto200.pth \
  --batch_size 16 --warmup_steps 5 --profile_steps 10 \
  --output_dir "$OUT/phydnet_batch16" \
  > "$OUT/phydnet_batch16.log" 2>&1

/test1/wzq/envs/PhyRD/bin/python scripts/profile_deterministic_modules.py \
  --project_root /test1/wzq/Weather/diffcast_new \
  --model simvp \
  --checkpoint /test1/wzq/Weather/diffcast_new/artifacts/pretrained/simvp_bilinear_v10_baseline_best.ckpt \
  --batch_size 16 --warmup_steps 5 --profile_steps 10 \
  --output_dir "$OUT/simvp_batch16" \
  > "$OUT/simvp_batch16.log" 2>&1
