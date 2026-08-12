#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=/test1/wzq/Weather/diffcast_new
cd /test1/wzq/Weather/diffcast_new
OUT=artifacts/torch_compile_benchmark_30855/module_training_time
mkdir -p "$OUT"
/test1/wzq/envs/PhyRD/bin/python scripts/benchmark_deterministic_module_time.py \
  --project_root /test1/wzq/Weather/diffcast_new \
  --model phydnet \
  --checkpoint /test1/wzq/Weather/PhyDNet/save/sevir_5to20_v2_corrected/phydnet_sevir_5in20out_best_upto200.pth \
  --batch_size 16 --warmup_steps 10 --measure_steps 30 \
  --output "$OUT/phydnet_batch16_fixed.json" \
  > "$OUT/phydnet_batch16_fixed.log" 2>&1
