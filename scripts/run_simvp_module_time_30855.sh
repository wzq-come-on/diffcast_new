#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=/test1/wzq/Weather/diffcast_new
cd /test1/wzq/Weather/diffcast_new
OUT=artifacts/torch_compile_benchmark_30855/module_training_time
mkdir -p "$OUT"
/test1/wzq/envs/PhyRD/bin/python scripts/benchmark_deterministic_module_time.py \
  --project_root /test1/wzq/Weather/diffcast_new \
  --model simvp \
  --checkpoint /test1/wzq/Weather/diffcast_new/artifacts/pretrained/simvp_bilinear_v10_baseline_best.ckpt \
  --batch_size 16 --warmup_steps 10 --measure_steps 30 \
  --output "$OUT/simvp_batch16_fixed.json" \
  > "$OUT/simvp_batch16_fixed.log" 2>&1
