#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=7
cd /test1/wzq/Weather/diffcast_new
PYTHON=/test1/wzq/envs/PhyRD/bin/python
OUT=artifacts/torch_compile_benchmark_30855/module_training_time
export PYTHONPATH="/test1/wzq/Weather/diffcast_new${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

"$PYTHON" scripts/benchmark_deterministic_module_time.py \
  --project_root /test1/wzq/Weather/diffcast_new \
  --model phydnet \
  --checkpoint /test1/wzq/Weather/PhyDNet/save/sevir_5to20_v2_corrected/phydnet_sevir_5in20out_best_upto200.pth \
  --batch_size 16 --warmup_steps 10 --measure_steps 30 \
  --output "$OUT/phydnet_batch16.json" \
  > "$OUT/phydnet_batch16.log" 2>&1

"$PYTHON" scripts/benchmark_deterministic_module_time.py \
  --project_root /test1/wzq/Weather/diffcast_new \
  --model simvp \
  --checkpoint /test1/wzq/Weather/diffcast_new/artifacts/pretrained/simvp_bilinear_v10_baseline_best.ckpt \
  --batch_size 16 --warmup_steps 10 --measure_steps 30 \
  --output "$OUT/simvp_batch16.json" \
  > "$OUT/simvp_batch16.log" 2>&1
