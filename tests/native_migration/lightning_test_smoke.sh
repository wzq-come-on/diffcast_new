#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
PYTHON_BIN=/test1/wzq/envs/df/bin/python
CHECKPOINT=${ROOT}/artifacts/smoke/phydnet_residual_diffusion_sevir_native_one_step/checkpoints/last.ckpt

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --test \
  --resume "${CHECKPOINT}" \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --backbone phydnet \
  --probabilistic residual_diffusion \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 1 \
  --data_fraction 0.001 \
  --probabilistic_sampling_steps 2 \
  --probabilistic_params_json '{"base_channels":8,"diffusion_steps":8}' \
  --num_workers 0 \
  --devices 3 \
  --precision 32 \
  --seed 42 \
  --test_save_limit 2 \
  --test_save_dir "${ROOT}/artifacts/smoke/native_test_outputs"
