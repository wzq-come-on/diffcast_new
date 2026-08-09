#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
PYTHON_BIN=/test1/wzq/envs/df/bin/python

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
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
  --max_steps 1 \
  --lr 1e-4 \
  --probabilistic_sampling_steps 2 \
  --probabilistic_params_json '{"base_channels":8,"diffusion_steps":8}' \
  --deterministic_checkpoint /test1/wzq/Weather/PhyDNet/save/sevir_diffcast_setting/phydnet_sevir_5in20out_best.pth \
  --val_mode loss \
  --monitor val_loss \
  --monitor_mode min \
  --check_val_every_n_epoch 1 \
  --save_top_k 0 \
  --num_workers 0 \
  --devices 3 \
  --precision 32 \
  --seed 42 \
  --exp_dir "${ROOT}/artifacts/smoke" \
  --exp_note native_one_step
