#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}
DEVICES=${DEVICES:-0,1,2,3,4,5,6}

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone sdir_official \
  --probabilistic none \
  --deterministic_params_json '{"patch_size":4,"hidden_size":512,"num_heads":4,"depth":8,"frequency_stride":16,"curriculum_alpha":1.0,"curriculum_beta":3.0,"pcpsd_weight":0.01,"model_resolution":128}' \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 4 \
  --max_epochs 200 \
  --lr 3e-4 \
  --lr_beta1 0.95 \
  --lr_beta2 0.99 \
  --weight_decay 0 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 10 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision 16-mixed \
  --seed 42 \
  --exp_note sdir_deterministic
