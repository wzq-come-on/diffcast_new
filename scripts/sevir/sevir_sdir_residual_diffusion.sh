#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
DETERMINISTIC_CKPT=${ROOT}/artifacts/pretrained/sdir_source_5to20.pt
RESIDUAL_STATS=${ROOT}/artifacts/calibration/sdir_residual_stats_train_5to20.json
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}
DEVICES=${DEVICES:-0,1,2,3,4,5,6}

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone sdir_official \
  --deterministic_params_json '{"patch_size":4,"hidden_size":512,"num_heads":4,"depth":8,"frequency_stride":16,"curriculum_alpha":1.0,"curriculum_beta":3.0,"pcpsd_weight":0.01,"model_resolution":128}' \
  --probabilistic residual_diffusion \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 32 \
  --max_epochs 100 \
  --lr 4e-4 \
  --lr_beta1 0.9 \
  --lr_beta2 0.999 \
  --weight_decay 1e-5 \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"base_channels\":64,\"diffusion_steps\":100,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"x0_clip\":10.0,\"x0_clip_quantile\":0.999}" \
  --deterministic_checkpoint "${DETERMINISTIC_CKPT}" \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 5 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --exp_note sdir_residual_diffusion
